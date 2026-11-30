#!/usr/bin/env python
"""ENTRY POINT -- final EVA-Reason grounding policy.

    PYTHONPATH=src python -m v2.data.grounding
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict

from v2.data import measurements as M
from v2.data.items import read_jsonl
from v2.data.qnorm import normalize
from v2.paths import ITEMS, RESULTS, rel
from v2.tools import normative as NORM
from v2.util.logging import RunLogger

OUT_CSV = RESULTS / "v2_grounding_by_form.csv"
OUT_JSON = RESULTS / "v2_grounding.json"

CONCEPTS = {
    "hippocampus":  (["left_Hippocampus_volume", "right_Hippocampus_volume"], True),
    "ventricles":   (["total_ventricular_volume", "left_LatVentricle_volume",
                      "right_LatVentricle_volume"], True),
    "amygdala":     (["left_Amygdala_volume", "right_Amygdala_volume"], True),
    "caudate":      (["left_Caudate_volume", "right_Caudate_volume"], True),
    "putamen":      (["left_Putamen_volume", "right_Putamen_volume"], True),
    "pallidum":     (["left_Pallidum_volume", "right_Pallidum_volume"], True),
    "thalamus":     (["left_Thalamus_volume", "right_Thalamus_volume"], True),
    "accumbens":    (["left_Accumbens_volume", "right_Accumbens_volume"], True),
    "brainstem":    (["brainstem_volume"], True),
    "entorhinal":   (["left_Entorhinal_thickness", "right_Entorhinal_thickness"], True),
    "cortical thickness": ([side + "_" + reg + "_thickness" for reg in
                            ("Fusiform", "Precuneus", "SupTemporal", "InfTemporal",
                             "SupFrontal", "SupParietal", "MedOrbFrontal")
                            for side in ("left", "right")], True),
    "white matter": (["white_matter_hypointensity_volume"], True),
    "gray matter":  (["total_gray_matter_volume"], True),
    "brain volume": (["whole_brain_volume"], True),
    "morphology":   (["left_Hippocampus_volume", "total_ventricular_volume",
                      "whole_brain_volume"], True),
    "intracranial": (["intracranial_volume"], False),
    "tumor":         ([], True),
    "hemorrhage":    ([], True),
    "cyst":          ([], True),
    "malformation":  ([], True),
    "infarct":       ([], True),
    "calcification": ([], True),
}
_CONCEPT_RE = {
    "hippocampus": r"hippocamp", "ventricles": r"ventric", "amygdala": r"amygdala",
    "caudate": r"caudate", "putamen": r"putamen", "pallidum": r"pallidum|globus",
    "thalamus": r"thalam", "accumbens": r"accumbens", "brainstem": r"brain ?stem",
    "entorhinal": r"entorhinal",
    "cortical thickness": r"cortical thickness|cortical thinning|cortical atrophy",
    "white matter": r"white matter", "gray matter": r"gray matter|grey matter",
    "brain volume": r"brain volume|total brain|brain size",
    "intracranial": r"intracranial",
    "morphology": r"structural (finding|deviation|pattern|abnormalit|change)|"
                  r"brain morphology|neurodegener|no significant|"
                  r"subcortical structure|within expected range|all normal",
    "tumor": r"tumou?r|mass lesion", "hemorrhage": r"h(a)?emorrhage",
    "cyst": r"\bcyst", "malformation": r"malformation|dysplasia",
    "infarct": r"infarct|ischemi|ischaemi", "calcification": r"calcification",
}
_IMAGE_ONLY_CONCEPTS = frozenset(
    c for c, (keys, vis) in CONCEPTS.items() if not keys and vis)
_NUMERIC = re.compile(r"range best describes|approximate|how many|mm3|mm³|mm\^3|"
                      r"greater than [\d,]|less than [\d,]|above [\d,]|below [\d,]", re.I)
_COMPARATIVE = re.compile(r"which side|smaller than|larger than|asymmetr", re.I)


def concepts_in(item) -> list[str]:
    """Concepts named anywhere the model must look -- the stem AND the options."""
    text = " ".join([item.question] + [str(o) for o in (item.answer_space or [])]).lower()
    return [c for c, pat in _CONCEPT_RE.items() if re.search(pat, text)]


def multi_answer_candidate(item) -> bool:
    """Whether this item's uniqueness needs checking against the subject's own evidence."""
    q = item.question.lower()
    if "findings is not present" not in q:
        return False
    return len(item.answer_space or []) >= 2


def classify(sub):
    it = sub[0]
    q = it.question
    cs = concepts_in(it)
    numeric = bool(_NUMERIC.search(q))
    comparative = bool(_COMPARATIVE.search(q))
    avail = M.available(it.cohort)

    fs_keys = sorted({k for c in cs for k in CONCEPTS.get(c, ([], False))[0]
                      if k in avail and any(i.measurements.get(k) is not None
                                            for i in sub[:40])})
    fs = bool(fs_keys)
    visible = [c for c in cs if CONCEPTS.get(c, ([], False))[1]]
    image_only = [c for c in cs if c in _IMAGE_ONLY_CONCEPTS]
    img = bool(image_only) or (bool(visible) and not numeric)

    if fs and img:
        g = "BOTH"
    elif fs:
        g = "FREESURFER"
    elif img:
        g = "IMAGE"
    else:
        g = "REMOVE_NO_GROUNDING"

    n_sources = max(1, len(cs))
    if comparative or re.search(r"ratio|relative to brain size|normalized", q, re.I):
        n_sources = max(n_sources, 2)
    normative = sorted(set(fs_keys) & set(NORM.available_measurements(it.cohort)))
    return {"grounding": g, "concepts": cs, "fs_measurements": fs_keys,
            "normative_available": normative,
            "image_visible": visible, "image_only_concepts": image_only,
            "numeric_magnitude": numeric,
            "evidence_sources_needed": n_sources,
            "multi_evidence": n_sources > 1,
            "multi_answer_candidates": sum(1 for i in sub
                                           if multi_answer_candidate(i))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    a = ap.parse_args()

    with RunLogger("grounding") as log:
        items = list(read_jsonl(ITEMS / "items_v1.jsonl"))
        forms = defaultdict(list)
        for i in items:
            forms[(i.cohort, normalize(i.question))].append(i)
        log.info(f"candidate pool: {len(items)} items in {len(forms)} forms")
        log.info("gold agreement, generator logic and model accuracy are NOT used")

        rows, keep_ids = [], []
        for (cohort, form), sub in sorted(forms.items(), key=lambda kv: -len(kv[1])):
            c = classify(sub)
            rows.append({"cohort": cohort, "category": sub[0].category,
                         "question_type": sub[0].question_type, "items": len(sub),
                         "grounding": c["grounding"],
                         "evidence_available": "; ".join(filter(None, [
                             ", ".join(c["fs_measurements"][:4]),
                             ("MRI: " + ", ".join(c["image_visible"]))
                             if c["image_visible"] else ""])),
                         "image_only_evidence": ", ".join(c["image_only_concepts"]),
                         "normative_available": ", ".join(c["normative_available"][:3]),
                         "evidence_sources_needed": c["evidence_sources_needed"],
                         "multi_evidence": c["multi_evidence"],
                         "multi_answer_candidates": c["multi_answer_candidates"],
                         "example_question": sub[0].question, "form": form})
            if c["grounding"] != "REMOVE_NO_GROUNDING":
                keep_ids += [i.item_id for i in sub]
        with open(OUT_CSV, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

        prior = {}
        pf = RESULTS / "v2_semantic_eligibility.json"
        if pf.exists():
            pj = json.loads(pf.read_text())
            pk = {i for i in pj.get("keep_item_ids", [])}
            prior = {"prior_keep_items": len(pk),
                     "recovered_items": len([i for i in items
                                             if i.item_id not in pk]),
                     "recovered_by_category": dict(Counter(
                         i.category for i in items if i.item_id not in pk))}

        G = ("FREESURFER", "IMAGE", "BOTH", "REMOVE_NO_GROUNDING")
        cats = ("Measurement", "Location", "Presence", "Anatomy", "Reasoning")
        keep = set(keep_ids)
        K = [i for i in items if i.item_id in keep]
        multi_items = sum(r["items"] for r in rows if r["multi_evidence"]
                          and r["grounding"] != "REMOVE_NO_GROUNDING")
        rep = {"policy": "OR-criterion grounding; removal only where neither MRI nor "
                         "FreeSurfer/context supports the answer",
               "model_accuracy_used": False, "gold_agreement_used": False,
               "candidate_items": len(items), "candidate_forms": len(rows),
               "by_grounding_items": {g: sum(r["items"] for r in rows
                                             if r["grounding"] == g) for g in G},
               "by_grounding_forms": {g: sum(1 for r in rows
                                             if r["grounding"] == g) for g in G},
               "by_category": {c: {g: {"forms": sum(1 for r in rows if r["category"] == c
                                                    and r["grounding"] == g),
                                       "items": sum(r["items"] for r in rows
                                                    if r["category"] == c
                                                    and r["grounding"] == g)}
                                   for g in G} for c in cats},
               "retained_items": len(K), "retained_forms": sum(
                   1 for r in rows if r["grounding"] != "REMOVE_NO_GROUNDING"),
               "retained_by_cohort": dict(Counter(i.cohort for i in K)),
               "retained_by_category": dict(Counter(i.category for i in K)),
               "retained_by_format": dict(Counter(i.question_type for i in K)),
               "image_only_items": sum(r["items"] for r in rows
                                       if r["grounding"] == "IMAGE"),
               "image_only_forms": sum(1 for r in rows if r["grounding"] == "IMAGE"),
               "image_dependent_items": sum(
                   r["items"] for r in rows if r["grounding"] in ("IMAGE", "BOTH")
                   and r["image_only_evidence"]),
               "image_dependent_forms": sum(
                   1 for r in rows if r["grounding"] in ("IMAGE", "BOTH")
                   and r["image_only_evidence"]),
               "multi_evidence_items": multi_items,
               "multi_answer_candidates": sum(r["multi_answer_candidates"] for r in rows),
               "recovered_vs_prior_policy": prior,
               "keep_item_ids": sorted(keep),
               "rows": rows}
        OUT_JSON.write_text(json.dumps(rep, indent=1, default=str) + "\n")
        log.table("grounding", [{"type": g, "forms": rep["by_grounding_forms"][g],
                                 "items": rep["by_grounding_items"][g]} for g in G])
        log.info(f"retained {len(K)} items / {rep['retained_forms']} forms")
        log.info(f"image-only recovered: {rep['image_only_items']} items "
                 f"({rep['image_only_forms']} forms)")
        log.info(f"multi-evidence retained: {multi_items} items")
        log.info(f"routed for per-subject uniqueness checking: "
                 f"{rep['multi_answer_candidates']} items")
        log.info(f"wrote {rel(OUT_CSV)}")


if __name__ == "__main__":
    main()
