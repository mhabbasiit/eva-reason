#!/usr/bin/env python
"""ENTRY POINT -- reasoning-depth annotation of the usability-audit KEEP items.

    PYTHONPATH=src python -m v2.data.reasoning_depth
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict

from v2.data.grounding import _CONCEPT_RE, CONCEPTS, concepts_in
from v2.data.items import read_jsonl
from v2.data.measurements import available as fs_available
from v2.paths import ITEMS, RESULTS, rel
from v2.tools import normative as NORM
from v2.util.logging import RunLogger

USABILITY = RESULTS / "v2_usability_decisions.jsonl"
OUT_JSON = RESULTS / "v2_reasoning_depth.json"
OUT_CSV = RESULTS / "v2_reasoning_depth_by_item.csv"

LEVELS = ("L1_DIRECT", "L2_COMPOSITIONAL", "L3_ADAPTIVE_REASONING")

_STATED_TARGET = re.compile(
    r"(above|below|greater than|less than|more than)\s+[\d,]|range best describes|"
    r"exceeds?\s+[\d,]", re.I)
_EXTERNAL_REF = re.compile(
    r"expected|normal(ly)?\b|typical|age-related|for (this|a) \d+|for the age|"
    r"developmental norm|within (normal|expected)|median", re.I)
_ADAPTIVE = re.compile(
    r"most (volume )?(deviation|reduction|prominent|affected)|which (subcortical )?"
    r"structure|is not present|any structural|are there any|which of the following "
    r"findings|best (describes|matches) the structural|most prominent", re.I)
_COMPOSITE_OPT = re.compile(r"\bwith\b|\band\b|,", re.I)
_LATERAL = re.compile(r"which side|left .* right|right .* left|asymmetr|"
                      r"(smaller|larger) than the", re.I)
_RATIO = re.compile(r"ratio|relative to (brain|intracranial)|normalized|per (unit|mm)",
                    re.I)


def annotate(item) -> dict:
    q = item.question
    cs = concepts_in(item)
    opts = [str(o) for o in (item.answer_space or [])]
    avail = fs_available(item.cohort)

    fs_keys = sorted({k for c in cs for k in CONCEPTS.get(c, ([], False))[0]
                      if k in avail})
    image_only = [c for c in cs if c in CONCEPTS and not CONCEPTS[c][0]]
    morphometric = [c for c in cs if CONCEPTS.get(c, ([], False))[0]]

    stated = bool(_STATED_TARGET.search(q))
    external = bool(_EXTERNAL_REF.search(q)) and not stated
    adaptive = bool(_ADAPTIVE.search(q))
    lateral = bool(_LATERAL.search(q))
    ratio = bool(_RATIO.search(q))
    def n_concepts(text):
        return sum(1 for pat in _CONCEPT_RE.values() if re.search(pat, text.lower()))
    composite = any(_COMPOSITE_OPT.search(o) and n_concepts(o) > 1 for o in opts)

    sources = set()
    for c in morphometric:
        sources.add(f"fs::{c}")
    for c in image_only:
        sources.add(f"mri::{c}")
    if lateral:
        sources |= {"fs::left", "fs::right"}
    if ratio:
        sources.add("fs::denominator")
    if external:
        sources.add("normative::reference")
        sources.add("context::age_sex")
    n_sources = max(1, len(sources))

    mri_required = bool(image_only) or (not fs_keys and bool(cs))
    fs_required = bool(fs_keys) and bool(morphometric)
    normative_available = bool(set(fs_keys) & set(
        NORM.available_measurements(item.cohort)))

    steps, why = 1, ["locate the relevant evidence"]
    if n_sources >= 2:
        steps = 2
        why.append("integrate or compare two or more sources")
    if external:
        steps = max(steps, 2)
        why.append("weigh the measurement against an external normative reference")
    if adaptive:
        steps = max(steps, 3)
        why.append("choose which candidates to examine, then decide whether any "
                   "qualifies (a stopping judgement)")
    if composite:
        steps = max(steps, 3)
        why.append("map two independent determinations onto a composite option")
    if ratio and external:
        steps = max(steps, 3)
        why.append("derive a ratio, then reference it")

    level = LEVELS[min(steps, 3) - 1]
    return {"item_id": item.item_id, "cohort": item.cohort, "category": item.category,
            "question_type": item.question_type, "level": level,
            "n_evidence_sources": n_sources,
            "mri_required": mri_required, "freesurfer_required": fs_required,
            "adaptive_acquisition": adaptive,
            "min_reasoning_steps": steps,
            "normative_reference_needed": external,
            "normative_available": normative_available,
            "evidence_sources": ", ".join(sorted(sources)),
            "rationale": "; ".join(why), "question": item.question}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    with RunLogger("reasoning_depth") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        keep = [json.loads(l)["item_id"] for l in USABILITY.open()
                if json.loads(l)["verdict"] == "KEEP"]
        keep = [k for k in keep if k in items]
        log.info(f"annotating {len(keep)} KEEP items from the 2,000-item usability "
                 f"sample -- annotation only, nothing is filtered by depth")

        rows = [annotate(items[k]) for k in keep]
        with OUT_CSV.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

        n = len(rows)
        cnt = Counter(r["level"] for r in rows)
        by = lambda f: {k: {lv: sum(1 for r in rows if r[f] == k and r["level"] == lv)
                            for lv in LEVELS}
                        for k in sorted({r[f] for r in rows})}
        cats = sorted({r["category"] for r in rows})
        u = json.loads((RESULTS / "v2_usability.json").read_text())
        pop_keep = u["estimated_usable_of_population"][1]
        pop_ci = u["estimated_usable_of_population"]
        rep = {
            "policy": "reasoning depth is an annotation axis; no item is removed, "
                      "down-weighted or excluded for being L1",
            "accuracy_used": False,
            "annotated": n,
            "counts": {lv: cnt[lv] for lv in LEVELS},
            "percent": {lv: round(100 * cnt[lv] / n, 2) for lv in LEVELS},
            "by_category": by("category"), "by_cohort": by("cohort"),
            "by_format": by("question_type"),
            "every_category_has_L2_or_L3": {
                c: sum(1 for r in rows if r["category"] == c
                       and r["level"] != "L1_DIRECT") > 0 for c in cats},
            "L2_plus_L3": cnt["L2_COMPOSITIONAL"] + cnt["L3_ADAPTIVE_REASONING"],
            "L2_plus_L3_percent": round(
                100 * (cnt["L2_COMPOSITIONAL"] + cnt["L3_ADAPTIVE_REASONING"]) / n, 2),
            "expected_in_usable_population": {
                lv: int(round(pop_keep * cnt[lv] / n)) for lv in LEVELS},
            "usable_population_point_estimate": pop_keep,
            "usable_population_95ci": [pop_ci[0], pop_ci[2]],
            "expected_in_usable_population_95ci": {
                lv: [int(round(pop_ci[0] * cnt[lv] / n)),
                     int(round(pop_ci[2] * cnt[lv] / n))] for lv in LEVELS},
            "mri_required": sum(1 for r in rows if r["mri_required"]),
            "freesurfer_required": sum(1 for r in rows if r["freesurfer_required"]),
            "adaptive_acquisition": sum(1 for r in rows if r["adaptive_acquisition"]),
            "evidence_sources_distribution": dict(
                sorted(Counter(r["n_evidence_sources"] for r in rows).items())),
            "min_steps_distribution": dict(
                sorted(Counter(r["min_reasoning_steps"] for r in rows).items())),
        }
        OUT_JSON.write_text(json.dumps(rep, indent=1) + "\n")
        log.table("levels", [{"level": lv, "n": cnt[lv],
                              "%": f"{100*cnt[lv]/n:.1f}",
                              "expected in usable pop":
                                  rep["expected_in_usable_population"][lv]}
                             for lv in LEVELS])
        log.table("by category", [
            {"category": c, **{lv[:2]: rep["by_category"][c][lv] for lv in LEVELS},
             "has L2/L3": "yes" if rep["every_category_has_L2_or_L3"][c] else "NO"}
            for c in cats])
        log.info(f"L2+L3 = {rep['L2_plus_L3']} ({rep['L2_plus_L3_percent']}%)")
        log.info(f"wrote {rel(OUT_CSV)}")


if __name__ == "__main__":
    main()
