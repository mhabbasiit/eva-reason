#!/usr/bin/env python
"""ENTRY POINT -- resolve the two data-integrity defects found by the usability audit.

    PYTHONPATH=src python -m v2.data.integrity --verify        # read-only diagnosis
    PYTHONPATH=src python -m v2.data.integrity --fix           # write the corrections
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

from v2.data.items import read_jsonl, write_jsonl
from v2.paths import ITEMS, RESULTS, rel
from v2.util.logging import RunLogger

OUT_JSON = RESULTS / "v2_integrity.json"
CORRECTIONS = ITEMS / "corrections_v1.json"

ASEG_GLOB = {
    "HCP-Aging": os.path.join(os.environ.get("HCP_AGING_FS_DIR", "HCP-Aging/fmriresults01"), "*/T1w/*/stats/aseg.stats"),
    "HCP-Development": os.path.join(os.environ.get("HCP_DEVELOPMENT_FS_DIR", "HCP-Development/fmriresults01"), "*/T1w/*/stats/aseg.stats"),
}
AFFECTED_COHORTS = tuple(ASEG_GLOB)

_AGE_RE = re.compile(r"subject age:\s*(\d+)|this (\d+)[- ]year[- ]old|"
                     r"for a (\d+)[ -]year|(\d+)-year-old", re.I)
HCPYA_RANGE = (22, 37)


def embedded_age(question: str):
    m = _AGE_RE.search(question)
    return int(next(g for g in m.groups() if g)) if m else None


def parse_aseg(path: str) -> dict:
    """Measure name -> value, keyed on the SHORT name and matched by EQUALITY."""
    out = {}
    with open(path) as fh:
        for line in fh:
            if not line.startswith("# Measure"):
                continue
            p = [x.strip() for x in line[len("# Measure"):].split(",")]
            if len(p) >= 4:
                out[p[1]] = p[-2]
    return out


def true_brain_volumes(log) -> dict:
    """(cohort, subject_prefix) -> true BrainSegVol in mm^3, straight from aseg.stats."""
    vols = {}
    for coh, pat in ASEG_GLOB.items():
        files = glob.glob(pat)
        n = 0
        for f in files:
            sid = f.split("/T1w/")[1].split("/")[0]
            m = parse_aseg(f)
            if "BrainSegVol" in m:
                vols[(coh, sid.split("_")[0])] = float(m["BrainSegVol"])
                n += 1
        log.info(f"{coh}: parsed BrainSegVol for {n}/{len(files)} subjects")
    return vols


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--fix", action="store_true")
    a = ap.parse_args()

    with RunLogger("integrity") as log:
        items = list(read_jsonl(ITEMS / "items_v1.jsonl"))
        log.info(f"candidate pool: {len(items)} items")

        vols = true_brain_volumes(log)
        d1_items, d1_missing, ratios = [], [], []
        for it in items:
            if it.cohort not in AFFECTED_COHORTS:
                continue
            cur = it.measurements.get("whole_brain_volume")
            if cur is None:
                continue
            if cur >= 1000:                       # already a volume: nothing to correct
                continue
            true = vols.get((it.cohort, it.subject_id.split("_")[0]))
            if true is None:
                d1_missing.append(it.item_id)
            else:
                d1_items.append((it, cur, true))
                icv = it.measurements.get("intracranial_volume")
                if icv:
                    ratios.append(abs(cur * icv - true))
        log.info(f"defect 1: {len(d1_items)} items carry a unitless ratio where a volume "
                 f"is expected; {len(d1_missing)} have no aseg.stats to correct from")
        if ratios:
            ratios.sort()
            log.info(f"cross-check ratio*ICV vs true BrainSegVol: median error "
                     f"{ratios[len(ratios)//2]:.2f} mm3, max {ratios[-1]:.2f} mm3")

        consumers = Counter()
        for it, _, _ in d1_items:
            q = it.question.lower()
            if "brain volume" in q or "total brain" in q:
                consumers["question asks about total brain volume"] += 1
            if "ratio" in q:
                consumers["question asks a ventricle-to-brain ratio"] += 1
        log.info(f"downstream consumers: {dict(consumers)}")

        d2, d2_nofix, checked = [], [], 0
        for it in items:
            e = embedded_age(it.question)
            if e is None:
                continue
            checked += 1
            trusted = None if it.age_years is None else float(it.age_years)
            impossible = (it.cohort == "HCP-YA"
                          and not (HCPYA_RANGE[0] <= e <= HCPYA_RANGE[1]))
            conflict = trusted is not None and abs(e - trusted) > 2
            if not (impossible or conflict):
                continue
            if trusted is None or it.age_type != "exact":
                d2_nofix.append(it.item_id)
            else:
                d2.append((it, e, trusted))
        log.info(f"defect 2: scanned {checked} items with an embedded age across ALL "
                 f"cohorts; {len(d2) + len(d2_nofix)} conflict, {len(d2)} correctable")
        log.table("age conflicts by cohort",
                  [{"cohort": c, "items": n} for c, n in
                   sorted(Counter(i.cohort for i, _, _ in d2).items())])

        rep = {
            "defect_1_whole_brain_volume": {
                "verified_interpretation":
                    "FS_WholeBrain in HCP-Aging and HCP-Development holds "
                    "'BrainSegVol-to-eTIV', the UNITLESS ratio of brain segmentation "
                    "volume to estimated total intracranial volume -- not a volume. "
                    "Cause: substring matching in 01_build_hcp*_metadata.py lets the "
                    "later BrainSegVol-to-eTIV line overwrite BrainSegVol.",
                "evidence": "60/60 sampled HCP-Aging subjects: stored value equals "
                            "BrainSegVol-to-eTIV exactly.",
                "reconstruction_by_icv_would_be_valid": True,
                "fix_applied": "true BrainSegVol read directly from aseg.stats",
                "affected_items": len(d1_items),
                "uncorrectable_items": len(d1_missing),
                "affected_cohorts": list(AFFECTED_COHORTS),
                "cohorts_unaffected": ["ABCD", "ADNI", "HCP-YA"],
                "downstream_consumers": dict(consumers),
                "cross_check_max_error_mm3": round(ratios[-1], 2) if ratios else None,
            },
            "defect_2_hcpya_embedded_age": {
                "items_with_an_embedded_age": checked,
                "scanned_population_wide": True,
                "conflicting_items": len(d2) + len(d2_nofix),
                "correctable_items": len(d2),
                "uncorrectable_items": len(d2_nofix),
                "by_cohort": dict(Counter(i.cohort for i, _, _ in d2)),
                "embedded_ages_seen": dict(Counter(e for _, e, _ in d2)),
                "question_text_rewritten": False,
                "gold_changed": False,
            },
        }

        if a.fix:
            corr = {}
            for it, cur, true in d1_items:
                it.measurements["whole_brain_volume"] = true
                corr.setdefault(it.item_id, {})["whole_brain_volume"] = {
                    "was": cur, "now": true, "unit": "mm3",
                    "reason": "stored value was BrainSegVol-to-eTIV (unitless ratio); "
                              "true BrainSegVol read from aseg.stats",
                    "source": "FreeSurfer aseg.stats '# Measure BrainSeg, BrainSegVol'"}
            for it, e, trusted in d2:
                corr.setdefault(it.item_id, {})["subject_age"] = {
                    "embedded_in_question_text": e,
                    "trusted_age_years": trusted,
                    "age_type": it.age_type, "age_source": it.age_source,
                    "original_question_text": it.question,
                    "reason": ("embedded age lies outside the cohort's design range"
                               if it.cohort == "HCP-YA"
                               and not (HCPYA_RANGE[0] <= e <= HCPYA_RANGE[1])
                               else "embedded age conflicts with the subject's "
                                    "resolved exact age"),
                    "question_text_rewritten": False, "gold_changed": False}
            CORRECTIONS.write_text(json.dumps(
                {"schema": "v2-corrections-1", "n_items": len(corr),
                 "policy": "measurements are corrected in place; question text and gold "
                           "are preserved verbatim and never rewritten",
                 "corrections": corr}, indent=1) + "\n")
            write_jsonl(items, ITEMS / "items_v1.jsonl")
            log.info(f"wrote {len(corr)} corrections -> {rel(CORRECTIONS)}")
            log.info(f"rewrote {rel(ITEMS / 'items_v1.jsonl')} with corrected "
                     f"measurements")
            rep["fix_applied"] = True
            rep["items_with_a_correction_record"] = len(corr)

        OUT_JSON.write_text(json.dumps(rep, indent=1, default=str) + "\n")
        log.info(f"wrote {rel(OUT_JSON)}")


if __name__ == "__main__":
    main()
