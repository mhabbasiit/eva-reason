#!/usr/bin/env python
"""ENTRY POINT -- assemble the final EVA-Reason population report and manifests.

    PYTHONPATH=src python -m v2.data.final_pass
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict

from v2.data.grounding import multi_answer_candidate
from v2.data.items import read_jsonl
from v2.data.reasoning_depth import LEVELS, annotate
from v2.eval.usability import grounding_of
from v2.paths import ITEMS, RESULTS, rel
from v2.util.logging import RunLogger

DECISIONS = RESULTS / "v2_usability_full_decisions.jsonl"
CORRECTIONS = ITEMS / "corrections_v1.json"
OUT_JSON = RESULTS / "v2_final_population.json"
OUT_CSV = RESULTS / "v2_final_population_by_item.csv"
MANIFEST_DIR = ITEMS / "manifests"
VERDICTS = ("KEEP", "FLAG_GOLD_PROBLEM", "FLAG_AMBIGUOUS", "FLAG_MISSING_EVIDENCE")


def pct(k, n):
    return round(100 * k / n, 2) if n else 0.0


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    with RunLogger("final_pass") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        dec = {}
        for line in DECISIONS.open():
            r = json.loads(line)
            dec[r["item_id"]] = r                       # last wins
        log.info(f"pool {len(items)} | decisions {len(dec)}")

        missing = [i for i in items if i not in dec]
        errs = [i for i, r in dec.items() if r["verdict"] not in VERDICTS]
        if missing or errs:
            log.info(f"INTEGRITY: {len(missing)} unjudged, {len(errs)} unusable verdicts")

        corr = json.loads(CORRECTIONS.read_text())["corrections"]
        stale_wbv = [i for i, it in items.items()
                     if (it.measurements.get("whole_brain_volume") or 1e9) < 1000]
        wbv_ids = {i for i, c in corr.items() if "whole_brain_volume" in c}
        age_ids = {i for i, c in corr.items() if "subject_age" in c}
        log.info(f"integrity: stale ratio-valued whole_brain_volume rows = "
                 f"{len(stale_wbv)} (must be 0)")

        rows = []
        for iid, it in items.items():
            d = dec.get(iid)
            v = d["verdict"] if d and d["verdict"] in VERDICTS else "UNJUDGED"
            row = {"item_id": iid, "cohort": it.cohort, "category": it.category,
                   "question_type": it.question_type, "subject_id": it.subject_id,
                   "benchmark_split": it.benchmark_split,
                   "grounding": grounding_of(it), "verdict": v,
                   "confidence": (d or {}).get("confidence", ""),
                   "rationale": (d or {}).get("reason", ""),
                   "n_panels": (d or {}).get("n_panels", 0),
                   "wbv_corrected": iid in wbv_ids, "age_corrected": iid in age_ids,
                   "multi_answer_candidate": multi_answer_candidate(it),
                   "question": it.question, "gold_answer": it.gold_answer}
            if v == "KEEP":
                a = annotate(it)
                row.update({k: a[k] for k in (
                    "level", "n_evidence_sources", "mri_required",
                    "freesurfer_required", "adaptive_acquisition",
                    "min_reasoning_steps", "normative_reference_needed",
                    "evidence_sources")})
            else:
                row.update({k: "" for k in (
                    "level", "n_evidence_sources", "mri_required",
                    "freesurfer_required", "adaptive_acquisition",
                    "min_reasoning_steps", "normative_reference_needed",
                    "evidence_sources")})
            rows.append(row)

        with OUT_CSV.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

        judged = [r for r in rows if r["verdict"] in VERDICTS]
        n = len(judged)
        keep = [r for r in judged if r["verdict"] == "KEEP"]
        cnt = Counter(r["verdict"] for r in judged)

        for v in VERDICTS:
            ids = sorted(r["item_id"] for r in judged if r["verdict"] == v)
            name = "keep_proposed" if v == "KEEP" else v.lower()
            (MANIFEST_DIR / f"{name}.json").write_text(json.dumps(
                {"verdict": v, "frozen": False, "n": len(ids),
                 "note": "proposed, awaiting approval; no item is deleted from the "
                         "candidate pool by this manifest",
                 "item_ids": ids}, indent=1) + "\n")

        rate = lambda f: {k: {"keep": sum(1 for r in judged if r[f] == k
                                          and r["verdict"] == "KEEP"),
                              "n": sum(1 for r in judged if r[f] == k),
                              "keep_rate_pct": pct(
                                  sum(1 for r in judged if r[f] == k
                                      and r["verdict"] == "KEEP"),
                                  sum(1 for r in judged if r[f] == k))}
                          for k in sorted({r[f] for r in judged})}
        lv = Counter(r["level"] for r in keep)
        cats = sorted({r["category"] for r in keep})
        forms = {(r["cohort"], items[r["item_id"]].question) for r in keep}
        rep = {
            "population": len(items), "judged": n,
            "unjudged": len(missing), "unusable_verdicts": len(errs),
            "counts": {v: cnt[v] for v in VERDICTS},
            "percent": {v: pct(cnt[v], n) for v in VERDICTS},
            "keep_rate_by_category": rate("category"),
            "keep_rate_by_cohort": rate("cohort"),
            "keep_rate_by_format": rate("question_type"),
            "keep_rate_by_grounding": rate("grounding"),
            "keep_population": len(keep),
            "keep_unique_subjects": len({r["subject_id"] for r in keep}),
            "keep_unique_forms": len(forms),
            "keep_by_split": dict(Counter(r["benchmark_split"] for r in keep)),
            "depth": {"counts": {k: lv[k] for k in LEVELS},
                      "percent": {k: pct(lv[k], len(keep)) for k in LEVELS},
                      "L2_plus_L3": lv[LEVELS[1]] + lv[LEVELS[2]],
                      "L2_plus_L3_percent": pct(lv[LEVELS[1]] + lv[LEVELS[2]],
                                                len(keep)),
                      "by_category": {c: {k: sum(1 for r in keep
                                                 if r["category"] == c
                                                 and r["level"] == k) for k in LEVELS}
                                      for c in cats},
                      "every_category_has_L2_or_L3": {
                          c: any(r["category"] == c and r["level"] != LEVELS[0]
                                 for r in keep) for c in cats},
                      "affects_verdict": False},
            "evidence_profile": {
                "mri_required": sum(1 for r in keep if r["mri_required"] is True),
                "freesurfer_required": sum(1 for r in keep
                                           if r["freesurfer_required"] is True),
                "multi_evidence": sum(1 for r in keep
                                      if (r["n_evidence_sources"] or 0) > 1),
                "adaptive_acquisition": sum(1 for r in keep
                                            if r["adaptive_acquisition"] is True),
                "evidence_source_counts": dict(sorted(
                    Counter(r["n_evidence_sources"] for r in keep).items())),
                "panels_attached": sum(1 for r in keep if r["n_panels"]),
            },
            "corrections": {
                "whole_brain_volume_items": len(wbv_ids),
                "whole_brain_volume_verdicts": dict(Counter(
                    r["verdict"] for r in judged if r["wbv_corrected"])),
                "age_items": len(age_ids),
                "age_verdicts": dict(Counter(
                    r["verdict"] for r in judged if r["age_corrected"])),
                "age_compatible_with_original_gold": sum(
                    1 for r in judged if r["age_corrected"]
                    and r["verdict"] != "FLAG_GOLD_PROBLEM"),
                "stale_pre_correction_rows": len(stale_wbv),
                "gold_labels_modified": 0, "question_text_modified": 0,
            },
            "manifests": {v: rel(MANIFEST_DIR / (
                "keep_proposed.json" if v == "KEEP" else f"{v.lower()}.json"))
                for v in VERDICTS},
            "frozen": False,
            "flagged_items_deleted": 0,
        }
        OUT_JSON.write_text(json.dumps(rep, indent=1, default=str) + "\n")
        log.table("verdicts", [{"verdict": v, "n": cnt[v], "%": pct(cnt[v], n)}
                               for v in VERDICTS])
        log.table("depth (KEEP)", [{"level": k, "n": lv[k],
                                    "%": pct(lv[k], len(keep))} for k in LEVELS])
        log.info(f"KEEP {len(keep)} items | {rep['keep_unique_subjects']} subjects | "
                 f"{rep['keep_unique_forms']} forms")
        log.info(f"manifests -> {rel(MANIFEST_DIR)} (proposed, NOT frozen)")
        log.info(f"wrote {rel(OUT_JSON)}")


if __name__ == "__main__":
    main()
