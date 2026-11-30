#!/usr/bin/env python
"""ENTRY POINT -- freeze the final EVA-Reason KEEP dataset.

    PYTHONPATH=src python -m v2.data.freeze_keep --freeze
"""
from __future__ import annotations

import argparse
import hashlib
import json

from v2.data.items import read_jsonl
from v2.data.reasoning_depth import annotate
from v2.paths import ITEMS, MANIFESTS, RESULTS, rel
from v2.tools import normative as NORM
from v2.tools.registry import available_tools
from v2.util.logging import RunLogger
from v2.util.provenance import sha256_file, utc_now

VERSION = "eva-reason-v2-keep-1"
DECISIONS = RESULTS / "v2_usability_full_decisions.jsonl"
CORRECTIONS = ITEMS / "corrections_v1.json"
KEEP_MANIFEST = ITEMS / "manifests" / "keep_proposed.json"
OUT = MANIFESTS / "eva_reason_v2_keep_frozen.json"


def digest(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"),
                   default=str).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", action="store_true",
                    help="write the manifest; without it, only verify and report")
    a = ap.parse_args()
    with RunLogger("freeze_keep") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        keep_ids = json.loads(KEEP_MANIFEST.read_text())["item_ids"]
        corr = json.loads(CORRECTIONS.read_text())["corrections"]
        absent = [i for i in keep_ids if i not in items]
        if absent:
            log.info(f"{len(absent)} KEEP items were not built from these tables and are left out")
            keep_ids = [i for i in keep_ids if i in items]
        log.info(f"freezing {len(keep_ids)} KEEP items of {len(items)} candidates")

        records, splits, cats, cohs, fmts, depth = [], {}, {}, {}, {}, {}
        for iid in sorted(keep_ids):
            it = items[iid]
            d = annotate(it)
            rec = {
                "item_id": iid,
                "tools": sorted(available_tools(it)),
                "split": it.benchmark_split,
                "cohort": it.cohort, "subject_id": it.subject_id,
                "subject_hash": it.h, "session": it.resolved_session,
                "category": it.category, "question_type": it.question_type,
                "question": it.asked(),
                "question_original": it.question,
                "question_corrected": it.question_text_v2 is not None,
                "gold_answer": it.gold_answer,
                "options": it.options, "answer_space": it.answer_space,
                "age_type": it.age_type, "age_years": it.age_years,
                "age_band": it.age_band, "age_source": it.age_source,
                "panels": [p.name for p in _panels(it)],
                "available_measurements": it.available_measurements,
                "normative_measurements": sorted(
                    NORM.available_measurements(it.cohort)),
                "depth": {k: d[k] for k in (
                    "level", "n_evidence_sources", "mri_required",
                    "freesurfer_required", "adaptive_acquisition",
                    "min_reasoning_steps")},
            }
            if it.item_id in corr:
                rec["correction_provenance"] = corr[it.item_id]
            records.append(rec)
            for tally, key in ((splits, it.benchmark_split), (cats, it.category),
                               (cohs, it.cohort), (fmts, it.question_type),
                               (depth, d["level"])):
                tally[key] = tally.get(key, 0) + 1

        problems = []
        if len(records) != len(set(r["item_id"] for r in records)):
            problems.append("duplicate item_id in the KEEP set")
        if "test_private" in splits:
            problems.append("sealed split test_private present in a frozen set")
        if any(not r["gold_answer"] for r in records):
            problems.append("an item has no gold answer")
        if any(r["question_corrected"] and r["question"] == r["question_original"]
               for r in records):
            problems.append("an item is marked corrected but its text is unchanged")
        if len(cats) != 5:
            problems.append(f"expected 5 categories, found {sorted(cats)}")
        if any((items[r["item_id"]].measurements.get("whole_brain_volume") or 1e9) < 1000
               for r in records):
            problems.append("a stale ratio-valued whole_brain_volume survived")
        for p in problems:
            log.info(f"INTEGRITY FAILURE: {p}")

        payload = {
            "version": VERSION, "frozen_at_utc": utc_now(),
            "frozen": not problems and a.freeze,
            "n_items": len(records),
            "n_subjects": len({r["subject_id"] for r in records}),
            "n_forms": len({(r["cohort"], r["question_original"]) for r in records}),
            "by_split": splits, "by_category": cats, "by_cohort": cohs,
            "by_format": fmts, "by_depth": depth,
            "questions_corrected": sum(1 for r in records if r["question_corrected"]),
            "evidence_config": {
                "tools_by_cohort": {c: sorted(available_tools(
                    next(i for i in items.values() if i.cohort == c)))
                    for c in sorted(cohs)},
                "normative_model": "PCNtoolkit braincharts lifespan_57K_82sites "
                                   "(Rutherford 2022)",
                "normative_covariates": ["age", "sex", "site"],
                "normative_gate": rel(MANIFESTS / "v2_normative_gate.json"),
                "panel_representations": ["R1HB", "R1VH"],
                "panel_naming": 'sha256("<roi>|<cohort>|<subject_id>")[:16]',
            },
            "provenance": {
                "items_file": {"path": rel(ITEMS / "items_v1.jsonl"),
                               "sha256": sha256_file(ITEMS / "items_v1.jsonl")},
                "decisions_file": {"path": rel(DECISIONS),
                                   "sha256": sha256_file(DECISIONS) if DECISIONS.exists() else None},
                "corrections_file": {"path": rel(CORRECTIONS),
                                     "sha256": sha256_file(CORRECTIONS)},
            },
            "policy": {
                "gold_labels_modified": 0,
                "original_question_text_modified": 0,
                "flagged_items_deleted": 0,
                "depth_is_annotation_only": True,
                "selection_used_model_accuracy": False,
            },
            "integrity_problems": problems,
            "items": records,
        }
        payload["content_hash"] = digest(
            {k: v for k, v in payload.items() if k != "content_hash"})

        log.table("frozen set", [{"axis": k, "value": json.dumps(payload[k])}
                                 for k in ("by_split", "by_category", "by_cohort",
                                           "by_format", "by_depth")])
        log.info(f"{payload['n_items']} items | {payload['n_subjects']} subjects | "
                 f"{payload['n_forms']} forms | corrected text "
                 f"{payload['questions_corrected']}")
        log.info(f"content hash {payload['content_hash']}")
        if problems:
            log.info("NOT FROZEN: integrity failures above")
        elif a.freeze:
            OUT.write_text(json.dumps(payload, indent=1, default=str) + "\n")
            log.info(f"FROZEN -> {rel(OUT)} ({OUT.stat().st_size/1e6:.1f} MB)")
        else:
            log.info("verification only; pass --freeze to write the manifest")


def _panels(it):
    from v2.data.grounding import concepts_in
    from v2.eval.usability import panels_for
    return panels_for(it, concepts_in(it))


if __name__ == "__main__":
    main()
