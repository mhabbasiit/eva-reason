#!/usr/bin/env python
"""ENTRY POINT -- build the EVA-Reason v2 item population.

    PYTHONPATH=src python -m v2.data.build_items [--config configs/v2/data_v2.yaml]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from v2.data import age as AGE
from v2.data import cohorts as C
from v2.data import questions as Q
from v2.data import splits as S
from v2.data.items import SCHEMA_VERSION, Item, write_jsonl
from v2.data.measurements import available
from v2.paths import (COHORT_METADATA, ITEMS, MANIFESTS, NEUROQA_MANIFEST,
                      NEUROQA_TEMPLATES, RESULTS, ensure_dirs, rel)
from v2.util.logging import RunLogger
from v2.util.provenance import write_manifest

OUT_ITEMS = ITEMS / "items_v1.jsonl"
OUT_MANIFEST = MANIFESTS / "v2_items_v1.json"
OUT_REPORT = RESULTS / "v2_item_build_v1.json"


def build(log: RunLogger, include_sealed: bool = False) -> tuple[list[Item], dict]:
    allq = Q.load_all()
    log.info(f"manifest questions            {len(allq):>7}")

    drops: Counter = Counter()
    items: list[Item] = []
    seen_ids: set[str] = set()

    for q in allq:
        reason = Q.groundable_reason(q)
        if reason:
            drops[reason] += 1
            continue
        if q.split == S.SEALED_SPLIT and not include_sealed:
            drops["sealed_split_not_built"] += 1
            continue

        pos = C.resolve_row(q.cohort, q.h, q.session)
        if pos is None:
            drops[f"unresolved_session:{q.cohort}"] += 1
            continue

        row = C.load(q.cohort).iloc[pos]
        values = C.measurement_values(q.cohort, pos)
        avail = sorted(k for k, v in values.items() if v is not None)
        missing = sorted(k for k, v in values.items() if v is None)
        if not avail:
            drops[f"no_measurement_values:{q.cohort}"] += 1
            continue

        res_age = AGE.resolve(q.cohort, row)
        iid = Item.make_id(q.cohort, q.h, q.session, q.text, q.category,
                           q.question_type, list(q.options) if q.options else None)
        if iid in seen_ids:
            drops["duplicate_question_record"] += 1
            continue
        seen_ids.add(iid)

        items.append(Item(
            item_id=iid, schema_version=SCHEMA_VERSION,
            cohort=q.cohort, subject_id=str(row["subject_id"]),
            subject_key=str(row["subject_key"]), h=q.h,
            session=q.session, resolved_session=str(row["session"]),
            question=q.text, question_type=q.question_type, category=q.category,
            gold_answer=q.gold_answer,
            options=list(q.options) if q.options else None,
            answer_space=list(q.answer_space) if q.answer_space else None,
            benchmark_split=q.split,
            measurements=values, available_measurements=avail,
            missing_measurements=missing,
            measurement_coverage=round(len(avail) / len(values), 4) if values else 0.0,
            demographics=C.normalized_demographics(q.cohort, pos),
            images=C.image_paths(q.cohort, pos),
            age_type=res_age.age_type, age_years=res_age.age_years,
            age_band=res_age.age_band, age_source=res_age.age_source))

    log.info(f"items built                   {len(items):>7}")
    return items, dict(drops)


def report(items: list[Item], drops: dict) -> dict:
    by_cohort_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for i in items:
        by_cohort_cat[i.cohort][i.category] += 1

    miss = Counter()
    for i in items:
        for k in i.missing_measurements:
            miss[k] += 1

    leak = Counter()
    for i in items:
        for f in i.leaks():
            leak[f.split(":")[0]] += 1

    ans: dict[str, Counter] = defaultdict(Counter)
    for i in items:
        ans[f"{i.category}|{i.question_type}"][i.gold_answer] += 1

    return {
        "schema_version": SCHEMA_VERSION,
        "n_items": len(items),
        "n_subjects": len({i.h for i in items}),
        "n_subject_sessions": len({(i.h, i.resolved_session) for i in items}),
        "by_cohort": dict(Counter(i.cohort for i in items)),
        "by_category": dict(Counter(i.category for i in items)),
        "by_question_type": dict(Counter(i.question_type for i in items)),
        "by_benchmark_split": dict(Counter(i.benchmark_split for i in items)),
        "by_role": dict(Counter(S.role_of(i.benchmark_split) for i in items)),
        "by_cohort_category": {k: dict(v) for k, v in by_cohort_cat.items()},
        "measurements_per_item": {
            "min": min(len(i.available_measurements) for i in items) if items else 0,
            "max": max(len(i.available_measurements) for i in items) if items else 0},
        "measurement_coverage": {
            "full": sum(1 for i in items if i.measurement_coverage == 1.0),
            "ge_0.90": sum(1 for i in items if i.measurement_coverage >= 0.90),
            "lt_0.50": sum(1 for i in items if i.measurement_coverage < 0.50),
            "lt_0.50_by_cohort": dict(Counter(
                i.cohort for i in items if i.measurement_coverage < 0.50)),
            "note": "recorded, not filtered. Usability depends on which measurement the "
                    "question needs; the tool layer decides per item in Step 2."},
        "most_missing_measurements": dict(miss.most_common(10)),
        "age_representation": {
            "by_type": dict(Counter(i.age_type for i in items)),
            "by_cohort_type": {c: dict(Counter(i.age_type for i in items if i.cohort == c))
                               for c in sorted({i.cohort for i in items})},
            "by_source": dict(Counter(i.age_source for i in items)),
            "policy": AGE.policy_record()},
        "leakage_screen": dict(leak),
        "answer_distribution": {k: dict(v) for k, v in sorted(ans.items())},
        "excluded_with_reason": dict(sorted(drops.items(), key=lambda x: -x[1])),
        "excluded_total": sum(drops.values()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--include-sealed", action="store_true",
                    help="build the sealed test_private split too. Not used by any "
                         "training or evaluation stage.")
    ap.add_argument("--limit", type=int, default=None, help="build a small smoke sample")
    a = ap.parse_args()

    ensure_dirs()
    with RunLogger("build_items") as log:
        items, drops = build(log, include_sealed=a.include_sealed)
        if a.limit:
            items = items[:a.limit]
            log.warn(f"--limit {a.limit}: SMOKE SAMPLE, not a usable population")

        audit = S.verify_disjoint(items)
        log.info("subject-level split disjointness verified: "
                 f"{audit['pairwise_subject_overlap']}")
        S.assert_sealed_untouched(items) if not a.include_sealed else None

        rep = report(items, drops)
        rep["split_audit"] = audit

        write_jsonl(items, OUT_ITEMS)
        OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
        OUT_REPORT.write_text(json.dumps(rep, indent=1, default=str) + "\n")
        write_manifest(
            OUT_MANIFEST, produced_by="v2.data.build_items",
            inputs=[NEUROQA_MANIFEST, NEUROQA_TEMPLATES] +
                   [COHORT_METADATA / s.filename for s in C.COHORTS.values()],
            outputs=[OUT_ITEMS, OUT_REPORT],
            config={"include_sealed": a.include_sealed, "limit": a.limit,
                    "groundable_categories": list(Q.GROUNDABLE_CATEGORIES),
                    "deferred_categories": Q.DEFERRED_CATEGORIES,
                    "roles": S.ROLES, "age_policy": AGE.policy_record()},
            summary={k: rep[k] for k in ("n_items", "n_subjects", "by_cohort", "by_role",
                                         "excluded_total")})

        log.table("items by cohort", [{"cohort": k, "items": v}
                                      for k, v in sorted(rep["by_cohort"].items())])
        log.table("items by role", [{"role": k, "items": v}
                                    for k, v in sorted(rep["by_role"].items())])
        log.info(f"wrote {rel(OUT_ITEMS)}")
        log.info(f"wrote {rel(OUT_REPORT)}")
        log.info(f"wrote {rel(OUT_MANIFEST)}")
        if rep["leakage_screen"]:
            log.warn(f"leakage screen flagged: {rep['leakage_screen']}")


if __name__ == "__main__":
    main()
