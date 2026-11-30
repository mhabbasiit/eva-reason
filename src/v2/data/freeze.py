#!/usr/bin/env python
"""ENTRY POINT -- freeze the v2 population and the normative setup.

    PYTHONPATH=src python -m v2.data.freeze
"""
from __future__ import annotations

import json
from collections import Counter
from itertools import combinations

from v2.data import cohorts as C
from v2.data import measurements as M
from v2.data import questions as Q
from v2.data import splits as S
from v2.data.items import read_jsonl
from v2.paths import (COHORT_METADATA, ITEMS, MANIFESTS, NEUROQA_MANIFEST,
                      NEUROQA_TEMPLATES, RESULTS, ROOT, SPLIT_MANIFEST, rel)
from v2.tools import normative as NORM
from v2.tools.registry import available_tools, schemas
from v2.util.logging import RunLogger
from v2.util.provenance import sha256_file, utc_now

FREEZE_ID = "eva-reason-v2-population-1"
OUT = MANIFESTS / "v2_population_FROZEN.json"

INPUTS = [
    NEUROQA_MANIFEST, SPLIT_MANIFEST, NEUROQA_TEMPLATES,
    ROOT / "data" / "v2" / "normative" / "zscores_braincharts_v1.csv",
    MANIFESTS / "v2_normative_gate.json",
    MANIFESTS / "v2_normative_precompute.json",
    MANIFESTS / "v2_deferred_forms.json",
    ROOT / "data" / "external" / "lifespan_57K_82sites.zip",
    ROOT / "data" / "derived" / "abcd_exact_age.csv",
    ROOT / "data" / "restricted" / "hcpya_age_in_yrs_RESTRICTED.csv",
]


def main() -> None:
    with RunLogger("freeze") as log:
        items = list(read_jsonl(ITEMS / "items_v1.jsonl"))
        n = len(items)
        log.info(f"population {n} items, {len({i.h for i in items})} subjects")

        by_role = Counter(S.role_of(i.benchmark_split) for i in items)
        subs_by_role: dict[str, set] = {}
        for i in items:
            subs_by_role.setdefault(S.role_of(i.benchmark_split), set()).add(i.h)
        overlaps = {f"{a}&{b}": len(subs_by_role[a] & subs_by_role[b])
                    for a, b in combinations(sorted(subs_by_role), 2)}
        leaks = {k: v for k, v in overlaps.items() if v}
        sealed = sum(1 for i in items if i.benchmark_split == S.SEALED_SPLIT)

        gate = json.loads((MANIFESTS / "v2_normative_gate.json").read_text())
        allowed = {(c, m) for c, m in gate["allowed"]}
        blocked = {(c, m) for c, m, _ in gate["blocked"]}
        seen_by_cohort: dict[str, list] = {}
        menu_violations = []
        for i in items:
            if i.cohort in seen_by_cohort:
                continue
            sc = {s["name"]: s for s in schemas(i)}
            offered = (sc["normative_zscore"]["arguments"][0]["choices"]
                       if "normative_zscore" in sc else [])
            seen_by_cohort[i.cohort] = offered
            for m in offered:
                if (i.cohort, m) in blocked:
                    menu_violations.append(f"{i.cohort}:{m} is blocked but offered")
                if i.cohort in NORM.BRAINCHARTS_COHORTS and (i.cohort, m) not in allowed:
                    menu_violations.append(f"{i.cohort}:{m} not in the calibrated set")
            if i.cohort == "PPMI" and offered:
                menu_violations.append("PPMI offers normative measures")

        doc = {
            "freeze_id": FREEZE_ID, "frozen_utc": utc_now(),
            "population": {
                "items": n, "subjects": len({i.h for i in items}),
                "subject_sessions": len({(i.h, i.resolved_session) for i in items}),
                "by_cohort": dict(sorted(Counter(i.cohort for i in items).items())),
                "by_category": dict(sorted(Counter(i.category for i in items).items())),
                "by_question_type": dict(Counter(i.question_type for i in items)),
                "by_role": dict(sorted(by_role.items())),
                "subjects_per_role": {k: len(v) for k, v in sorted(subs_by_role.items())},
                "pairwise_subject_overlap": overlaps,
                "subject_disjoint": not leaks,
                "sealed_items_present": sealed,
            },
            "normative": {
                "tool": "normative_zscore", "outputs": ["z"],
                "withheld": ["expected_value", "prediction_interval"],
                "withheld_reason": "pcntoolkit returns predictive moments in an internal "
                                   "scaled space; the transform to mm^3 is not established",
                "reference_model": "lifespan_57K_82sites",
                "covariates": "age+sex+site",
                "calibrated_cells": len(allowed), "blocked_cells": len(blocked),
                "blocked": [list(x) for x in sorted(blocked)],
                "cohorts_served": sorted({c for c, _ in allowed}),
                "excluded_cohorts": ["PPMI"],
                "unsupported_measures": ["cortical thickness (atlas mismatch)",
                                         "WM-hypointensities (no IDP)",
                                         "whole-brain volume (no IDP)",
                                         "total ventricular volume (no IDP)"],
                "menu_offers": {c: sorted(v) for c, v in sorted(seen_by_cohort.items())},
                "menu_violations": menu_violations,
            },
            "deferrals": {
                "categories": sorted(Q.DEFERRED_CATEGORIES),
                "forms": len(json.loads(
                    (MANIFESTS / "v2_deferred_forms.json").read_text())["forms"]),
            },
            "inputs_sha256": {rel(p): (sha256_file(p) if p.exists() else None)
                              for p in INPUTS},
            "artefacts_sha256": {
                rel(ITEMS / "items_v1.jsonl"): sha256_file(ITEMS / "items_v1.jsonl"),
            },
            "measurements_per_cohort": {c: len(M.available(c))
                                        for c in sorted({i.cohort for i in items})},
        }
        OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")

        log.table("roles", [{"role": k, "items": v,
                             "subjects": len(subs_by_role[k])} for k, v in sorted(by_role.items())])
        log.info(f"subject disjoint: {not leaks}  overlaps={overlaps}")
        log.info(f"sealed items present: {sealed}")
        log.info(f"normative menu violations: {len(menu_violations)}")
        for c, v in sorted(seen_by_cohort.items()):
            log.info(f"  {c:<17}normative choices offered: {len(v)}")
        log.info(f"wrote {rel(OUT)}")
        if leaks or sealed or menu_violations:
            raise SystemExit("FREEZE FAILED — see the manifest")
        log.info("FREEZE OK")


if __name__ == "__main__":
    main()
