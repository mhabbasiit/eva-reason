#!/usr/bin/env python
"""Splits for EVA-Reason v2."""
from __future__ import annotations

from collections import Counter
from itertools import combinations

ROLES = {"TRAIN": "train", "VAL": "val", "TEST": "test_public", "SEALED": "test_private"}
BENCH_TO_ROLE = {v: k for k, v in ROLES.items()}

SEALED_SPLIT = "test_private"


def role_of(benchmark_split: str) -> str:
    if benchmark_split not in BENCH_TO_ROLE:
        raise KeyError(f"unknown benchmark split {benchmark_split!r}; "
                       f"expected one of {sorted(BENCH_TO_ROLE)}")
    return BENCH_TO_ROLE[benchmark_split]


def assert_sealed_untouched(items) -> None:
    """Raise if any item comes from the sealed population."""
    bad = [i for i in items if getattr(i, "benchmark_split", None) == SEALED_SPLIT]
    if bad:
        raise RuntimeError(
            f"{len(bad)} items from the SEALED split ({SEALED_SPLIT}) reached a v2 stage. "
            "The sealed population is never read; filter by role before loading.")


def verify_disjoint(items) -> dict:
    """Confirm subject-level disjointness across roles."""
    by_role: dict[str, set[str]] = {}
    for i in items:
        by_role.setdefault(role_of(i.benchmark_split), set()).add(i.h)
    overlaps = {f"{a}&{b}": len(by_role[a] & by_role[b])
                for a, b in combinations(sorted(by_role), 2)}
    leaks = {k: v for k, v in overlaps.items() if v}
    if leaks:
        raise RuntimeError(f"subject leakage across roles: {leaks}")
    return {"subjects_per_role": {k: len(v) for k, v in sorted(by_role.items())},
            "items_per_role": dict(Counter(role_of(i.benchmark_split) for i in items)),
            "pairwise_subject_overlap": overlaps}


def select(items, role: str):
    """Items for one role."""
    if role == "SEALED":
        raise RuntimeError("the SEALED split is never read by a v2 stage")
    want = ROLES[role]
    return [i for i in items if i.benchmark_split == want]
