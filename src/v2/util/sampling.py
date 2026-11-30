#!/usr/bin/env python
"""Deterministic, stratified item selection for supervision generation."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict


def _rank(salt: str, item_id: str) -> str:
    return hashlib.sha256(f"{salt}|{item_id}".encode()).hexdigest()


def stratified_sample(items, n: int, salt: str, strata=("cohort", "category")) -> list:
    """`n` items, spread as evenly as the strata allow."""
    if n >= len(items):
        return sorted(items, key=lambda i: _rank(salt, i.item_id))

    cells: dict[tuple, list] = defaultdict(list)
    for it in items:
        cells[tuple(getattr(it, s) for s in strata)].append(it)
    for k in cells:
        cells[k].sort(key=lambda i: _rank(salt, i.item_id))

    quota = {k: 0 for k in cells}
    remaining, order = n, sorted(cells, key=lambda k: (len(cells[k]), k))
    while remaining > 0:
        progressed = False
        for k in order:
            if remaining == 0:
                break
            if quota[k] < len(cells[k]):
                quota[k] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    out = []
    for k in sorted(cells):
        out.extend(cells[k][:quota[k]])
    return sorted(out, key=lambda i: _rank(salt, i.item_id))


def allocation_report(selected, strata=("cohort", "category")) -> dict:
    cells: dict[str, int] = defaultdict(int)
    for it in selected:
        cells["|".join(str(getattr(it, s)) for s in strata)] += 1
    return {"n": len(selected), "cells": len(cells),
            "min_per_cell": min(cells.values()) if cells else 0,
            "max_per_cell": max(cells.values()) if cells else 0,
            "by_cell": dict(sorted(cells.items()))}
