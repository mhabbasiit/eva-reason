#!/usr/bin/env python
"""Normative z-scores, read from the v1 PCNtoolkit run's precomputed per-subject tables."""
from __future__ import annotations

import csv
import json
from functools import lru_cache

from v2.paths import ROOT

NORM_DIR = ROOT / "results" / "normative"
BRAINCHARTS_TABLE = ROOT / "data" / "v2" / "normative" / "zscores_braincharts_v1.csv"
BRAINCHARTS_GATE = ROOT / "manifests" / "v2" / "v2_normative_gate.json"

COHORT_TAG = {"ABCD": "abcd_exact", "ADNI": "adni_base", "HCP-YA": "hcpya_exact"}

BRAINCHARTS_COHORTS = ("HCP-Aging", "HCP-Development")


@lru_cache(maxsize=1)
def _braincharts() -> tuple[dict, set]:
    """({(cohort, subject, measure)"""
    if not BRAINCHARTS_TABLE.exists() or not BRAINCHARTS_GATE.exists():
        return {}, set()
    gate = json.loads(BRAINCHARTS_GATE.read_text())
    allowed = {(c, m) for c, m in gate["allowed"]}
    out: dict[tuple[str, str, str], float] = {}
    with open(BRAINCHARTS_TABLE, newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["cohort"], row["measure"])
            if key not in allowed:
                continue
            try:
                out[(row["cohort"], str(row["subject_id"]), row["measure"])] =\
                    float(row["z"])
            except (TypeError, ValueError):
                continue
    return out, allowed

MEASUREMENT_TO_STRUCTURE = {
    "left_Hippocampus_volume": "Left-Hippocampus",
    "right_Hippocampus_volume": "Right-Hippocampus",
    "left_LatVentricle_volume": "Left-Lateral-Ventricle",
    "right_LatVentricle_volume": "Right-Lateral-Ventricle",
    "left_Amygdala_volume": "Left-Amygdala",
    "right_Amygdala_volume": "Right-Amygdala",
    "left_Caudate_volume": "Left-Caudate",
    "right_Caudate_volume": "Right-Caudate",
    "left_Putamen_volume": "Left-Putamen",
    "right_Putamen_volume": "Right-Putamen",
    "left_Pallidum_volume": "Left-Pallidum",
    "left_Accumbens_volume": "Left-Accumbens-area",
    "left_Thalamus_volume": "Left-Thalamus-Proper",
}

_DISTR = {"Left-Amygdala", "Right-Amygdala", "Left-Caudate", "Right-Caudate",
          "Left-Putamen", "Left-Pallidum", "Left-Accumbens-area",
          "Left-Thalamus-Proper"}


def _paths(structure: str, cohort: str) -> list:
    tag = COHORT_TAG.get(cohort)
    if tag is None:
        return []
    names = [f"z_{structure}_{tag}_distr.csv"] if structure in _DISTR else\
            [f"z_{structure}_{tag}.csv"]
    return [NORM_DIR / n for n in names]


@lru_cache(maxsize=None)
def _table(structure: str, cohort: str) -> dict[str, float]:
    """{subject id -> z}."""
    for p in _paths(structure, cohort):
        if not p.exists():
            continue
        out: dict[str, float] = {}
        with open(p, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    out[str(row["subject"])] = float(row["z"])
                except (KeyError, TypeError, ValueError):
                    continue
        return out
    return {}


def available_measurements(cohort: str) -> list[str]:
    """Measurement keys with a CALIBRATED normative reference for this cohort."""
    if cohort in BRAINCHARTS_COHORTS:
        _, allowed = _braincharts()
        return sorted(m for c, m in allowed if c == cohort)
    if cohort not in COHORT_TAG:
        return []
    return sorted(k for k, s in MEASUREMENT_TO_STRUCTURE.items() if _table(s, cohort))


def zscore(cohort: str, subject_id: str, measurement: str) -> tuple[float | None, str]:
    """-> (z, reason)."""
    if cohort in BRAINCHARTS_COHORTS:
        tbl, allowed = _braincharts()
        if (cohort, measurement) not in allowed:
            avail = sorted(m for c, m in allowed if c == cohort)
            return None, (f"'{measurement}' has no calibrated normative reference for "
                          f"{cohort}; available: {avail}")
        v = tbl.get((cohort, str(subject_id), measurement))
        if v is None:
            return None, "subject not present in the normative table"
        return v, "ok"
    if cohort not in COHORT_TAG:
        return None, (f"no normative model output exists for cohort {cohort}; "
                      f"available cohorts are {sorted(COHORT_TAG)}")
    s = MEASUREMENT_TO_STRUCTURE.get(measurement)
    if s is None:
        return None, (f"'{measurement}' has no normative reference; available: "
                      f"{available_measurements(cohort)}")
    t = _table(s, cohort)
    if not t:
        return None, f"no normative table for {measurement} in {cohort}"
    v = t.get(str(subject_id))
    if v is None:
        return None, f"subject not present in the normative table for {measurement}"
    return v, "ok"


def coverage() -> dict:
    return {c: available_measurements(c)
            for c in list(COHORT_TAG) + list(BRAINCHARTS_COHORTS)}
