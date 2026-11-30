#!/usr/bin/env python
"""Age resolution."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from v2.paths import ROOT

EXACT = "exact"
BAND = "band"
UNKNOWN = "unknown"

_BAND_RE = re.compile(r"^\s*\d+\s*-\s*\d+\s*$|^\s*\d+\+\s*$")


@dataclass(frozen=True)
class ExactAgeSource:
    path: str
    key_columns: tuple[str, ...]      # columns in the exact-age file
    join_columns: tuple[str, ...]     # matching columns in the cohort frame
    value_column: str
    precision: str
    note: str
    restricted: bool = False


EXACT_SOURCES: dict[str, ExactAgeSource] = {
    "ABCD": ExactAgeSource(
        path="data/derived/abcd_exact_age.csv",
        key_columns=("abcd_subject_id", "session_nda"),
        join_columns=("abcd_subject_id", "session_nda"),
        value_column="age_exact", precision="decimal years",
        note="NDA abcd_lt01.txt interview_age (months) / 12; the cohort release's own age "
             "is rounded and runs ~0.45 yr low"),
    "HCP-YA": ExactAgeSource(
        path="data/restricted/hcpya_age_in_yrs_RESTRICTED.csv",
        key_columns=("Subject",), join_columns=("hcpya_subject_id",),
        value_column="Age_in_Yrs", precision="integer years",
        note="HCP-1200 Restricted release; the public release gives only a 5-year band",
        restricted=True),
}

RELEASE_EXACT = ("ADNI", "HCP-Aging", "HCP-Development", "PPMI")

PERMITTED: dict[str, bool] = {
    "ABCD": True,
    "ADNI": True,
    "HCP-Aging": True,
    "HCP-Development": True,
    "HCP-YA": True,
    "PPMI": True,
}


def is_band(value) -> bool:
    return isinstance(value, str) and bool(_BAND_RE.match(value))


@lru_cache(maxsize=None)
def _exact_table(cohort: str) -> dict[tuple, float]:
    """{join key tuple -> exact age}."""
    src = EXACT_SOURCES.get(cohort)
    if src is None or not PERMITTED.get(cohort, False):
        return {}
    path = ROOT / src.path
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    out: dict[tuple, float] = {}
    for _, r in df.iterrows():
        key = tuple(str(r[c]) for c in src.key_columns)
        v = pd.to_numeric(r[src.value_column], errors="coerce")
        if pd.notna(v):
            out[key] = float(v)
    return out


@dataclass(frozen=True)
class ResolvedAge:
    """The single age representation used everywhere downstream."""
    age_type: str            # exact | band | unknown
    age_years: float | None  # populated iff age_type == exact
    age_band: str | None     # populated iff age_type == band
    age_source: str

    @property
    def disclosed(self) -> str | None:
        """What the model is shown."""
        if self.age_type == EXACT:
            v = self.age_years
            return f"{v:.1f} years" if v is not None and v % 1 else \
                   (f"{int(v)} years" if v is not None else None)
        if self.age_type == BAND:
            return f"{self.age_band} years"
        return None


def resolve(cohort: str, row) -> ResolvedAge:
    """Resolve one subject's age from a harmonised cohort row."""
    src = EXACT_SOURCES.get(cohort)
    if src is not None and PERMITTED.get(cohort, False):
        table = _exact_table(cohort)
        if table:
            try:
                key = tuple(str(row[c]) for c in src.join_columns)
            except (KeyError, TypeError, IndexError):
                key = None
            if key is not None and key in table:
                return ResolvedAge(EXACT, float(table[key]), None,
                                   f"{src.path}:{src.value_column}")

    raw = row.get("age")
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ResolvedAge(UNKNOWN, None, None, "missing")
    if is_band(raw):
        return ResolvedAge(BAND, None, str(raw).strip(), "cohort_release:age")
    v = pd.to_numeric(raw, errors="coerce")
    if pd.isna(v):
        return ResolvedAge(UNKNOWN, None, None, "cohort_release:age (unparseable)")
    return ResolvedAge(EXACT, float(v), None, "cohort_release:age")


def policy_record() -> dict:
    """The age policy as data, for the run manifest."""
    return {
        "rule": "most precise legitimately available; never inferred, reconstructed or "
                "approximated; band midpoints are never computed",
        "applies_to": ["SFT", "RL", "evaluation", "judge inputs"],
        "permitted": dict(PERMITTED),
        "exact_sources": {
            k: {"path": v.path, "column": v.value_column, "precision": v.precision,
                "restricted": v.restricted, "note": v.note}
            for k, v in EXACT_SOURCES.items()},
        "release_exact_cohorts": list(RELEASE_EXACT),
        "age_types": [EXACT, BAND, UNKNOWN],
    }
