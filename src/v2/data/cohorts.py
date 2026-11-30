#!/usr/bin/env python
"""Load and harmonise the six NeuroQA cohort measurement tables."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from v2.data.measurements import FREESURFER_COHORTS, available
from v2.paths import COHORT_METADATA


@dataclass(frozen=True)
class CohortSpec:
    name: str
    filename: str
    id_column: str
    session_column: str
    session_match: str           # "exact" | "prefix"
    t1_column: str | None
    t2_column: str | None
    demographics: tuple[str, ...]
    restricted: tuple[str, ...]


_R_COMMON = ("DX",)
COHORTS: dict[str, CohortSpec] = {
    "ABCD": CohortSpec(
        "ABCD", "abcd_neuroqa_merged.csv", "abcd_subject_id", "session_bids", "prefix",
        "T1w_image_path", "T2w_image_path", ("age", "sex"),
        _R_COMMON + ("cognitive_group", "prev_cognitive_group", "prev_NIH_TotalComp",
                     "height_cm", "weight_kg")),
    "ADNI": CohortSpec(
        "ADNI", "adni_neuroqa_merged.csv", "adni_subject_id", "session_date", "exact",
        "T1w_image_path", None, ("age", "sex"),
        _R_COMMON + ("research_group", "CDR_SOB", "MMSE", "MoCA", "ADAS13", "FAQ",
                     "APOE4", "ABETA", "TAU", "PTAU", "education_years", "handedness")),
    "HCP-Aging": CohortSpec(
        "HCP-Aging", "hcpaging_neuroqa_merged.csv", "hcpaging_subject_id", "session_id",
        "exact", "T1w_image_path", "T2w_image_path", ("age", "sex", "site"),
        _R_COMMON + ("cognitive_group", "MoCA_Total")),
    "HCP-Development": CohortSpec(
        "HCP-Development", "hcpdev_neuroqa_merged.csv", "hcpdev_subject_id", "session_id",
        "exact", "T1w_image_path", "T2w_image_path", ("age", "sex", "site"),
        _R_COMMON + ("cognitive_group", "MMSE_Total")),
    "HCP-YA": CohortSpec(
        "HCP-YA", "hcpya_neuroqa_merged.csv", "hcpya_subject_id", "session_name", "exact",
        "T1w_image_path", "T2w_SPC1_image_path", ("age", "sex"),
        _R_COMMON + ("cognitive_group", "MMSE")),
    "PPMI": CohortSpec(
        "PPMI", "ppmi_neuroqa_merged.csv", "ppmi_subject_id", "session_date", "exact",
        "T1w_image_path", "T2w_image_path", ("age", "sex"),
        _R_COMMON + ("research_group", "primary_diagnosis", "cognitive_category", "MoCA",
                     "UPDRS_III_total", "hoehn_yahr", "education_years", "handedness")),
}

RESTRICTED_PREFIXES = ("NIH_", "CBCL_", "NEO_", "UPDRS_", "CSF_", "DaTScan_", "feat_",
                       "HVLT_", "prev_", "BSI_", "SNT_", "UCSD_", "SAA_", "LRRK2_",
                       "GBA_", "SNCA_")


def subject_hash(cohort: str, subject_id: str) -> str:
    """The NeuroQA benchmark's subject identifier."""
    return hashlib.sha256(f"{cohort}|{subject_id}".encode()).hexdigest()[:16]


def is_restricted(cohort: str, column: str) -> bool:
    spec = COHORTS[cohort]
    return column in spec.restricted or column.startswith(RESTRICTED_PREFIXES)


@lru_cache(maxsize=None)
def load(cohort: str) -> pd.DataFrame:
    """One harmonised row per (subject, session) for `cohort`."""
    if cohort not in COHORTS:
        raise KeyError(f"{cohort} has no FreeSurfer measurement table; "
                       f"cohorts with one are {FREESURFER_COHORTS}")
    spec = COHORTS[cohort]
    df = pd.read_csv(COHORT_METADATA / spec.filename, low_memory=False)
    sid = df[spec.id_column].astype(str)
    df = pd.concat([df, pd.DataFrame({
        "subject_id": sid,
        "session": df[spec.session_column].astype(str),
        "subject_key": cohort + "|" + sid,
        "h": [subject_hash(cohort, s) for s in sid],
    }, index=df.index)], axis=1)
    return df


@lru_cache(maxsize=None)
def _index(cohort: str) -> dict:
    """(h, session) -> row position, plus h -> the subject's sessions."""
    df = load(cohort)
    exact: dict[tuple[str, str], int] = {}
    by_h: dict[str, list[tuple[str, int]]] = {}
    for pos, (h, ses) in enumerate(zip(df["h"], df["session"])):
        exact.setdefault((h, ses), pos)
        by_h.setdefault(h, []).append((ses, pos))
    return {"exact": exact, "by_h": by_h}


def resolve_row(cohort: str, h: str, session: str | None) -> int | None:
    """Row position for one (subject, session), or None if it does not resolve."""
    idx = _index(cohort)
    if session is not None:
        pos = idx["exact"].get((h, str(session)))
        if pos is not None:
            return pos
        if COHORTS[cohort].session_match == "prefix":
            cand = [p for s, p in idx["by_h"].get(h, []) if s.startswith(str(session))]
            if len(cand) == 1:
                return cand[0]
            if len(cand) > 1:
                return None
    rows = idx["by_h"].get(h, [])
    return rows[0][1] if len(rows) == 1 else None


def _row(cohort: str, row_pos):
    """Fetch a row, refusing an unresolved position with a message that says why."""
    if row_pos is None or not isinstance(row_pos, (int,)):
        raise ValueError(
            f"unresolved row for cohort={cohort!r} (row_pos={row_pos!r}). The subject has "
            "several sessions and none resolved uniquely; pass the manifest's session.")
    return load(cohort).iloc[row_pos]


def measurement_values(cohort: str, row_pos: int) -> dict[str, float | None]:
    """Every measurement available for `cohort`, as {v2 key."""
    row = _row(cohort, row_pos)
    out: dict[str, float | None] = {}
    for key, m in available(cohort).items():
        v = row.get(m.column)
        out[key] = None if v is None or pd.isna(v) else float(v)
    return out


def demographics(cohort: str, row_pos: int) -> dict[str, object]:
    """The non-restricted demographic fields for one row."""
    df = load(cohort)
    row = _row(cohort, row_pos)
    out: dict[str, object] = {}
    for c in COHORTS[cohort].demographics:
        if c in df.columns:
            v = row[c]
            out[c] = None if pd.isna(v) else (float(v) if isinstance(v, float) else str(v))
    return out


def image_paths(cohort: str, row_pos: int) -> dict[str, str | None]:
    df = load(cohort)
    row = _row(cohort, row_pos)
    spec = COHORTS[cohort]

    def g(col):
        if not col or col not in df.columns:
            return None
        v = row[col]
        return None if pd.isna(v) else str(v)
    return {"t1": g(spec.t1_column), "t2": g(spec.t2_column)}


_SEX_VALID = {"Male", "Female"}
_AGE_BAND = __import__("re").compile(r"^\s*\d+\s*-\s*\d+\s*$|^\s*\d+\+\s*$")


def normalize_sex(value) -> str | None:
    """'Male' / 'Female', or None for missing and for the out-of-vocabulary codes."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    return s if s in _SEX_VALID else None


def normalize_age(value) -> tuple[float | None, str | None]:
    """-> (age_years, age_band)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None, None
    s = str(value).strip()
    if _AGE_BAND.match(s):
        return None, s
    try:
        return float(s), None
    except ValueError:
        return None, None


def normalized_demographics(cohort: str, row_pos: int) -> dict[str, object]:
    """`demographics()` plus `age_years`, `age_band`, `sex` normalised."""
    raw = demographics(cohort, row_pos)
    years, band = normalize_age(raw.get("age"))
    out = dict(raw)
    out["age_years"] = years
    out["age_band"] = band
    out["sex"] = normalize_sex(raw.get("sex"))
    return out
