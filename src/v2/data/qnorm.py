#!/usr/bin/env python
"""Question-form normalisation, shared by the coverage audit and the deferral registry."""
from __future__ import annotations

import re

_WS = re.compile(r"\s+")
_MM3 = re.compile(r"mm\s*(?:\^?3|³|-?cubed)", re.I)
_BAND_YO = re.compile(r"\b\d{1,3}\s*-\s*\d{1,3}\s*-\s*year\s*-\s*old\b", re.I)
_PLUS_YO = re.compile(r"\b\d{1,3}\s*\+\s*-\s*year\s*-\s*old\b", re.I)
_AGE_YO = re.compile(r"\b\d{1,3}\s*-\s*year\s*-\s*old\b", re.I)
_BAND_RANGE = re.compile(r"\b\d{1,3}\s*-\s*\d{1,3}\s+years?\s+old\b", re.I)
_SUBJ_AGE = re.compile(r"subject\s+age\s*:\s*\d{1,3}(?:\.\d+)?", re.I)
_AGE_COLON = re.compile(r"\bage\s*:\s*\d{1,3}(?:\.\d+)?", re.I)
_NUM = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")


def normalize(q: str) -> str:
    """Instantiated question -> its template form."""
    s = str(q).strip().lower()
    s = _MM3.sub("mm3", s)
    s = _BAND_YO.sub("<ageband>-year-old", s)
    s = _PLUS_YO.sub("<ageband>-year-old", s)
    s = _BAND_RANGE.sub("<ageband> years old", s)
    s = _AGE_YO.sub("<age>-year-old", s)
    s = _SUBJ_AGE.sub("subject age: <age>", s)
    s = _AGE_COLON.sub("age: <age>", s)
    s = _NUM.sub("<num>", s)
    s = _WS.sub(" ", s).strip()
    return s


