#!/usr/bin/env python
"""Family-aware evidence sufficiency, v6. `morphology` is NOT an atomic concept.

VERSION v6: v5 + NORMATIVE-WHERE-AVAILABLE. For a normative family, a required concept
whose cohort has NO normative measurement (thalamus in HCP-Aging / HCP-Development,
white matter in ABCD, ...) was unsatisfiable under v5: sufficiency could never be reached,
every FINAL on such an item was "premature", and teacher arbitration kept "requesting"
evidence no tool can return (the invalid normative_zscore(thalamus) targets dropped in
iterations 1 and 2 were this). v6 counts descriptive evidence for exactly those KEYS (`_pool`, per key: a
side with a normative table still needs normative_zscore; a side without one counts
when measured descriptively). Keys that have a normative table are unchanged.
v6 also ignores calls that returned an error: they produced no evidence (`_errored`).
v5 is frozen as sufficiency_v5.frozen.py.

VERSION v5: v4 turn semantics (validated 32/32) + continuous partial credit at the
logical-group level. See `concept_credit`.

The manual audit showed why it cannot be: `morphology` is a catch-all whose key list is
an arbitrary three (left hippocampus, total ventricular, whole brain), so "sufficiency"
fired the moment a call named any one of them. 88.1% of morphology-only rows were flagged
as over-acquiring, and detector/manual agreement was 17/30.

The replacement derives requirements from the FROZEN QUESTION FORM and its ANSWER SPACE,
never from the gold:

  EXPLICIT-CANDIDATE family   the options name concrete measurable structures, so the
                              decision needs exactly those. Sufficiency is auditable.
  OPEN-ENDED family           "what is the most prominent structural finding", "any
                              deviations for this age" -- no defensible finite evidence
                              set exists. Marked UNSCORABLE. No sufficiency, no
                              acquired-after-sufficiency, no premature-final label.

Deliberately NOT done: inventing a fixed hippocampus+ventricle+whole-brain requirement to
keep the metric computable. That would hard-code an exhaustive policy and re-create the
over-acquisition this work exists to remove.
"""
from __future__ import annotations

import re

from v2.data.grounding import CONCEPTS
from v2.data.requirements import _reachable_for_cohort, required_concepts

_OPTION_CONCEPT = {
    "hippocamp": "hippocampus", "ventric": "ventricles", "caudate": "caudate",
    "thalam": "thalamus", "putamen": "putamen", "pallidum": "pallidum",
    "amygdala": "amygdala", "accumbens": "accumbens", "white matter": "white matter",
    "gray matter": "gray matter", "grey matter": "gray matter",
    "brain volume": "brain volume", "intracranial": "intracranial",
    "entorhinal": "entorhinal", "cortical thick": "cortical thickness",
}
ATOMIC_EXCLUDED = {"morphology"}


def candidates_from_options(item) -> set:
    """Measurable concepts the ANSWER SPACE itself names. Gold is never consulted."""
    out = set()
    for o in (item.answer_space or []):
        s = str(o).lower()
        for frag, c in _OPTION_CONCEPT.items():
            if frag in s:
                out.add(c)
    return out


def requirement(item):
    """-> (R, scorable). R is the auditable evidence set for this item's family."""
    base = required_concepts(item) - ATOMIC_EXCLUDED
    cands = candidates_from_options(item)
    R = (base | cands) & set(_reachable_for_cohort(item.cohort))
    return R, bool(R)


_COMPARATIVE = re.compile(r"which side|\bleft\b.*\bright\b|\bright\b.*\bleft\b|"
                          r"smaller than the|larger than the|asymmetr", re.I)
_STRUCTURE_LEVEL = re.compile(r"\baverage\b|\bboth\b|\boverall\b|volume of the|"
                              r"\bbilateral", re.I)


def _sides(keys):
    left = {k for k in keys if k.startswith("left_")}
    right = {k for k in keys if k.startswith("right_")}
    glob = {k for k in keys if not k.startswith(("left_", "right_"))}
    return left, right, glob


def laterality_requirement(item, concept: str) -> str:
    """How this FAMILY must evidence `concept`. Derived from the question form and answer
    space only -- never from the gold.

      'both'   the decision is a left/right comparison, or the concept has no aggregate
               measure and the claim is about the structure rather than one side
      'either' an aggregate measure settles it (e.g. total ventricular volume for
               "are the ventricles enlarged"), otherwise both sides
      'one'    the family names a single side and does not compare

    Not applied universally: requiring both hemispheres everywhere is exactly the
    over-acquisition this work removes, and it was the detector's last systematic error.
    """
    keys = CONCEPTS.get(concept, ([], False))[0]
    left, right, glob = _sides(keys)
    if not (left and right):
        return "either"                      # no laterality to speak of
    text = item.asked() + " " + " ".join(str(o) for o in (item.answer_space or []))
    if _COMPARATIVE.search(text):
        return "both"
    named = set(m.lower() for m in re.findall(r"\b(left|right)\b", text, re.I))
    if len(named) == 1:
        return "one"
    return "either" if glob else "both"


_NORMATIVE_FAMILY = re.compile(
    r"enlarg|normal[- ]?siz|\bnormal\b|within expected|below expected|above expected|"
    r"expected (range|size|volume|limits)|abnormal|deviat|atroph|reduc|most prominent|"
    r"typical|for (this|a) \d|age[- ]related|median", re.I)


def evidence_role(item) -> str:
    """'normative' when the decision is subject-relative; 'descriptive' otherwise."""
    text = item.asked() + " " + " ".join(str(o) for o in (item.answer_space or []))
    return "normative" if _NORMATIVE_FAMILY.search(text) else "descriptive"


_NORM_AVAIL: dict = {}


def _normative_available(item, concept) -> bool:
    """does this item's cohort expose a normative z-score for any key of the concept?"""
    k = (item.cohort, concept)
    if k not in _NORM_AVAIL:
        from v2.tools.registry import cohort_choices
        norm = set(cohort_choices(item).get("normative_zscore", {}).get("measurement", []))
        _NORM_AVAIL[k] = bool(set(CONCEPTS.get(concept, ([], False))[0]) & norm)
    return _NORM_AVAIL[k]


_NORM_KEYS: dict = {}


def normative_keys(item) -> set:
    """measurement keys with a calibrated normative z-score in this item's cohort"""
    if item.cohort not in _NORM_KEYS:
        from v2.tools.registry import cohort_choices
        _NORM_KEYS[item.cohort] = set(cohort_choices(item).get("normative_zscore", {}).get("measurement", []))
    return _NORM_KEYS[item.cohort]


def _pool(item, concept, seen_keys, seen_norm):
    """evidence pool for a normative family (v6, per KEY): a key that HAS a normative
    table in this cohort counts only when obtained through normative_zscore; a key
    without one (right thalamus in HCP-YA/ADNI, white matter in ABCD, ...) counts when
    measured descriptively. Descriptive families use every measured key."""
    if evidence_role(item) == "normative" and seen_norm is not None:
        return set(seen_norm) | descriptive_ok(item, concept, seen_keys)
    return seen_keys


def descriptive_ok(item, concept, seen_keys) -> set:
    """keys of `concept` that may count DESCRIPTIVELY in a normative family (v6):
       - every key, when the cohort has no normative table for the concept at all;
       - otherwise only a LATERAL side that lacks its own table (right thalamus in
         HCP-YA / ADNI) -- never the aggregate alternative of an 'either' requirement,
         which is exactly the raw-aggregate shortcut the v4 audit ruled out."""
    keys = CONCEPTS.get(concept, ([], False))[0]
    nk = normative_keys(item)
    cn = [k for k in keys if k in nk]
    if not cn:
        return {k for k in seen_keys if k in keys}
    left, right, glob = _sides(keys)
    return {k for k in seen_keys if k in (left | right) and k not in nk}


def concept_credit(concept, item, seen_keys, seen_norm=None) -> float:
    """Continuous partial credit for one concept, in [0, 1]. v5.

    Requirements are represented as LOGICAL GROUPS of evidence keys rather than a binary
    concept, so a bilateral normative requirement earns 0 / 0.5 / 1.0 as none / one /
    both sides are acquired, and an aggregate alternative is a real alternative rather
    than a double count:

        both    :  (left + right) / 2
        one     :  1 if either side seen
        either  :  max( aggregate seen , (left + right) / 2 )

    The satisfaction predicate `concept_satisfied` is exactly `concept_credit == 1.0`, so
    the validated v4 SUFFICIENCY-TURN semantics are unchanged by construction; only the
    partial-credit shape between 0 and 1 is new. Irrelevant keys cannot move this value.
    """
    keys = CONCEPTS.get(concept, ([], False))[0]
    left, right, glob = _sides(keys)
    mode = laterality_requirement(item, concept)
    pool = _pool(item, concept, seen_keys, seen_norm)
    l = 1.0 if (left & pool) else 0.0
    r = 1.0 if (right & pool) else 0.0
    g = 1.0 if (glob & pool) else 0.0
    if mode == "both":
        return (l + r) / 2.0
    if mode == "one":
        return max(l, r)
    if not (left and right):
        return g
    return max(g, (l + r) / 2.0)


def concept_satisfied(concept, item, seen_keys, seen_norm=None) -> bool:
    """seen_norm: keys obtained through the normative tool. For a normative family only
    those count; for a descriptive family any measurement of the key counts."""
    keys = CONCEPTS.get(concept, ([], False))[0]
    left, right, glob = _sides(keys)
    mode = laterality_requirement(item, concept)
    pool = _pool(item, concept, seen_keys, seen_norm)
    if mode == "both":
        return bool(left & pool) and bool(right & pool)
    if mode == "one":
        return bool((left | right) & pool)
    return bool(glob & pool) or (bool(left & pool) and bool(right & pool))


_LATERALITY = re.compile(r"laterality\(\s*structure\s*=\s*['\"]([A-Za-z]+)['\"]", re.I)


def keys_named(call_text: str) -> set:
    """measurement keys a call names, including structure=/hemisphere= argument form"""
    s = (call_text or "").lower()
    out = set()
    m = _LATERALITY.search(call_text or "")
    if m:
        st = m.group(1)
        out |= {f"left_{st}_volume", f"right_{st}_volume"}
    for c, (keys, _v) in CONCEPTS.items():
        for k in keys:
            kl = k.lower()
            if kl in s:
                out.add(k)
                continue
            core = [p for p in kl.replace("_", " ").split()
                    if p not in ("volume", "thickness", "total")]
            if core and all(p in s for p in core):
                out.add(k)
    return out


def touched(call_text, _cache={}):
    from v2.data.requirements import touched
    return touched(call_text) - ATOMIC_EXCLUDED


def _errored(t) -> bool:
    if t.get("outcome") in ("error", "parse_error", "invalid"):
        return True
    obs = t.get("observation")
    return isinstance(obs, dict) and "error" in obs and t.get("outcome") != "duplicate"


def analyse(item, tr):
    """-> dict with sufficiency turn, acquisition after it, and scorability."""
    R, scorable = requirement(item)
    calls = [t for t in tr["turns"] if t["kind"] == "TOOL_CALL" and not _errored(t)]
    keys = [str(t.get("call") or "") for t in calls]
    if not scorable:
        return {"scorable": False, "R": sorted(R), "S": None,
                "sufficiency_turn": None, "after_sufficient": 0}
    seen, seen_norm, suff, after = set(), set(), None, 0
    role = evidence_role(item)

    def done():
        return all(concept_satisfied(c, item, seen, seen_norm) for c in R)

    for i, k in enumerate(keys, start=1):
        if done():
            after += 1
            if suff is None:
                suff = i - 1
        named = keys_named(k)
        seen |= named
        if "normative_zscore" in k.lower():
            seen_norm |= named
    if done() and suff is None:
        suff = len(keys)
    cov = sum(concept_credit(c, item, seen, seen_norm) for c in R) / len(R)
    return {"scorable": True, "R": sorted(R), "S": cov, "role": role,
            "sufficiency_turn": suff, "after_sufficient": after,
            "laterality": {c: laterality_requirement(item, c) for c in sorted(R)}}
