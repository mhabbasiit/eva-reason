"""Question requirements and acquisition coverage.

`required_concepts` gives the evidence concepts a question is about, `reachable_required`
restricts them to what the subject's cohort tools can return, and `touched` maps a tool
call to the concepts it acquires.
"""
from __future__ import annotations

from functools import lru_cache

from v2.data.grounding import CONCEPTS, concepts_in


def required_concepts(item) -> set:
    """Concepts the question is about, before reachability is applied."""
    return {c for c in concepts_in(item) if c in CONCEPTS}


@lru_cache(maxsize=16)
def _reachable_for_cohort(cohort: str) -> frozenset:
    """Concepts this cohort's tools can return, from the per-cohort argument vocabularies."""
    from v2.data.items import read_jsonl
    from v2.paths import ITEMS
    from v2.tools.registry import cohort_choices
    item = next(i for i in read_jsonl(ITEMS / "items_v1.jsonl") if i.cohort == cohort)
    ch = cohort_choices(item)
    keys = set()
    for tool, args in ch.items():
        if tool == "subcortical_volume":
            keys |= {f"{h}_{st}_volume" for st in args.get("structure", [])
                     for h in args.get("hemisphere", ["left", "right"])}
        elif tool == "cortical_thickness":
            keys |= {f"{h}_{r}_thickness" for r in args.get("region", [])
                     for h in args.get("hemisphere", ["left", "right"])}
        elif tool == "cortical_volume":
            keys |= {f"{h}_{r}_cortical_volume" for r in args.get("region", [])
                     for h in args.get("hemisphere", ["left", "right"])}
        elif tool == "laterality":
            keys |= {f"{h}_{st}_volume" for st in args.get("structure", [])
                     for h in ("left", "right")}
        elif tool in ("global_measure", "normalized_volume", "normative_zscore"):
            for a in ("measure", "denominator", "measurement"):
                keys |= set(args.get(a, []))
    return frozenset(c for c, (ks, _vis) in CONCEPTS.items()
                     if any(k in keys for k in ks))


def reachable_required(item) -> set:
    """Required concepts intersected with what this item's cohort tools return."""
    return required_concepts(item) & set(_reachable_for_cohort(item.cohort))


_KEY2C: dict = {}
for _c, (_keys, _v) in CONCEPTS.items():
    for _k in _keys:
        _KEY2C.setdefault(_k.lower(), set()).add(_c)


def touched(call_text: str) -> set:
    """Concepts a tool call acquires: measurement keys named in the call, or structured arguments."""
    s = (call_text or "").lower()
    out = set()
    for k, cs in _KEY2C.items():
        if k in s:
            out |= cs
    for c, (keys, _v) in CONCEPTS.items():
        for k in keys:
            core = [p for p in k.lower().replace("_", " ").split()
                    if p not in ("left", "right", "volume", "thickness", "total")]
            if core and all(p in s for p in core):
                out.add(c)
    return out

