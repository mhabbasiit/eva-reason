"""Cohort-aware evidence availability + an objective next-evidence planner (v6 semantics)."""
from __future__ import annotations

from v2.data.grounding import CONCEPTS
from v2.data.sufficiency import (_errored, _sides, concept_credit, descriptive_ok, evidence_role,
                                 keys_named, laterality_requirement, normative_keys, requirement)
from v2.tools.executor import call_key
from v2.tools.registry import available_tools, cohort_choices


def seen_sets(prefix_turns):
    """evidence keys obtained so far."""
    seen, seen_n = set(), set()
    for t in prefix_turns:
        if t.get("kind") != "TOOL_CALL" or _errored(t):
            continue
        k = keys_named(str(t.get("call"))); seen |= k
        if "normative_zscore" in str(t.get("call")).lower():
            seen_n |= k
    return seen, seen_n


def availability(item) -> dict:
    ch = cohort_choices(item)
    return {"cohort": item.cohort, "tools": available_tools(item),
            "normative_measurements": ch.get("normative_zscore", {}).get("measurement", []),
            "subcortical_structures": ch.get("subcortical_volume", {}).get("structure", []),
            "laterality_structures": ch.get("laterality", {}).get("structure", []),
            "global_measures": ch.get("global_measure", {}).get("measure", []),
            "normalized_measures": ch.get("normalized_volume", {}).get("measure", [])}


def evidence_status(item, prefix_turns) -> dict:
    R, scorable = requirement(item)
    seen, seen_n = seen_sets(prefix_turns)
    role = evidence_role(item)
    out = {"scorable": scorable, "role": role, "concepts": {}}
    if not scorable:
        return out
    nk = normative_keys(item)
    for c in sorted(R):
        keys = CONCEPTS.get(c, ([], False))[0]
        pool = (set(seen_n) | descriptive_ok(item, c, seen)) if role == "normative" else seen
        missing = [k for k in keys if k not in pool]
        cn = [k for k in keys if k in nk]
        left, right, glob = _sides(keys)
        desc_allowed = set(keys) if not cn else {k for k in (left | right) if k not in nk}
        out["concepts"][c] = {"credit": concept_credit(c, item, seen, seen_n),
                              "laterality": laterality_requirement(item, c),
                              "normative_keys": cn, "missing_keys": missing,
                              "descriptive_allowed": sorted(desc_allowed & set(missing)) if role == "normative" else missing,
                              "role": role}
    out["S"] = (sum(v["credit"] for v in out["concepts"].values()) / max(1, len(out["concepts"])))
    out["sufficient"] = all(v["credit"] == 1.0 for v in out["concepts"].values())
    return out


def _structure_of(key: str):
    parts = key.split("_")
    if len(parts) >= 3 and parts[0] in ("left", "right") and parts[-1] == "volume":
        return parts[0], "_".join(parts[1:-1])
    return None, None


def candidate_calls(item, concept: str, status_c: dict) -> list[tuple[str, dict, list[str]]]:
    """executable calls that would add credit on `concept`, best first."""
    av = availability(item)
    keys = CONCEPTS.get(concept, ([], False))[0]
    left, right, glob = _sides(keys)
    mode = status_c["laterality"]
    missing = status_c["missing_keys"]
    out = []
    norm_needed = [k for k in missing if status_c["role"] == "normative" and k in status_c["normative_keys"]]
    desc_needed = [k for k in missing if k not in norm_needed and k in status_c["descriptive_allowed"]]
    for k in norm_needed:
        out.append(("normative_zscore", {"measurement": k}, [k]))
    for k in desc_needed:
        side, st = _structure_of(k)
        both_missing = st and f"left_{st}_volume" in desc_needed and f"right_{st}_volume" in desc_needed
        if both_missing and st in av["laterality_structures"]:
            out.append(("laterality", {"structure": st}, [f"left_{st}_volume", f"right_{st}_volume"]))
            break
    for k in desc_needed:
        side, st = _structure_of(k)
        if st and st in av["subcortical_structures"]:
            out.append(("subcortical_volume", {"structure": st, "hemisphere": side}, [k]))
        elif k in av["global_measures"]:
            out.append(("global_measure", {"measure": k}, [k]))
        elif k in av["normalized_measures"] and "intracranial_volume" in av["global_measures"]:
            out.append(("normalized_volume", {"measure": k, "denominator": "intracranial_volume"}, [k]))
    return out


def next_call(item, prefix_turns):
    """-> (tool, args, concept) for ONE credit-raising, executable, not-yet-made call, or None when the evidence is already sufficient / nothing attainable remains."""
    st = evidence_status(item, prefix_turns)
    if not st["scorable"] or st["sufficient"]:
        return None
    made = {str(t.get("call")) for t in prefix_turns if t.get("kind") == "TOOL_CALL"}
    for c, sc in sorted(st["concepts"].items(), key=lambda kv: (-kv[1]["credit"], kv[0])):
        if sc["credit"] == 1.0:
            continue
        for tool, args, keys in candidate_calls(item, c, sc):
            if call_key(tool, args) in made:
                continue
            return tool, args, c
    return None


def audit_text(item, prefix_turns) -> str:
    """supervisor-only."""
    av = availability(item); st = evidence_status(item, prefix_turns)
    lines = [f"Cohort {av['cohort']}. Tools available: {', '.join(av['tools'])}.",
             f"Normative z-scores exist ONLY for: {', '.join(av['normative_measurements']) or 'none'}. "
             f"Requesting any other measurement from normative_zscore returns an error; "
             f"use subcortical_volume / laterality / global_measure / normalized_volume for those."]
    if not st["scorable"]:
        lines.append("Evidence audit: open-ended family, no fixed evidence requirement.")
    else:
        need = []
        for c, sc in st["concepts"].items():
            if sc["credit"] < 1.0:
                parts = []
                for k in sc["missing_keys"]:
                    if sc["role"] == "normative" and k in sc["normative_keys"]:
                        parts.append(f"{k} via normative_zscore")
                    elif k in sc["descriptive_allowed"]:
                        parts.append(f"{k} via a descriptive tool (no normative table for it in this cohort)")
                need.append(f"{c}: " + "; ".join(parts))
        lines.append("Evidence audit: " + ("all required evidence is in hand; the question can be answered now."
                                           if st["sufficient"] else "still required -> " + "; ".join(need)))
    return "\n".join(lines)
