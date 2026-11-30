"""Semantic evidence router + action mask: an EXECUTION layer between the policy's raw
tool call and the frozen tool registry.

The policy decides WHAT evidence it wants; the router decides HOW to obtain it safely:

  raw call  -> semantic request (concept, measurement key(s), side, evidence_type)
            -> ordered valid bindings for THIS cohort (normative where a table exists,
               descriptive fallbacks otherwise)
            -> action mask: bindings whose exact key already ERRORED in this episode, or
               already SUCCEEDED (redundant), are skipped
            -> the first binding that executes with a value is used; a subject-level
               "no value" is treated like an unavailable table and the next binding is
               tried within the SAME step, so the policy never sees an avoidable error
            -> if nothing valid remains, the raw action is masked and the observation
               says so (this still counts as an unproductive turn, exactly as before)

Infrastructure only: no gold, no sufficiency label, no requirement set is consulted.
The router never chooses a DIFFERENT concept than the one requested; the only cross-
side move is: a duplicate request for one side of a bilateral structure is routed to the
other, not-yet-acquired side of the same structure.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from v2.data.grounding import CONCEPTS
from v2.episode.env import DEFAULT_MAX_TURNS, MAX_CONSECUTIVE_UNPRODUCTIVE, Episode
from v2.episode.parser import FINAL, TOOL_CALL, ParseError, parse
from v2.episode.state import Turn
from v2.tools.executor import call_key, execute
from v2.tools.registry import available_tools, cohort_choices

_KEY2C: dict = {}
for _c, (_keys, _v) in CONCEPTS.items():
    for _k in _keys:
        _KEY2C.setdefault(_k, set()).add(_c)


@dataclass
class Request:
    keys: list                      # measurement keys the request is about
    evidence_type: str
    tool: str
    args: dict


def _lateral(key: str):
    p = key.split("_")
    if len(p) >= 3 and p[0] in ("left", "right") and p[-1] in ("volume", "thickness"):
        return p[0], "_".join(p[1:-1]), p[-1]
    return None, None, None


_ALIAS = [(re.compile(r"^(left|right)_(?:Ventricle|Ventricles|Ventricular|LateralVentricle|Lat_Ventricle)_volume$", re.I), r"\1_LatVentricle_volume"),
          (re.compile(r"^(left|right)_(hippocampus|caudate|thalamus|putamen|pallidum|amygdala|accumbens)_volume$"), None)]


def normalize_key(key: str) -> str:
    for pat, rep in _ALIAS:
        m = pat.match(key or "")
        if m:
            if rep is None:
                return f"{m.group(1)}_{m.group(2).capitalize()}_volume"
            return pat.sub(rep, key)
    return key


def semantic_request(tool: str, args: dict) -> Request:
    a = dict(args or {})
    if tool == "normative_zscore" and a.get("measurement"):
        a["measurement"] = normalize_key(str(a["measurement"]))
    if tool == "normalized_volume" and a.get("measure"):
        a["measure"] = normalize_key(str(a["measure"]))
    if tool == "normative_zscore":
        return Request([str(a.get("measurement"))], "normative_preferred", tool, a)
    if tool == "subcortical_volume":
        return Request([f"{a.get('hemisphere')}_{a.get('structure')}_volume"], "descriptive", tool, a)
    if tool == "cortical_thickness":
        return Request([f"{a.get('hemisphere')}_{a.get('region')}_thickness"], "descriptive", tool, a)
    if tool == "cortical_volume":
        return Request([f"{a.get('hemisphere')}_{a.get('region')}_cortical_volume"], "descriptive", tool, a)
    if tool == "laterality":
        s = a.get("structure")
        return Request([f"left_{s}_volume", f"right_{s}_volume"], "comparison", tool, a)
    if tool == "normalized_volume":
        return Request([str(a.get("measure"))], "descriptive", tool, a)
    if tool == "global_measure":
        return Request([str(a.get("measure"))], "descriptive", tool, a)
    return Request([], "passthrough", tool, a)


def bindings_norm(item) -> set:
    return set(cohort_choices(item).get("normative_zscore", {}).get("measurement", []))


def bindings(item, req: Request) -> list[tuple[str, dict]]:
    """ordered valid bindings for the request in THIS cohort (raw request first)"""
    ch = cohort_choices(item); live = set(available_tools(item))
    norm = set(ch.get("normative_zscore", {}).get("measurement", []))
    subc = set(ch.get("subcortical_volume", {}).get("structure", []))
    lat = set(ch.get("laterality", {}).get("structure", []))
    glob = set(ch.get("global_measure", {}).get("measure", []))
    nvm = set(ch.get("normalized_volume", {}).get("measure", []))
    cth = set(ch.get("cortical_thickness", {}).get("region", []))
    out = []

    def add(tool, args):
        if tool in live and (tool, args) not in out:
            out.append((tool, args))

    if req.evidence_type == "passthrough":
        return [(req.tool, req.args)]
    if req.evidence_type == "comparison":
        s = req.args.get("structure")
        if s in lat:
            add("laterality", {"structure": s})
        for side in ("left", "right"):
            if s in subc:
                add("subcortical_volume", {"structure": s, "hemisphere": side})
        return out
    key = req.keys[0]
    side, st, kind = _lateral(key)
    desc = []
    if kind == "volume" and st in subc:
        desc.append(("subcortical_volume", {"structure": st, "hemisphere": side}))
    if kind == "thickness" and st in cth:
        desc.append(("cortical_thickness", {"region": st, "hemisphere": side}))
    if key in glob:
        desc.append(("global_measure", {"measure": key}))
    if key in nvm and "intracranial_volume" in glob and key != "intracranial_volume":
        desc.append(("normalized_volume", {"measure": key, "denominator": "intracranial_volume"}))
    if req.evidence_type == "normative_preferred":
        if key in norm:
            add("normative_zscore", {"measurement": key})
        for t, ar in desc:
            add(t, ar)
    else:
        add(req.tool, req.args)                   # the raw descriptive request first
        for t, ar in desc:
            add(t, ar)
        if key in norm:
            add("normative_zscore", {"measurement": key})
    return out


class RoutedEpisode(Episode):
    """Episode whose TOOL_CALL turns pass through the semantic router / action mask."""

    def __init__(self, item, max_turns: int = DEFAULT_MAX_TURNS):
        super().__init__(item, max_turns)
        self._errored: set = set()
        self._norm_keys: set = set()      # keys acquired through normative_zscore
        self._desc_keys: set = set()      # keys acquired descriptively
        self.routing_events: list = []

    def step(self, raw_output: str) -> Turn:
        parsed = parse(raw_output)
        if isinstance(parsed, ParseError) or parsed.kind == FINAL:
            return super().step(raw_output)
        raw_key = call_key(parsed.tool, parsed.args)
        req = semantic_request(parsed.tool, parsed.args or {})
        cands = bindings(self.item, req)
        known = self._norm_keys | self._desc_keys
        is_dup = raw_key in self._seen or (bool(req.keys) and all(k in known for k in req.keys)
                                           and not (req.evidence_type == "normative_preferred" and req.keys[0] not in self._norm_keys and req.keys[0] in bindings_norm(self.item)))
        if is_dup and req.evidence_type in ("normative_preferred", "descriptive") and req.keys:
            side, st, kind = _lateral(req.keys[0])
            if side:
                other = f"{'right' if side == 'left' else 'left'}_{st}_{kind}"
                alt = semantic_request(parsed.tool, {**(parsed.args or {}), **({"measurement": other} if parsed.tool == "normative_zscore" else {"hemisphere": 'right' if side == 'left' else 'left'})})
                cands = bindings(self.item, alt)
            else:
                cands = []
        event = {"turn": len(self.state.turns) + 1, "raw": raw_key, "bound": None, "reason": None, "tried": []}
        chosen = None; result = None
        for tool, args in cands:
            k = call_key(tool, args)
            keys = semantic_request(tool, args).keys
            if k in self._errored:
                event["tried"].append((k, "masked:errored-before")); continue
            if k in self._seen:
                event["tried"].append((k, "masked:already-acquired")); continue
            if keys and all(x in self._norm_keys for x in keys):
                event["tried"].append((k, "masked:already-normative")); continue
            if tool != "normative_zscore" and keys and all(x in self._desc_keys | self._norm_keys for x in keys):
                event["tried"].append((k, "masked:already-measured")); continue
            res = execute(self.item, tool, args)
            if res.ok:
                chosen, result = (tool, args), res
                (self._norm_keys if tool == "normative_zscore" else self._desc_keys).update(keys)
                break
            self._errored.add(k); event["tried"].append((k, "error:" + str(res.error)[:60]))
        idx = len(self.state.turns) + 1
        if chosen is None:
            event["reason"] = "masked:no-valid-binding" if cands else "masked:unknown-request"
            self.routing_events.append(event)
            already = [t[0] for t in event["tried"] if t[1].startswith("masked:already")]
            failed = [t[0] for t in event["tried"] if not t[1].startswith("masked:already")]
            if already:
                msg = ("this evidence is already in the evidence list above (" + ", ".join(already) +
                       "); no further form of it is available for this cohort/subject")
            elif failed:
                msg = "no valid way to obtain this evidence for this cohort/subject (unavailable: " + ", ".join(failed) + ")"
            else:
                msg = "this tool/argument does not exist for this cohort"
            turn = Turn(index=idx, raw_output=raw_output, thought=parsed.thought, kind=TOOL_CALL,
                        tool=parsed.tool, args=parsed.args, call=raw_key,
                        observation={"error": msg}, outcome="error")
            self._unproductive += 1
        else:
            tool, args = chosen; k = call_key(tool, args)
            event["bound"] = k
            event["reason"] = "as-requested" if k == raw_key else ("rerouted-duplicate" if is_dup else "fallback")
            self.routing_events.append(event)
            turn = Turn(index=idx, raw_output=raw_output, thought=parsed.thought, kind=TOOL_CALL,
                        tool=tool, args=args, call=k, observation=result.observation(), outcome="ok")
            self._seen.add(k); self._unproductive = 0
        self.state.turns.append(turn)
        if not self.state.done:
            if len(self.state.turns) >= self.max_turns:
                self.state.done = True; self.state.stop_reason = "turn_cap"
            elif self._unproductive >= MAX_CONSECUTIVE_UNPRODUCTIVE:
                self.state.done = True; self.state.stop_reason = "unproductive"
        return turn

    def reset(self) -> None:
        super().reset(); self._errored = set(); self._norm_keys = set(); self._desc_keys = set(); self.routing_events = []


def _split_key(raw_key: str):
    """'tool(a='x',b='y')' -> (tool, {a: x, b: y}); tolerant of the canonical repr form"""
    import ast
    tool, _, rest = raw_key.partition("(")
    args = {}
    for part in rest.rstrip(")").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                args[k.strip()] = ast.literal_eval(v.strip())
            except Exception:
                args[k.strip()] = v.strip().strip("'\"")
    return tool, args


def routing_summary(events: list) -> dict:
    prevented = sum(1 for e in events if e["reason"] != "as-requested")
    replaced = sum(1 for e in events if e["reason"] in ("fallback", "rerouted-duplicate"))
    masked = sum(1 for e in events if str(e["reason"]).startswith("masked"))
    return {"routing_events": len(events), "prevented": prevented, "replaced": replaced, "masked_unresolved": masked,
            "fallbacks": sum(1 for e in events if e["reason"] == "fallback"),
            "rerouted_duplicates": sum(1 for e in events if e["reason"] == "rerouted-duplicate")}
