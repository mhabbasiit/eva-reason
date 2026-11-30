#!/usr/bin/env python
"""Parse one model turn into an action."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

TOOL_CALL = "TOOL_CALL"
FINAL = "FINAL"

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


@dataclass(frozen=True)
class Action:
    kind: str                      # TOOL_CALL | FINAL
    thought: str = ""
    tool: str | None = None
    args: dict | None = None
    answer: str | None = None


@dataclass(frozen=True)
class ParseError:
    reason: str
    raw: str


def _candidates(text: str):
    for m in _FENCE.finditer(text):
        yield m.group(1).strip()
    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    yield text[start:i + 1]
                    break
    yield text.strip()


def parse(text: str) -> Action | ParseError:
    if not isinstance(text, str) or not text.strip():
        return ParseError("empty model output", text or "")
    obj = None
    for c in _candidates(text):
        try:
            o = json.loads(c)
        except Exception:
            continue
        if isinstance(o, dict):
            obj = o
            break
    if obj is None:
        return ParseError("no JSON object found in the output", text)

    action = obj.get("action")
    thought = obj.get("thought") or ""
    if not isinstance(thought, str):
        thought = str(thought)

    if action == FINAL:
        ans = obj.get("answer")
        if ans is None or (isinstance(ans, str) and not ans.strip()):
            return ParseError("FINAL requires a non-empty 'answer'", text)
        return Action(FINAL, thought, answer=str(ans).strip())

    if action == TOOL_CALL:
        tool = obj.get("tool")
        if not isinstance(tool, str) or not tool.strip():
            return ParseError("TOOL_CALL requires a 'tool' name", text)
        args = obj.get("args", {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return ParseError("'args' must be a JSON object", text)
        return Action(TOOL_CALL, thought, tool=tool.strip(), args=args)

    return ParseError(
        f"'action' must be {TOOL_CALL!r} or {FINAL!r}, got {action!r}", text)
