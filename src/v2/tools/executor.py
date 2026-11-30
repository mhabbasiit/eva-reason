#!/usr/bin/env python
"""Tool dispatch."""
from __future__ import annotations

from v2.tools.base import ToolResult, err
from v2.tools.registry import SPECS, available_tools, cohort_choices


def execute(item, tool: str, args: dict | None) -> ToolResult:
    """Run one tool call against one item."""
    args = args or {}
    if tool not in SPECS:
        return err(f"unknown tool '{tool}'; available tools are {available_tools(item)}")
    live = available_tools(item)
    if tool not in live:
        return err(f"tool '{tool}' is not available for cohort {item.cohort}; "
                   f"available tools are {live}")
    spec = SPECS[tool]
    problem = spec.validate(args, cohort_choices(item).get(tool, {}))
    if problem:
        return err(problem)
    try:
        return spec.handler(item, **args)
    except Exception as e:                                   # never kill an episode
        return err(f"tool '{tool}' failed: {type(e).__name__}: {e}")


def call_key(tool: str, args: dict | None) -> str:
    """Canonical identity of a call, for duplicate detection."""
    a = args or {}
    return tool + "(" + ",".join(f"{k}={a[k]!r}" for k in sorted(a)) + ")"
