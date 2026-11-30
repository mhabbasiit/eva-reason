#!/usr/bin/env python
"""The v2 interaction contract."""
from __future__ import annotations

import json
import re

_STATED_AGE = re.compile(
    r"\(subject age:\s*(\d{1,3})\)|(?<![\d-])(\d{1,2})-year-old\b", re.I)


def stated_age_in_question(question: str) -> int | None:
    """The age the question text asserts, if any."""
    m = _STATED_AGE.search(question or "")
    if not m:
        return None
    return int(m.group(1) or m.group(2))

AGE_CAVEAT = (
    "  note: the age written into the question text is this cohort's RELEASED value, "
    "which is rounded.\n"
    "        the age given above is the subject's exact age and is the more precise of "
    "the two.")

SYSTEM = """You are an expert neuroimaging analyst answering one question about one subject's brain MRI.

You work step by step. On each turn you either call ONE tool to acquire evidence, or give your final answer.

Respond with a single valid JSON object and nothing else.

To acquire evidence:
  {"thought": "<why this evidence, in scientific terms>", "action": "TOOL_CALL", "tool": "<tool name>", "args": {<arguments>}}

To answer:
  {"thought": "<how the evidence you gathered supports this conclusion>", "action": "FINAL", "answer": "<your answer>"}

Guidance:
- Acquire the evidence you actually need to answer THIS question, and stop when you have it.
- A tool returns a measured quantity, never a judgement. Interpretation is yours.
- If a tool reports that something is unavailable, adapt rather than repeat the same call.
- Do not write any text outside the JSON object."""


def render_user(state: dict) -> str:
    """The model-facing turn text."""
    p = [f"Question: {state['question']}"]

    if state.get("answer_space"):
        p.append("Answer options:\n" + "\n".join(f"  - {o}" for o in state["answer_space"]))
    else:
        p.append("This is an open-ended question; answer in your own words.")

    ctx = [f"cohort: {state['cohort']}"]
    if state.get("disclosed_age"):
        ctx.append(f"age: {state['disclosed_age']}")
    block = "Subject context:\n" + "\n".join(f"  - {c}" for c in ctx)
    if state.get("age_caveat"):
        block += "\n" + state["age_caveat"]
    p.append(block)

    p.append("Available tools:\n" + json.dumps(state["tools"], indent=2))

    if state["history"]:
        lines = []
        for i, h in enumerate(state["history"], 1):
            lines.append(f"  {i}. {h['call']} -> {json.dumps(h['observation'])}")
        p.append("Evidence acquired so far:\n" + "\n".join(lines))
    else:
        p.append("Evidence acquired so far: none")

    p.append(f"Turns used: {state['turns_used']} of {state['max_turns']}")
    p.append("Call one tool, or give your final answer. Return the single JSON object now.")
    return "\n\n".join(p)
