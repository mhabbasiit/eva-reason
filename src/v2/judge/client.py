#!/usr/bin/env python
"""Build the judge prompt and run one judgement."""
from __future__ import annotations

import time

import json

from v2.judge.persona import PERSONA, STANDING_INSTRUCTIONS
from v2.judge.rubric import parse, rubric_hash, rubric_text
from v2.util.llm import Backend, Response

JUDGE_VISIBLE_PRIVILEGED = ("gold_answer", "category")


def system_prompt() -> str:
    return f"{PERSONA}\n\n{STANDING_INSTRUCTIONS}\n\n{rubric_text()}"


def build_user_prompt(trajectory, item, include_gold: bool = True) -> str:
    """Render one pathway for judging."""
    p = [f"QUESTION\n{item.question}"]
    if item.answer_space:
        p.append("ANSWER OPTIONS\n" + "\n".join(f"  - {o}" for o in item.answer_space))
    else:
        p.append("ANSWER OPTIONS\n  (open-ended; there is no fixed option list)")

    ctx = [f"cohort: {item.cohort}", f"question category: {item.category}"]
    if item.disclosed_age:
        ctx.append(f"age shown to the analyst: {item.disclosed_age} "
                   f"(age_type = {item.age_type})")
    p.append("SUBJECT CONTEXT AVAILABLE TO THE ANALYST\n"
             + "\n".join(f"  - {c}" for c in ctx))

    tools = trajectory.get("tools_offered") if isinstance(trajectory, dict) else None
    if tools:
        p.append("TOOLS THE ANALYST COULD CALL\n" + "\n".join(f"  - {t}" for t in tools))

    turns = trajectory["turns"] if isinstance(trajectory, dict) else trajectory.turns
    lines = []
    for t in turns:
        n = t["index"]
        th = (t.get("thought") or "").strip()
        if t["kind"] == "TOOL_CALL":
            lines.append(f"  step {n}. reasoning: {th}\n"
                         f"          called: {t.get('call')}\n"
                         f"          observed: {json.dumps(t.get('observation'))}")
        elif t["kind"] == "FINAL":
            lines.append(f"  step {n}. reasoning: {th}\n"
                         f"          FINAL ANSWER: {t.get('answer')}")
        else:
            lines.append(f"  step {n}. malformed output "
                         f"({json.dumps(t.get('observation'))})")
    p.append("THE PATHWAY\n" + ("\n".join(lines) if lines else "  (no steps)"))

    fa = trajectory["final_answer"] if isinstance(trajectory, dict) else \
        trajectory.final_answer
    p.append(f"FINAL ANSWER GIVEN\n  {fa if fa is not None else '(none -- the analyst never answered)'}")

    if include_gold:
        p.append(f"GOLD ANSWER (for your assessment only)\n  {item.gold_answer}")

    p.append("Return the single JSON object now.")
    return "\n\n".join(p)


MAX_BACKEND_RETRIES = 3
RETRY_BACKOFF_S = (2, 8, 20)


def judge_one(backend: Backend, trajectory, item, include_gold: bool = True,
              sleep=time.sleep):
    """-> (Judgement | JudgeParseError, Response, prompts)."""
    sys_p = system_prompt()
    usr_p = build_user_prompt(trajectory, item, include_gold)
    resp = None
    for attempt in range(MAX_BACKEND_RETRIES):
        resp: Response = backend.complete(sys_p, usr_p)
        if resp.ok:
            break
        if attempt < MAX_BACKEND_RETRIES - 1:
            sleep(RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)])
    if resp is None or not resp.ok:
        from v2.judge.rubric import JudgeParseError
        return (JudgeParseError(f"backend error: {resp.error if resp else 'no response'}",
                                ""), resp, (sys_p, usr_p))
    return parse(resp.text), resp, (sys_p, usr_p)


def prompt_fingerprint() -> dict:
    return {"rubric_hash": rubric_hash(),
            "judge_visible_privileged": list(JUDGE_VISIBLE_PRIVILEGED)}
