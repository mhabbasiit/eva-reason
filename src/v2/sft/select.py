#!/usr/bin/env python
"""Turn K judged candidates per item into an SFT set."""
from __future__ import annotations

from dataclasses import dataclass

from v2.judge.rubric import AXES, Judgement

MIN_WEIGHTED = 0.70          # of 1.0
MIN_AXIS = 2                 # every axis must be strictly above this
KEEP_PER_ITEM = 1

HARD_GATES = ("no_final_answer", "backend_failed", "wrong_answer_closed_space",
              "unparsed_judgement")


@dataclass
class Candidate:
    trajectory: dict
    judgement: Judgement | None
    parse_error: str | None = None

    @property
    def weighted(self) -> float:
        return self.judgement.weighted if self.judgement else -1.0


def hard_gate_failures(c: Candidate, item) -> list[str]:
    t = c.trajectory
    out = []
    if t.get("backend_failed"):
        out.append("backend_failed")
    if t.get("final_answer") in (None, ""):
        out.append("no_final_answer")
    if item.answer_space and t.get("correct") is False:
        out.append("wrong_answer_closed_space")
    if c.judgement is None:
        out.append("unparsed_judgement")
    return out


def judge_gate_failures(c: Candidate) -> list[str]:
    j = c.judgement
    if j is None:
        return ["unparsed_judgement"]
    out = []
    if not j.sft_eligible:
        out.append("judge_not_eligible")
    if j.weighted < MIN_WEIGHTED:
        out.append(f"weighted_below_{MIN_WEIGHTED}")
    low = [a for a in AXES if j.scores[a] <= MIN_AXIS]
    if low:
        out.append("axis_at_or_below_floor:" + ",".join(sorted(low)))
    return out


def select_for_item(candidates: list[Candidate], item) -> dict:
    """-> {'accepted'."""
    accepted, rejected = [], []
    for c in candidates:
        reasons = hard_gate_failures(c, item)
        if not reasons:
            reasons = judge_gate_failures(c)
        if reasons:
            rejected.append({"candidate_index": c.trajectory.get("candidate_index"),
                             "weighted": c.weighted, "reasons": reasons})
        else:
            accepted.append(c)
    accepted.sort(key=lambda c: (-c.weighted,
                                 c.trajectory.get("candidate_index", 0)))
    kept = accepted[:KEEP_PER_ITEM]
    return {"accepted": kept,
            "runner_up": accepted[KEEP_PER_ITEM:],
            "rejected": rejected,
            "stats": {"n_candidates": len(candidates), "n_passing": len(accepted),
                      "n_kept": len(kept),
                      "best_weighted": kept[0].weighted if kept else None}}
