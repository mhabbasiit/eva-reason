#!/usr/bin/env python
"""Episode state, split so that model-facing and privileged data cannot be confused."""
from __future__ import annotations

from dataclasses import dataclass, field

from v2.episode.protocol import AGE_CAVEAT, render_user, stated_age_in_question
from v2.tools.registry import schemas


@dataclass
class Turn:
    """One completed interaction step."""
    index: int
    raw_output: str
    thought: str
    kind: str                       # TOOL_CALL | FINAL | PARSE_ERROR
    tool: str | None = None
    args: dict | None = None
    call: str | None = None         # canonical "tool(arg=val)" form
    observation: dict | None = None
    outcome: str = ""
    answer: str | None = None

    def to_dict(self) -> dict:
        return {"index": self.index, "raw_output": self.raw_output,
                "thought": self.thought, "kind": self.kind, "tool": self.tool,
                "args": self.args, "call": self.call, "observation": self.observation,
                "outcome": self.outcome, "answer": self.answer}


@dataclass
class EpisodeState:
    item: object
    max_turns: int
    turns: list[Turn] = field(default_factory=list)
    done: bool = False
    final_answer: str | None = None
    stop_reason: str | None = None

    def model_facing(self) -> dict:
        """Everything the model may see, built from an allow-list."""
        it = self.item
        history = [{"call": t.call, "observation": t.observation}
                   for t in self.turns if t.kind == "TOOL_CALL" and t.observation is not None]
        return {
            "question": it.asked(),
            "question_type": it.question_type,
            "answer_space": list(it.answer_space) if it.answer_space else None,
            "cohort": it.cohort,
            "disclosed_age": it.disclosed_age,
            "age_type": it.age_type,
            "age_caveat": self._age_caveat(),
            "tools": schemas(it),
            "history": history,
            "turns_used": len(self.turns),
            "max_turns": self.max_turns,
        }

    def _age_caveat(self) -> str | None:
        """The rounded-age note, shown only when the two ages actually disagree."""
        it = self.item
        if it.age_type != "exact" or it.age_years is None:
            return None
        stated = stated_age_in_question(it.asked())
        if stated is None or abs(it.age_years - stated) < 0.05:
            return None
        return AGE_CAVEAT

    def privileged(self) -> dict:
        """The complement."""
        it = self.item
        return {
            "item_id": it.item_id,
            "gold_answer": it.gold_answer,
            "benchmark_split": it.benchmark_split,
            "subject_hash": it.h,
            "subject_id": it.subject_id,
            "measurements": dict(it.measurements),
            "images": dict(it.images),
            "age_years": it.age_years,
            "age_band": it.age_band,
            "age_source": it.age_source,
            "category": it.category,
        }

    def user_text(self) -> str:
        return render_user(self.model_facing())

    def calls_made(self) -> list[str]:
        return [t.call for t in self.turns if t.kind == "TOOL_CALL" and t.call]

    def n_tool_calls(self) -> int:
        return sum(1 for t in self.turns if t.kind == "TOOL_CALL")

    def counts(self) -> dict:
        c = {"ok": 0, "error": 0, "duplicate": 0, "parse_error": 0, "answer": 0}
        for t in self.turns:
            c[t.outcome] = c.get(t.outcome, 0) + 1
        return c
