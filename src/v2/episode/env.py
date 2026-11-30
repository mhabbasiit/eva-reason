#!/usr/bin/env python
"""The v2 episode."""
from __future__ import annotations

from v2.episode.parser import FINAL, TOOL_CALL, Action, ParseError, parse
from v2.episode.state import EpisodeState, Turn
from v2.tools.executor import call_key, execute
from v2.tools.registry import available_tools

DEFAULT_MAX_TURNS = 12

MAX_CONSECUTIVE_UNPRODUCTIVE = 4


class Episode:
    """One item, played interactively."""

    def __init__(self, item, max_turns: int = DEFAULT_MAX_TURNS):
        self.item = item
        self.max_turns = max_turns
        self.state = EpisodeState(item=item, max_turns=max_turns)
        self._seen: set[str] = set()
        self._unproductive = 0

    @property
    def done(self) -> bool:
        return self.state.done

    def user_text(self) -> str:
        return self.state.user_text()

    def available_tools(self) -> list[str]:
        return available_tools(self.item)

    def step(self, raw_output: str) -> Turn:
        """Advance by one model turn."""
        if self.state.done:
            raise RuntimeError("episode is already finished")

        idx = len(self.state.turns) + 1
        parsed = parse(raw_output)

        if isinstance(parsed, ParseError):
            turn = Turn(index=idx, raw_output=raw_output, thought="", kind="PARSE_ERROR",
                        observation={"error": parsed.reason,
                                     "expected": "a single JSON object with 'action' set "
                                                 "to 'TOOL_CALL' or 'FINAL'"},
                        outcome="parse_error")
            self._unproductive += 1

        elif parsed.kind == FINAL:
            turn = Turn(index=idx, raw_output=raw_output, thought=parsed.thought,
                        kind=FINAL, answer=parsed.answer, outcome="answer")
            self.state.final_answer = parsed.answer
            self.state.done = True
            self.state.stop_reason = "final_answer"
            self._unproductive = 0

        else:                                                       # TOOL_CALL
            key = call_key(parsed.tool, parsed.args)
            if key in self._seen:
                turn = Turn(index=idx, raw_output=raw_output, thought=parsed.thought,
                            kind=TOOL_CALL, tool=parsed.tool, args=parsed.args, call=key,
                            observation={"error": "you already made this exact call; its "
                                                  "result is in the evidence above"},
                            outcome="duplicate")
                self._unproductive += 1
            else:
                result = execute(self.item, parsed.tool, parsed.args)
                turn = Turn(index=idx, raw_output=raw_output, thought=parsed.thought,
                            kind=TOOL_CALL, tool=parsed.tool, args=parsed.args, call=key,
                            observation=result.observation(),
                            outcome="ok" if result.ok else "error")
                if result.ok:
                    self._seen.add(key)
                    self._unproductive = 0
                else:
                    self._unproductive += 1

        self.state.turns.append(turn)

        if not self.state.done:
            if len(self.state.turns) >= self.max_turns:
                self.state.done = True
                self.state.stop_reason = "turn_cap"
            elif self._unproductive >= MAX_CONSECUTIVE_UNPRODUCTIVE:
                self.state.done = True
                self.state.stop_reason = "unproductive"
        return turn

    def replay(self, outputs: list[str]) -> "Episode":
        """Rebuild this episode from stored model outputs."""
        self.reset()
        for o in outputs:
            if self.state.done:
                break
            self.step(o)
        return self

    def reset(self) -> None:
        self.state = EpisodeState(item=self.item, max_turns=self.max_turns)
        self._seen = set()
        self._unproductive = 0

    def correct(self) -> bool | None:
        """Exact-match correctness for closed answer spaces."""
        a = self.state.final_answer
        if a is None:
            return False
        if not self.item.answer_space:
            return None
        return a.strip().lower() == str(self.item.gold_answer).strip().lower()

    def summary(self) -> dict:
        s = self.state
        return {"item_id": self.item.item_id, "cohort": self.item.cohort,
                "category": self.item.category,
                "n_turns": len(s.turns), "n_tool_calls": s.n_tool_calls(),
                "distinct_calls": len(set(s.calls_made())),
                "outcomes": s.counts(), "stop_reason": s.stop_reason,
                "final_answer": s.final_answer, "correct": self.correct()}
