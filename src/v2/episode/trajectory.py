#!/usr/bin/env python
"""Trajectory records."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

from v2.util.provenance import sha256_obj

SCHEMA_VERSION = "eva-reason-v2-trajectory-1"


@dataclass
class Trajectory:
    schema_version: str
    trajectory_id: str
    item_id: str
    cohort: str
    category: str
    generator: str                  # which agent produced it
    system_prompt: str
    turns: list[dict]
    model_outputs: list[str]
    prompts: list[str]              # the exact user text shown at each turn
    final_answer: str | None
    gold_answer: str
    correct: bool | None
    stop_reason: str | None
    summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def from_episode(ep, generator: str, prompts: list[str], system_prompt: str) -> Trajectory:
    s = ep.state
    outputs = [t.raw_output for t in s.turns]
    tid = sha256_obj({"item": ep.item.item_id, "gen": generator, "out": outputs})[:20]
    return Trajectory(
        schema_version=SCHEMA_VERSION, trajectory_id=tid, item_id=ep.item.item_id,
        cohort=ep.item.cohort, category=ep.item.category, generator=generator,
        system_prompt=system_prompt,
        turns=[t.to_dict() for t in s.turns], model_outputs=outputs, prompts=prompts,
        final_answer=s.final_answer, gold_answer=ep.item.gold_answer,
        correct=ep.correct(), stop_reason=s.stop_reason, summary=ep.summary())


def write_jsonl(trajs: list[Trajectory], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for t in trajs:
            fh.write(json.dumps(t.to_dict(), default=str) + "\n")
    return path


def read_jsonl(path: str | Path) -> Iterator[Trajectory]:
    with open(path) as fh:
        for line in fh:
            if line.strip():
                yield Trajectory(**json.loads(line))
