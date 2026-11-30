#!/usr/bin/env python
"""The v2 item."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Iterator

from v2.util.provenance import sha256_obj

SCHEMA_VERSION = "eva-reason-v2-item-1"


@dataclass
class Item:
    item_id: str
    schema_version: str
    cohort: str
    subject_id: str
    subject_key: str
    h: str
    session: str | None
    resolved_session: str | None
    question: str
    question_type: str
    category: str
    gold_answer: str
    options: list[str] | None
    answer_space: list[str] | None
    benchmark_split: str
    measurements: dict[str, float | None]
    available_measurements: list[str]
    missing_measurements: list[str]
    measurement_coverage: float
    demographics: dict[str, object]
    images: dict[str, str | None]
    age_type: str
    age_years: float | None
    age_band: str | None
    age_source: str
    question_text_v2: str | None = None
    original_embedded_age: int | None = None
    corrected_exact_age: float | None = None

    def asked(self) -> str:
        """The question as EVA-Reason shows it."""
        return self.question_text_v2 or self.question

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def make_id(cohort: str, h: str, session: str | None, question: str, category: str,
                question_type: str, options: list[str] | None) -> str:
        """Stable across rebuilds."""
        return sha256_obj({"c": cohort, "h": h, "s": session, "q": question,
                           "cat": category, "qt": question_type,
                           "o": list(options) if options else None})[:20]

    @property
    def disclosed_age(self) -> str | None:
        """The age string the model may see -- exact or band, whichever is available."""
        if self.age_type == "exact" and self.age_years is not None:
            v = self.age_years
            return f"{v:.1f} years" if v % 1 else f"{int(v)} years"
        if self.age_type == "band" and self.age_band:
            return f"{self.age_band} years"
        return None

    def visible(self) -> dict:
        """Exactly what a prompt renderer is allowed to see."""
        return {"item_id": self.item_id, "cohort": self.cohort,
                "question": self.question, "question_type": self.question_type,
                "answer_space": self.answer_space,
                "age_type": self.age_type, "disclosed_age": self.disclosed_age,
                "available_measurements": list(self.available_measurements)}

    def leaks(self) -> list[str]:
        """Fields whose value appears verbatim in the question text."""
        found = []
        q = self.question.lower()
        if self.gold_answer and str(self.gold_answer).lower() in q:
            found.append("gold_answer_in_question")
        for k, v in self.measurements.items():
            if v is not None and str(int(v)) in q and abs(v) > 100:
                found.append(f"measurement_in_question:{k}")
        return found


def write_jsonl(items: list[Item], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for it in items:
            fh.write(json.dumps(it.to_dict(), default=str) + "\n")
    return path


def read_jsonl(path: str | Path) -> Iterator[Item]:
    with open(path) as fh:
        for line in fh:
            if line.strip():
                yield Item(**json.loads(line))
