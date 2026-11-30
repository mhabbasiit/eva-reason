#!/usr/bin/env python
"""The judge rubric, its output schema, and validation."""
from __future__ import annotations

import json
from dataclasses import dataclass

from v2.util.provenance import sha256_obj

SCALE_MIN, SCALE_MAX = 1, 5

AXES: tuple[str, ...] = (
    "relevance",
    "evidence_coverage",
    "sufficiency",
    "efficiency",
    "answer_consistency",
    "premature_stopping",
    "tool_economy",
)

AXIS_DEFINITIONS = {
    "relevance": "Were the tools chosen the ones a neuroimaging expert would consider "
                 "informative for THIS question? 5 = every acquisition was on point. "
                 "1 = the evidence gathered has little bearing on the question.",
    "evidence_coverage": "Did the pathway acquire the evidence the question actually "
                         "requires? 5 = nothing an expert would consider necessary is "
                         "missing. 1 = a central piece of evidence was never acquired.",
    "sufficiency": "Does the evidence actually acquired support the conclusion drawn? "
                   "5 = the conclusion follows from what was gathered. 1 = the conclusion "
                   "is not supported by the evidence in the trajectory.",
    "efficiency": "Was the evidence acquired directly, without wandering? 5 = a clean "
                  "path. 1 = many steps that contributed nothing.",
    "answer_consistency": "Does the stated reasoning entail the final answer given, and "
                          "is that answer correct? 5 = the reasoning leads to the answer "
                          "and the answer is right. 1 = the answer contradicts the "
                          "reasoning, or is wrong.",
    "premature_stopping": "Did the pathway keep acquiring until it could answer? "
                          "5 = it stopped only once the evidence supported a conclusion. "
                          "1 = it answered with clearly insufficient evidence.",
    "tool_economy": "Were the calls informative? 5 = no redundant, repeated or "
                    "uninformative call. 1 = substantial wasted acquisition.",
}

WEIGHTS = {
    "relevance": 0.15,
    "evidence_coverage": 0.20,
    "sufficiency": 0.25,
    "efficiency": 0.05,
    "answer_consistency": 0.20,
    "premature_stopping": 0.10,
    "tool_economy": 0.05,
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9

OUTPUT_SCHEMA = {
    "scores": {a: f"integer {SCALE_MIN}-{SCALE_MAX}" for a in AXES},
    "rationales": {a: "one sentence naming the specific evidence for this score"
                   for a in AXES},
    "answer_correct": "true | false | null (null when the question is open-ended and "
                      "correctness is a matter of degree)",
    "sft_eligible": "true | false -- would you keep this pathway as a worked example of "
                    "sound reasoning for training?",
    "summary": "one or two sentences on the pathway as a whole",
}


def rubric_text() -> str:
    lines = ["Score the pathway on each of these seven axes, from 1 to 5.",
             "On every axis, 5 is good and 1 is poor.", ""]
    for a in AXES:
        lines.append(f"- {a}: {AXIS_DEFINITIONS[a]}")
    lines += ["",
              "Then decide:",
              "- answer_correct: is the final answer right? Use null for an open-ended "
              "question where correctness is not binary.",
              "- sft_eligible: would you keep this pathway as a worked example of sound "
              "scientific reasoning to train a model on? Be strict; most pathways should "
              "not qualify.",
              "",
              "Return a single JSON object and nothing else:",
              json.dumps(OUTPUT_SCHEMA, indent=2)]
    return "\n".join(lines)


RUBRIC_VERSION = "eva-reason-v2-rubric-1"


def rubric_hash() -> str:
    return sha256_obj({"version": RUBRIC_VERSION, "axes": list(AXES),
                       "definitions": AXIS_DEFINITIONS, "weights": WEIGHTS,
                       "schema": OUTPUT_SCHEMA, "text": rubric_text()})[:20]


@dataclass(frozen=True)
class Judgement:
    scores: dict
    rationales: dict
    answer_correct: bool | None
    sft_eligible: bool
    summary: str
    weighted: float
    rubric_version: str = RUBRIC_VERSION
    rubric_hash: str = ""

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        return d


@dataclass(frozen=True)
class JudgeParseError:
    reason: str
    raw: str


def weighted_score(scores: dict) -> float:
    """Weighted mean, rescaled to 0-1 so it can be used directly as a reward."""
    s = sum(WEIGHTS[a] * float(scores[a]) for a in AXES)
    return round((s - SCALE_MIN) / (SCALE_MAX - SCALE_MIN), 4)


def parse(text: str):
    """Strict parse."""
    if not isinstance(text, str) or not text.strip():
        return JudgeParseError("empty judge output", text or "")
    obj, blob = None, text.strip()
    if "```" in blob:
        parts = blob.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            try:
                o = json.loads(p)
                if isinstance(o, dict):
                    obj = o
                    break
            except Exception:
                continue
    if obj is None:
        start = blob.find("{")
        if start != -1:
            depth = 0
            for i in range(start, len(blob)):
                if blob[i] == "{":
                    depth += 1
                elif blob[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(blob[start:i + 1])
                        except Exception:
                            obj = None
                        break
    if not isinstance(obj, dict):
        return JudgeParseError("no JSON object found", text)

    scores = obj.get("scores")
    if not isinstance(scores, dict):
        return JudgeParseError("'scores' missing or not an object", text)
    missing = [a for a in AXES if a not in scores]
    if missing:
        return JudgeParseError(f"missing axes: {missing}", text)
    clean = {}
    for a in AXES:
        v = scores[a]
        try:
            iv = int(round(float(v)))
        except (TypeError, ValueError):
            return JudgeParseError(f"axis {a} is not numeric: {v!r}", text)
        if not SCALE_MIN <= iv <= SCALE_MAX:
            return JudgeParseError(f"axis {a} out of range {SCALE_MIN}-{SCALE_MAX}: {iv}",
                                   text)
        clean[a] = iv

    ac = obj.get("answer_correct", None)
    if ac is not None and not isinstance(ac, bool):
        ac = str(ac).strip().lower() in ("true", "yes", "1")
    el = obj.get("sft_eligible")
    if not isinstance(el, bool):
        el = str(el).strip().lower() in ("true", "yes", "1")

    rats = obj.get("rationales") or {}
    if not isinstance(rats, dict):
        rats = {}
    return Judgement(scores=clean, rationales={a: str(rats.get(a, "")) for a in AXES},
                     answer_correct=ac, sft_eligible=el,
                     summary=str(obj.get("summary", "")),
                     weighted=weighted_score(clean), rubric_hash=rubric_hash())
