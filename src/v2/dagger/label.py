#!/usr/bin/env python
"""ENTRY POINT -- stage 3.

    PYTHONPATH=src python -m v2.dagger.label --live --yes --workers 20
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from v2.data.items import read_jsonl
from v2.paths import ITEMS, RESULTS, rel
from v2.util.cache import ResponseCache
from v2.util.llm import make_backend
from v2.util.logging import RunLogger
from v2.util.provenance import sha256_obj

TEACHER = "claude-sonnet-4-6"          # primary corrective teacher; unchanged
STATES = RESULTS / "dagger_states.json"
ROLLOUTS = "results/v2/dagger_rollouts.shard*.jsonl"
OUT = RESULTS / "dagger_labels.jsonl"

SYSTEM = """You are an expert neuroimaging analyst supervising a junior analyst working \
through a structural-MRI question with a fixed tool interface.

You are shown the analyst's CURRENT STATE: the question, the tools available, and every \
tool call already made with its result. You are also shown the verified correct answer, \
FOR YOUR REFERENCE ONLY, so that you can choose a supervision target that actually leads \
somewhere true.

Answer ONE question: what is the single best NEXT ACTION from this exact state?

  - TOOL_CALL  - acquire evidence that is still genuinely needed
  - FINAL      - the evidence already gathered supports an answer; give it
  - STOP       - no further acquisition is worthwhile and no answer is warranted
                 (use this only when FINAL genuinely is not available)

Judgement rules:
- If the evidence in hand already supports the correct answer, the best action is FINAL.
  Acquiring more evidence that cannot change the conclusion is a mistake.
- Do not request something already returned. A repeated call wastes a turn.
- Never invent a fault. If the analyst's position is sound and the next obvious step is
  simply the right one, name that step. You are labelling the best action, not hunting
  for an error.
- "No abnormality" is a legitimate conclusion like any other. If the evidence shows every
  candidate within its expected range, FINAL with the no-abnormality option is correct.
- Choose exactly ONE best action. If other actions are equally good, list them under
  `alternatives`; do not emit contradictory targets.

Reply with JSON only:
{"action": {"thought": "<one sentence, grounded in the evidence shown>",
            "action": "TOOL_CALL"|"FINAL"|"STOP",
            "tool": "<name or null>", "args": {...}, "answer": "<answer or null>"},
 "alternatives": [ <zero or more actions in the same shape, equally acceptable> ],
 "why": "<= 30 words"}"""

_JSON = re.compile(r"\{.*\}", re.S)
_lock = threading.Lock()


def teacher_prompt(student_input: str, gold: str, answer_space) -> str:
    opts = ("\nPermitted answers: " + " | ".join(str(o) for o in answer_space)
            if answer_space else "")
    return (f"{student_input}\n\n"
            f"=== REFERENCE (supervisor only; the analyst cannot see this) ===\n"
            f"Verified correct answer: {gold}{opts}\n"
            f"=== END REFERENCE ===\n\n"
            f"What is the single best NEXT ACTION from this exact state? "
            f"Reply with the JSON object only.")


def parse(text: str):
    m = _JSON.search(text or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    a = d.get("action")
    if not isinstance(a, dict) or a.get("action") not in ("TOOL_CALL", "FINAL", "STOP"):
        return None
    alts = [x for x in (d.get("alternatives") or [])
            if isinstance(x, dict) and x.get("action") in ("TOOL_CALL", "FINAL", "STOP")]
    return {"action": a, "alternatives": alts, "why": str(d.get("why", ""))[:200]}


def _canon(x) -> str:
    return " ".join(re.sub(r"[\s.,;:!?'\"()\[\]]+", " ", str(x or "").strip().lower()).split())


def transition(student_raw: str | None, target: dict) -> str:
    """student action -> teacher action, with EXACT comparison of the answer or of the tool + arguments (the derivation the Stage-3 audit recomputed after the first version compared action kinds only)"""
    m = _JSON.search(student_raw or "")
    try:
        s = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        s = None
    if s is None:
        return "student_unparsed"
    sa, ta = s.get("action"), target["action"]
    if sa == "FINAL" and ta == "FINAL":
        return "KEEP" if _canon(s.get("answer")) == _canon(target.get("answer")) else "FINAL->FINAL(diff answer)"
    if sa == "TOOL_CALL" and ta == "TOOL_CALL":
        same = (str(s.get("tool")) == str(target.get("tool")) and
                _canon(json.dumps(s.get("args") or {}, sort_keys=True)) ==
                _canon(json.dumps(target.get("args") or {}, sort_keys=True)))
        return "KEEP" if same else "TOOL_CALL->different TOOL_CALL"
    return f"{sa}->{ta}"


def student_action_kind(raw: str | None) -> str | None:
    if not raw:
        return None
    m = _JSON.search(raw)
    if not m:
        return None
    try:
        return json.loads(m.group(0)).get("action")
    except json.JSONDecodeError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--states", default=str(STATES))
    ap.add_argument("--rollouts", default=ROLLOUTS)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cache", default="dagger-nextaction-2")
    a = ap.parse_args()
    from pathlib import Path
    STATES_P, OUT_P = Path(a.states), Path(a.out)

    with RunLogger("dagger_label") as log:
        import glob
        frozen_states = json.loads(STATES_P.read_text())["states"]
        epi = {}
        for f in sorted(glob.glob(a.rollouts)):
            for l in open(f):
                r = json.loads(l)
                epi[r["item_id"]] = r
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        log.info(f"frozen states {len(frozen_states)} | episodes {len(epi)} | "
                 f"teacher {TEACHER}")

        jobs = []
        for st in frozen_states:
            r = epi.get(st["item_id"])
            ti = st["turn_index"]
            if r is None or ti >= len(r["prompts"]):
                continue
            jobs.append((st, r, ti))
        log.info(f"labelable states {len(jobs)}")
        if not (a.live and a.yes):
            log.info("dry run; pass --live --yes")
            return

        backend = make_backend("vertex", TEACHER, role="teacher")
        cache = ResponseCache(a.cache)
        done = set()
        if OUT_P.exists():
            for l in OUT_P.open():
                d = json.loads(l)
                done.add((d["item_id"], d["turn_index"]))
        jobs = [j for j in jobs if (j[0]["item_id"], j[2]) not in done]
        log.info(f"to label {len(jobs)} ({len(done)} already cached on disk)")
        fh = OUT_P.open("a")
        stats = Counter()

        def one(job):
            st, r, ti = job
            it = items[st["item_id"]]
            student_input = r["prompts"][ti]
            gold = str(it.gold_answer)
            if "REFERENCE (supervisor only" in student_input:
                stats["reference_block_in_student_input_SKIPPED"] += 1
                return None
            if student_input != r["prompts"][ti]:
                stats["student_input_tampered_SKIPPED"] += 1
                return None
            user = teacher_prompt(student_input, gold, it.answer_space)
            req = {"m": TEACHER, "s": sha256_obj(SYSTEM), "u": user}
            hit = cache.get(req)
            if hit is not None:
                text = hit["text"]; stats["cache_hit"] += 1
            else:
                resp = None
                for _ in range(3):
                    resp = backend.complete(SYSTEM, user)
                    if resp.ok:
                        break
                    stats["retry"] += 1
                if resp is None or not resp.ok:
                    stats["backend_error"] += 1
                    return None
                text = resp.text
                cache.put(req, {"text": text})
                stats["called"] += 1
            got = parse(text)
            if got is None:
                stats["unparsed"] += 1
                return None
            tgt = got["action"]["action"]
            sa = student_action_kind(r["model_outputs"][ti]
                                     if ti < len(r["model_outputs"]) else None)
            same = (sa == tgt) and (
                tgt != "TOOL_CALL"
                or str(got["action"].get("tool")) in str(r["model_outputs"][ti]))
            stats["ok"] += 1
            stats[f"target_{tgt}"] += 1
            if got["alternatives"]:
                stats["tied"] += 1
            if same:
                stats["derived_KEEP"] += 1
            return {"item_id": st["item_id"], "turn_index": ti,
                    "kind": st["kind"], "reasons": st["reasons"],
                    "transition": transition(r["model_outputs"][ti]
                                             if ti < len(r["model_outputs"]) else None,
                                             got["action"]),
                    "level": st["level"], "category": st["category"],
                    "none_gold": st["none_gold"],
                    "student_input": student_input,         # gold-free, student-visible
                    "student_action": r["model_outputs"][ti]
                    if ti < len(r["model_outputs"]) else None,
                    "target": got["action"], "alternatives": got["alternatives"],
                    "why": got["why"], "target_kind": tgt,
                    "no_correction": bool(same),
                    "teacher": TEACHER}

        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for out in ex.map(one, jobs):
                if out:
                    with _lock:
                        fh.write(json.dumps(out) + "\n"); fh.flush()
        fh.close()
        log.table("labelling", [{"k": k, "v": v} for k, v in sorted(stats.items())])
        log.info(f"wrote {rel(OUT_P)}")


if __name__ == "__main__":
    main()
