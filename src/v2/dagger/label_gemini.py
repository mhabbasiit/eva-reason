#!/usr/bin/env python
"""ENTRY POINT -- independent Gemini next-action pass on the disagreement sets.

    PYTHONPATH=src python -m v2.dagger.label_gemini --live --yes
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from v2.dagger.label import SYSTEM, parse, teacher_prompt
from v2.data.items import read_jsonl
from v2.paths import ITEMS, RESULTS, rel
from v2.util.cache import ResponseCache
from v2.util.llm import make_backend
from v2.util.logging import RunLogger
from v2.util.provenance import sha256_obj

GEMINI = "gemini-2.5-pro"
OUT = RESULTS / "dagger_labels_gemini.jsonl"
_lock = threading.Lock()


def in_scope(d) -> bool:
    r = set(d["reasons"])
    return (("premature_final" in r and d["transition"] == "KEEP")
            or (d["kind"] == "success" and d["target_kind"] == "TOOL_CALL"
                and d["transition"] != "KEEP")
            or d["none_gold"]
            or "incorrect_final" in r
            or "redundant_request" in r)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true"); ap.add_argument("--yes", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--labels", default=str(RESULTS / "dagger_labels.jsonl"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cache", default="dagger-nextaction-gemini-1")
    ap.add_argument("--all", action="store_true", help="label every state, not only the "
                    "iteration-1 disagreement scope (iteration 2: full two-teacher pass)")
    a = ap.parse_args()
    from pathlib import Path
    OUT_P = Path(a.out)
    with RunLogger("dagger_label_gemini") as log:
        L = [json.loads(l) for l in open(a.labels)]
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        jobs = [d for d in L if a.all or in_scope(d)]
        log.info(f"claude labels {len(L)} | in Gemini scope {len(jobs)}")
        if not (a.live and a.yes):
            log.info("dry run"); return
        done = set()
        if OUT_P.exists():
            done = {(json.loads(l)["item_id"], json.loads(l)["turn_index"]) for l in OUT_P.open()}
        jobs = [d for d in jobs if (d["item_id"], d["turn_index"]) not in done]
        log.info(f"to label {len(jobs)}")
        backend = make_backend("vertex", GEMINI, role="judge")
        cache = ResponseCache(a.cache)
        fh = OUT_P.open("a"); stats = Counter()

        def one(d):
            it = items[d["item_id"]]
            user = teacher_prompt(d["student_input"], str(it.gold_answer), it.answer_space)
            req = {"m": GEMINI, "s": sha256_obj(SYSTEM), "u": user}
            hit = cache.get(req)
            if hit is not None:
                text = hit["text"]; stats["cache"] += 1
            else:
                resp = None
                for _ in range(3):
                    resp = backend.complete(SYSTEM, user)
                    if resp.ok: break
                    stats["retry"] += 1
                if resp is None or not resp.ok:
                    stats["backend_error"] += 1; return None
                text = resp.text; cache.put(req, {"text": text}); stats["called"] += 1
            got = parse(text)
            if got is None:
                stats["unparsed"] += 1; return None
            stats["ok"] += 1
            return {"item_id": d["item_id"], "turn_index": d["turn_index"],
                    "gemini_target": got["action"], "gemini_alternatives": got["alternatives"],
                    "gemini_why": got["why"]}

        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for out in ex.map(one, jobs):
                if out:
                    with _lock:
                        fh.write(json.dumps(out) + "\n"); fh.flush()
        fh.close()
        log.table("gemini labelling", [{"k": k, "v": v} for k, v in sorted(stats.items())])
        log.info(f"wrote {rel(OUT_P)}")


if __name__ == "__main__":
    main()
