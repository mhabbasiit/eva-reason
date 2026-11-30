#!/usr/bin/env python
"""ENTRY POINT -- build an SFT set from CACHED judgements only.

    PYTHONPATH=src python -m v2.sft.salvage --tag train_full
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from v2.data.items import read_jsonl
from v2.judge.client import build_user_prompt, system_prompt
from v2.judge.rubric import parse as parse_judgement
from v2.judge.rubric import rubric_hash
from v2.paths import ITEMS, JUDGMENTS, SFT_DATA, TRAJECTORIES, rel
from v2.sft.select import Candidate, select_for_item
from v2.util.cache import ResponseCache
from v2.util.provenance import sha256_obj
from v2.util.logging import RunLogger

JUDGE_MODEL_NAME = "gemini-2.5-pro"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="train_full")
    a = ap.parse_args()
    with RunLogger(f"sft_salvage_{a.tag}") as log:
        trajs = [json.loads(l) for l in (TRAJECTORIES / f"teacher_{a.tag}.jsonl").open()]
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        cache = ResponseCache(f"judge-{rubric_hash()}")
        log.info(f"candidates {len(trajs)} | rubric {rubric_hash()}")

        stats, by_item = Counter(), {}
        judged_rows = []
        for t in trajs:
            item = items.get(t["item_id"])
            if item is None:
                stats["no_item"] += 1
                continue
            req = {"model": JUDGE_MODEL_NAME, "rubric": rubric_hash(),
                   "system": sha256_obj(system_prompt()),
                   "user": build_user_prompt(t, item), "repeat": 0}
            hit = cache.get(req)
            if hit is None:
                stats["unjudged"] += 1
                continue
            j = parse_judgement(hit["text"])
            if not hasattr(j, "to_dict"):
                stats["unparseable"] += 1
                continue
            stats["judged"] += 1
            judged_rows.append({"item_id": t["item_id"],
                                "candidate_index": t.get("candidate_index"),
                                "trajectory_id": t.get("trajectory_id"), "repeat": 0,
                                "judgement": j.to_dict(), "raw_output": hit["text"]})
            by_item.setdefault(t["item_id"], []).append(
                Candidate(trajectory=t, judgement=j))

        kept, rejected = [], Counter()
        for iid, cands in by_item.items():
            sel = select_for_item(cands, items[iid])
            for c in sel.get("accepted", []):
                row = dict(c.trajectory)
                row["judgement"] = c.judgement.to_dict()
                kept.append(row)
            for r in sel.get("rejected", []):
                for why in (r.get("reasons") or ["unspecified"]):
                    rejected[why] += 1

        jpath = JUDGMENTS / f"judged_{a.tag}_cached.jsonl"
        spath = SFT_DATA / f"sft_candidates_{a.tag}_cached.jsonl"
        jpath.write_text("".join(json.dumps(r) + "\n" for r in judged_rows))
        spath.write_text("".join(json.dumps(c) + "\n" for c in kept))
        log.table("salvage", [{"k": k, "v": v} for k, v in sorted(stats.items())])
        log.info(f"items with >=1 judged candidate {len(by_item)} | selected {len(kept)}")
        log.info(f"top rejection reasons: {rejected.most_common(6)}")
        log.info(f"wrote {rel(jpath)}\n     {rel(spath)}")


if __name__ == "__main__":
    main()
