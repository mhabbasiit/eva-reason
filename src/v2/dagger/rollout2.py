#!/usr/bin/env python
"""ENTRY POINT -- DAgger ITERATION 2, stage 1.

    PYTHONPATH=src python -m v2.dagger.rollout2 --device cuda:0 --shard 0/2
"""
from __future__ import annotations

import argparse
import collections
import json
import random

from v2.dagger.rollout import FREEZE, L3, NO_ABN, corrective_states
from v2.data.grounding import concepts_in
from v2.data.items import read_jsonl
from v2.episode.env import DEFAULT_MAX_TURNS
from v2.eval.usability import panels_for
from v2.paths import ITEMS, RESULTS, ROOT, rel
from v2.teacher.agent1 import run_episode
from v2.util.logging import RunLogger
from v2.util.qwen_backend import QwenBackend

INIT = ROOT / "data/v2/checkpoints/eva-reason-dagger-B/best"     # iteration-1 Arm B
OUT = RESULTS / "dagger2_rollouts.jsonl"
SEED = 20260913
QUOTA = {"none_L3": 465, "reasoning_L3": 230, "anatomy_L3": 87, "presence_L3": 110, "L2": 108}
OPEN_WEIGHT = 0.3


def component(r):
    lv = r["depth"]["level"]
    if lv == L3:
        if NO_ABN.search(str(r["gold_answer"])):
            return "none_L3"
        return {"Reasoning": "reasoning_L3", "Anatomy": "anatomy_L3",
                "Presence": "presence_L3"}.get(r["category"])
    if lv == "L2_COMPOSITIONAL":
        return "L2"
    return None


def sample_items(frozen, rng):
    pools = collections.defaultdict(list)
    for i, r in frozen.items():
        if r["split"] != "train":
            continue
        c = component(r)
        if c:
            pools[c].append(i)
    picked = []
    for c, n in QUOTA.items():
        pool = sorted(pools[c])
        w = [OPEN_WEIGHT if frozen[i]["question_type"] == "Open" else 1.0 for i in pool]
        if n >= len(pool):
            picked += pool; continue
        chosen, seen = [], set()
        while len(chosen) < n:
            x = rng.choices(pool, weights=w, k=1)[0]
            if x not in seen:
                seen.add(x); chosen.append(x)
        picked += chosen
    rng.shuffle(picked)
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dry", action="store_true", help="print the sample only")
    a = ap.parse_args()
    i_sh, n_sh = (int(x) for x in a.shard.split("/"))
    with RunLogger(f"dagger2_rollout_s{i_sh}") as log:
        frozen = {r["item_id"]: r for r in json.loads(FREEZE.read_text())["items"]}
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        chosen = sample_items(frozen, random.Random(SEED))
        assert all(frozen[i]["split"] == "train" for i in chosen)
        mine = [x for k, x in enumerate(chosen) if k % n_sh == i_sh]
        comp = collections.Counter(component(frozen[i]) for i in chosen)
        log.info(f"iteration-2 TRAIN items {len(chosen)} | this shard {len(mine)} | {dict(comp)}")
        log.info(f"categories {dict(collections.Counter(frozen[i]['category'] for i in chosen))} | "
                 f"question types {dict(collections.Counter(frozen[i]['question_type'] for i in chosen))} | "
                 f"None-gold {sum(1 for i in chosen if NO_ABN.search(str(frozen[i]['gold_answer'])))}")
        if a.dry:
            return
        path = OUT.with_suffix(f".shard{i_sh}.jsonl")
        done = {json.loads(l)["item_id"] for l in path.open()} if path.exists() else set()
        fh = path.open("a")
        for k, iid in enumerate(mine):
            if iid in done:
                continue
            it = items[iid]
            be = QwenBackend(panels=tuple(panels_for(it, concepts_in(it))),
                             device=a.device, adapter=str(INIT), temperature=0.0)
            tr = run_episode(be, it, max_turns=DEFAULT_MAX_TURNS)
            states, c, wrong = corrective_states(it, tr, frozen[iid])
            fh.write(json.dumps({
                "item_id": iid, "level": frozen[iid]["depth"]["level"],
                "category": frozen[iid]["category"], "component": component(frozen[iid]),
                "none_gold": bool(NO_ABN.search(str(frozen[iid]["gold_answer"]))),
                "student_correct": (None if not it.answer_space else not wrong),
                "stop_reason": tr["stop_reason"], "n_turns": len(tr["turns"]),
                "reward": c.total, "S": c.S, "n_calls": c.n_calls, "n_dup": c.n_dup,
                "corrective_states": states, "policy": rel(INIT),
                "prompts": tr["prompts"], "model_outputs": tr["model_outputs"],
                "turns": tr["turns"], "final_answer": tr["final_answer"]}) + "\n")
            fh.flush()
            if (k + 1) % 50 == 0:
                log.info(f"{k+1}/{len(mine)} rollouts")
        fh.close()
        log.info(f"wrote {rel(path)}")


if __name__ == "__main__":
    main()
