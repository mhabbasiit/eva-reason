#!/usr/bin/env python
"""ENTRY POINT -- stage 1.

    PYTHONPATH=src python -m v2.dagger.rollout --n 800 --device cuda:0 --shard 0/2
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re

from v2.data.grounding import concepts_in
from v2.data.items import read_jsonl
from v2.episode.env import DEFAULT_MAX_TURNS
from v2.eval.usability import panels_for
from v2.dagger.outcome import reachable_required, score
from v2.paths import ITEMS, MANIFESTS, RESULTS, ROOT, rel
from v2.teacher.agent1 import run_episode
from v2.util.logging import RunLogger
from v2.util.qwen_backend import QwenBackend

FREEZE = MANIFESTS / "eva_reason_v2_keep_frozen.json"
INIT = ROOT / "data" / "v2" / "checkpoints" / "eva-reason-sft-v1" / "best"
OUT = RESULTS / "dagger_rollouts.jsonl"
NO_ABN = re.compile(r"\bnone\b|all within expected|all normal|no significant", re.I)
SEED = 20260909
L3 = "L3_ADAPTIVE_REASONING"


def hard_items(frozen, sel_ids, n, rng):
    """Hard TRAIN items, weighted by structure."""
    train = [i for i, r in frozen.items() if r["split"] == "train"]
    unusable = set(train) - sel_ids
    w = []
    for i in train:
        r = frozen[i]
        lv = r["depth"]["level"]
        if lv != L3:
            weight = 0.15 if lv == "L2_COMPOSITIONAL" else 0.0
        else:
            weight = 1.0
            if r["category"] in ("Anatomy", "Reasoning"):
                weight *= 1.6
            if NO_ABN.search(str(r["gold_answer"])):
                weight *= 2.0
            if i in unusable:
                weight *= 2.0
        w.append(weight)
    pool = [i for i, x in zip(train, w) if x > 0]
    ww = [x for x in w if x > 0]
    picked, seen = [], set()
    while len(picked) < n and len(seen) < len(pool):
        c = rng.choices(pool, weights=ww, k=1)[0]
        if c not in seen:
            seen.add(c); picked.append(c)
    return picked


def corrective_states(item, tr, frozen_row):
    """States the student visited that warrant a teacher next-action label."""
    turns = tr["turns"]
    calls = [t for t in turns if t["kind"] == "TOOL_CALL"]
    c = score(item, tr)
    gold = str(item.gold_answer).strip().lower()
    final = str(tr["final_answer"] or "").strip().lower()
    wrong = bool(item.answer_space) and tr["final_answer"] is not None and final != gold
    out = []
    seen_keys = set()
    for idx, t in enumerate(turns):
        prefix_calls = [x for x in turns[:idx] if x["kind"] == "TOOL_CALL"]
        reasons = []
        if t["kind"] == "TOOL_CALL":
            key = str(t.get("call"))
            if key in seen_keys:
                reasons.append("redundant_request")
            if t.get("outcome") in ("invalid", "unproductive"):
                reasons.append("unproductive_request")
            got = set()
            for p in prefix_calls:
                got |= {cc for cc in concepts_in(item)
                        if cc.split()[0][:6] in str(p.get("call") or "").lower()}
            if got >= reachable_required(item) and reachable_required(item):
                reasons.append("continued_after_sufficient_evidence")
            if len(prefix_calls) >= DEFAULT_MAX_TURNS - 3:
                reasons.append("approaching_turn_cap")
            seen_keys.add(key)
        elif t["kind"] == "FINAL":
            if wrong:
                reasons.append("incorrect_final")
            if c.S < 1.0:
                reasons.append("premature_final")
        if reasons:
            out.append({"turn_index": idx, "reasons": reasons,
                        "kind": t["kind"]})
    if tr["stop_reason"] in ("unproductive", "turn_cap"):
        out.append({"turn_index": max(0, len(turns) - 1),
                    "reasons": [f"stop_{tr['stop_reason']}"], "kind": "STOP"})
    return out, c, wrong


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    i_sh, n_sh = (int(x) for x in a.shard.split("/"))

    with RunLogger(f"dagger_rollout_s{i_sh}") as log:
        frozen = {r["item_id"]: r for r in json.loads(FREEZE.read_text())["items"]}
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        sel = {json.loads(l)["item_id"]
               for l in open("data/v2/sft/sft_candidates_train_full.jsonl")}
        chosen = hard_items(frozen, sel, a.n, random.Random(SEED))
        mine = [x for k, x in enumerate(chosen) if k % n_sh == i_sh]
        log.info(f"hard TRAIN items {len(chosen)} | this shard {len(mine)} | "
                 f"{dict(collections.Counter(frozen[i]['depth']['level'] for i in chosen))}")
        log.info(f"categories {dict(collections.Counter(frozen[i]['category'] for i in chosen))}"
                 f" | None-gold {sum(1 for i in chosen if NO_ABN.search(str(frozen[i]['gold_answer'])))}")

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
                "category": frozen[iid]["category"],
                "none_gold": bool(NO_ABN.search(str(frozen[iid]["gold_answer"]))),
                "student_correct": (None if not it.answer_space else not wrong),
                "stop_reason": tr["stop_reason"], "n_turns": len(tr["turns"]),
                "reward": c.total, "S": c.S, "n_calls": c.n_calls, "n_dup": c.n_dup,
                "corrective_states": states,
                "prompts": tr["prompts"], "model_outputs": tr["model_outputs"],
                "turns": tr["turns"], "final_answer": tr["final_answer"]}) + "\n")
            fh.flush()
            if (k + 1) % 50 == 0:
                log.info(f"{k+1}/{len(mine)} rollouts")
        fh.close()
        log.info(f"wrote {rel(path)}")


if __name__ == "__main__":
    main()
