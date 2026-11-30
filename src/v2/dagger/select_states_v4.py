#!/usr/bin/env python
"""ENTRY POINT -- rebuild the DAgger state set under sufficiency detector v4.

    PYTHONPATH=src python -m v2.dagger.select_states_v4
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import random

from v2.data.items import read_jsonl
from v2.data.sufficiency import analyse
from v2.paths import ITEMS, RESULTS, rel
from v2.util.logging import RunLogger

MAX_PER_EPISODE = 3
MAX_REDUNDANT_PER_EPISODE = 1
MAX_PREMATURE_PER_EPISODE = 1
SEED = 20260909
OUT = RESULTS / "dagger_states.json"
OLD = RESULTS / "dagger_states_rev3.json"
UNCOND = ("incorrect_final", "stop_unproductive", "stop_turn_cap",
          "approaching_turn_cap", "redundant_request", "unproductive_request")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    with RunLogger("dagger_select_v4") as log:
        R = [json.loads(l)
             for f in sorted(glob.glob("results/v2/dagger_rollouts.shard*.jsonl"))
             for l in open(f)]
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        rng = random.Random(SEED)
        selected, success = [], []
        for r in R:
            it = items.get(r["item_id"])
            if it is None:
                continue
            a = analyse(it, r)
            turns = r["turns"]
            calls_idx = [i for i, t in enumerate(turns) if t["kind"] == "TOOL_CALL"]
            v4 = collections.defaultdict(list)
            if a["scorable"] and a["after_sufficient"] and a["sufficiency_turn"] is not None:
                k = a["sufficiency_turn"]
                if k < len(calls_idx):
                    v4[calls_idx[k]].append("continued_after_sufficient_evidence")
            fin = next((i for i, t in enumerate(turns) if t["kind"] == "FINAL"), None)
            if (a["scorable"] and fin is not None and r["final_answer"] is not None
                    and a["sufficiency_turn"] is None):
                v4[fin].append("premature_final")
            keep, red, prem = [], 0, 0
            for st in r["corrective_states"]:
                rs = [x for x in st["reasons"] if x in UNCOND
                      and x != "continued_after_sufficient_evidence"]
                rs += v4.pop(st["turn_index"], [])
                if "redundant_request" in rs:
                    if red >= MAX_REDUNDANT_PER_EPISODE:
                        rs = [x for x in rs if x != "redundant_request"]
                    else:
                        red += 1
                if "premature_final" in rs:
                    if prem >= MAX_PREMATURE_PER_EPISODE:
                        rs = [x for x in rs if x != "premature_final"]
                    else:
                        prem += 1
                if rs:
                    keep.append({"turn_index": st["turn_index"], "reasons": rs,
                                 "turn_kind": st.get("kind")})
            for ti, rs in v4.items():
                keep.append({"turn_index": ti, "reasons": rs,
                             "turn_kind": turns[ti]["kind"]})
            keep.sort(key=lambda s: s["turn_index"])
            if keep:
                for s in keep[:MAX_PER_EPISODE]:
                    selected.append({**s, "item_id": r["item_id"], "level": r["level"],
                                     "category": r["category"],
                                     "none_gold": r["none_gold"], "kind": "corrective",
                                     "scorable": a["scorable"], "role": a.get("role")})
            else:
                n = len(r["prompts"])
                if n:
                    success.append({"item_id": r["item_id"], "level": r["level"],
                                    "category": r["category"], "none_gold": r["none_gold"],
                                    "kind": "success", "turn_index": rng.randrange(n),
                                    "reasons": ["successful_state"], "turn_kind": "OK",
                                    "scorable": a["scorable"], "role": a.get("role")})
        allst = selected + success
        old = json.loads(OLD.read_text())["states"]
        key = lambda s: (s["item_id"], s["turn_index"])
        oldk, newk = {key(s) for s in old}, {key(s) for s in allst}
        by_reason = collections.Counter(x for s in selected for x in s["reasons"])
        rep = {"detector": "v4 family+bilateral+evidence-role",
               "source_episodes": len(R),
               "old_total": len(old), "new_total": len(allst),
               "retained": len(oldk & newk), "removed": len(oldk - newk),
               "added": len(newk - oldk),
               "corrective_states": len(selected), "success_states": len(success),
               "success_share": round(len(success) / len(allst), 4),
               "by_correction_type": dict(by_reason.most_common()),
               "by_level": dict(collections.Counter(s["level"] for s in allst)),
               "by_category": dict(collections.Counter(s["category"] for s in allst)),
               "none_gold_share": round(sum(1 for s in allst if s["none_gold"])
                                        / len(allst), 4),
               "states": allst}
        OUT.write_text(json.dumps(rep, indent=1) + "\n")
        for k in ("old_total", "new_total", "retained", "removed", "added",
                  "corrective_states", "success_states", "success_share",
                  "none_gold_share"):
            log.info(f"  {k:20s} {rep[k]}")
        log.info(f"  types {rep['by_correction_type']}")
        log.info(f"  levels {rep['by_level']} | categories {rep['by_category']}")
        log.info(f"wrote {rel(OUT)}")


if __name__ == "__main__":
    main()
