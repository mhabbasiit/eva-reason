#!/usr/bin/env python
"""ENTRY POINT -- DAgger ITERATION 2, stage 2.

    PYTHONPATH=src python -m v2.dagger.select_states2
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import random

from v2.dagger.rollout import NO_ABN
from v2.dagger.select_states_v4 import (MAX_PER_EPISODE, MAX_PREMATURE_PER_EPISODE,
                                        MAX_REDUNDANT_PER_EPISODE, UNCOND)
from v2.data.items import read_jsonl
from v2.data.sufficiency import analyse
from v2.paths import ITEMS, RESULTS, rel
from v2.util.logging import RunLogger

SEED = 20260913
ROLLOUTS = "results/v2/dagger2_rollouts.shard*.jsonl"
OUT = RESULTS / "dagger2_states.json"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    with RunLogger("dagger2_select") as log:
        R = [json.loads(l) for f in sorted(glob.glob(ROLLOUTS)) for l in open(f)]
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        rng = random.Random(SEED)
        selected, success = [], []
        outcome = collections.Counter()
        for r in R:
            it = items.get(r["item_id"])
            if it is None:
                continue
            a = analyse(it, r)
            turns = r["turns"]
            calls_idx = [i for i, t in enumerate(turns) if t["kind"] == "TOOL_CALL"]
            outcome[(r["component"], "correct" if r["student_correct"] else "wrong/none")] += 1
            v5 = collections.defaultdict(list)
            if a["scorable"] and a["after_sufficient"] and a["sufficiency_turn"] is not None:
                k = a["sufficiency_turn"]
                if k < len(calls_idx):
                    v5[calls_idx[k]].append("continued_after_sufficient_evidence")
            fin = next((i for i, t in enumerate(turns) if t["kind"] == "FINAL"), None)
            premature = (a["scorable"] and fin is not None and r["final_answer"] is not None
                         and a["sufficiency_turn"] is None)
            if premature:
                v5[fin].append("premature_final")
            if (r["none_gold"] and fin is not None and r["final_answer"] is not None
                    and not NO_ABN.search(str(r["final_answer"]))       # names a finding
                    and a["scorable"] and a["S"] < 1.0):
                v5[fin].append("none_exclusion_unsupported")
            keep, red, prem = [], 0, 0
            for st in r["corrective_states"]:
                rs = [x for x in st["reasons"] if x in UNCOND
                      and x != "continued_after_sufficient_evidence"]
                rs += v5.pop(st["turn_index"], [])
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
            for ti, rs in v5.items():
                keep.append({"turn_index": ti, "reasons": rs, "turn_kind": turns[ti]["kind"]})
            merged = {}
            for s in keep:
                m = merged.setdefault(s["turn_index"], {"turn_index": s["turn_index"], "reasons": [],
                                                        "turn_kind": s["turn_kind"]})
                m["reasons"] += [x for x in s["reasons"] if x not in m["reasons"]]
            keep = sorted(merged.values(), key=lambda s: s["turn_index"])
            base = {"item_id": r["item_id"], "level": r["level"], "category": r["category"],
                    "none_gold": r["none_gold"], "component": r["component"],
                    "scorable": a["scorable"], "role": a.get("role")}
            if keep:
                pri = sorted(keep, key=lambda s: (not ({"none_exclusion_unsupported", "incorrect_final"} & set(s["reasons"])), s["turn_index"]))
                for s in sorted(pri[:MAX_PER_EPISODE], key=lambda s: s["turn_index"]):
                    selected.append({**s, **base, "kind": "corrective"})
            else:
                n = len(r["prompts"])
                if n:
                    success.append({**base, "kind": "success", "turn_index": rng.randrange(n),
                                    "reasons": ["successful_state"], "turn_kind": "OK"})
        allst = selected + success
        key = lambda s: (s["item_id"], s["turn_index"])
        assert len({key(s) for s in allst}) == len(allst)
        by_reason = collections.Counter(x for s in selected for x in s["reasons"])
        rep = {"detector": "v5 (frozen sufficiency.py)", "policy": R[0]["policy"] if R else None,
               "source_episodes": len(R),
               "student_outcome_by_component": {f"{k[0]}|{k[1]}": v for k, v in sorted(outcome.items())},
               "total": len(allst), "corrective_states": len(selected), "success_states": len(success),
               "by_correction_type": dict(by_reason.most_common()),
               "by_level": dict(collections.Counter(s["level"] for s in allst)),
               "by_category": dict(collections.Counter(s["category"] for s in allst)),
               "by_component": dict(collections.Counter(s["component"] for s in allst)),
               "none_gold_share": round(sum(1 for s in allst if s["none_gold"]) / max(1, len(allst)), 4),
               "states": allst}
        OUT.write_text(json.dumps(rep, indent=1) + "\n")
        for k in ("source_episodes", "total", "corrective_states", "success_states", "none_gold_share"):
            log.info(f"  {k:20s} {rep[k]}")
        log.info(f"  student outcome {rep['student_outcome_by_component']}")
        log.info(f"  types {rep['by_correction_type']}")
        log.info(f"  components {rep['by_component']} | categories {rep['by_category']}")
        log.info(f"wrote {rel(OUT)}")


if __name__ == "__main__":
    main()
