#!/usr/bin/env python
"""ENTRY POINT -- build the Stage-4 DAgger training sets D1 / D2 / D3 + clean replay.

    PYTHONPATH=src python -m v2.dagger.build_dataset
"""
from __future__ import annotations

import argparse
import collections
from v2.tools.registry import cohort_choices, available_tools
import hashlib
import json
import random

from v2.data.grounding import concepts_in
from v2.data.items import read_jsonl
from v2.data.sufficiency import analyse
from v2.episode.env import Episode
from v2.eval.usability import panels_for
from v2.paths import ITEMS, RESULTS, ROOT, rel
from v2.util.logging import RunLogger

SEED = 20260909
OUT = ROOT / "data" / "v2" / "dagger"
REPLAY_PER_DAGGER = 2.0
DAGGER_REPEAT = 3
REPLAY_MIX = {"L1_DIRECT": 0.20, "L2_COMPOSITIONAL": 0.40, "L3_ADAPTIVE_REASONING": 0.40}


def render(t: dict) -> str:
    """The frozen action grammar the student emits."""
    if t["action"] == "FINAL":
        return json.dumps({"thought": t.get("thought", ""), "action": "FINAL",
                           "answer": t.get("answer")})
    return json.dumps({"thought": t.get("thought", ""), "action": "TOOL_CALL",
                       "tool": t.get("tool"), "args": t.get("args") or {}})


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with RunLogger("dagger_build") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        frozen = {r["item_id"]: r for r in json.loads(
            (ROOT / "manifests/v2/eva_reason_v2_keep_frozen.json").read_text())["items"]}
        L = {(d["item_id"], d["turn_index"]): d
             for d in map(json.loads, open(RESULTS / "dagger_labels.jsonl"))}
        C = json.loads((RESULTS / "dagger_confidence.json").read_text())
        rng = random.Random(SEED)

        def ex(d, target, source):
            it = items[d["item_id"]]
            return {"item_id": d["item_id"], "turn_index": d["turn_index"],
                    "split": "train", "level": d["level"], "category": d["category"],
                    "none_gold": d["none_gold"], "reasons": d["reasons"],
                    "prompt": d["student_input"], "target": render(target),
                    "target_kind": target["action"], "source": source,
                    "panels": [p.name for p in panels_for(it, concepts_in(it))]}

        byprompt = collections.defaultdict(list)
        for k, d in L.items(): byprompt[d["student_input"]].append(k)
        def _sig(t): return (t["action"], str(t.get("tool")), json.dumps(t.get("args") or {}, sort_keys=True), str(t.get("answer")))
        tie_keys = set()
        for pmt, ks in byprompt.items():
            tg = {_sig(L[k]["target"]) for k in ks}                      # Claude labels
            tg |= {_sig(C[f"{k[0]}|{k[1]}"]["target"]) for k in ks if C[f"{k[0]}|{k[1]}"]["target"]}
            if len(ks) > 1 and len(tg) > 1: tie_keys |= set(ks)
        log.info(f"turn-0 tie records (identical prompt, conflicting targets): {len(tie_keys)} "
                 f"conf={[C[f'{k[0]}|{k[1]}']['conf'] for k in sorted(tie_keys)]}")
        RESOLVED_B = ("B: v4 insufficient; Gemini requests an unmet required concept",)
        def _executable(it, t):
            if t["action"] != "TOOL_CALL": return True
            if t.get("tool") not in available_tools(it): return False
            ch = cohort_choices(it).get(t["tool"], {})
            return all(not (a in ch and str(v) not in ch[a]) for a, v in (t.get("args") or {}).items())
        D1, D3 = [], []
        stat = collections.Counter()
        for k, d in L.items():
            c = C[f"{k[0]}|{k[1]}"]
            if k in tie_keys:
                stat["excluded_turn0_tie"] += 1; stat[f"excluded_turn0_tie_conf_{c['conf']}"] += 1; continue
            if c["conf"] == "A" and c["target"]:
                D1.append(ex(d, c["target"], "dagger_A")); stat["A"] += 1
            elif c["conf"] == "B" and c.get("why") in RESOLVED_B and c["target"]:
                if not _executable(items[k[0]], c["target"]):
                    stat["B_resolved_excluded_invalid_target"] += 1; continue
                D1.append(ex(d, c["target"], "dagger_B_resolved")); stat["B_resolved"] += 1
            elif c["conf"] == "B": stat["B_excluded_unresolved"] += 1
            elif c["conf"] == "C": stat["C_excluded"] += 1
            if c["conf"] in ("A", "B"):
                D3.append(ex(d, d["target"], "dagger_claude"))   # Claude's own target
        log.info(f"D1 composition: {dict(stat)}")
        seen = {e["prompt"] for e in D1}
        patch = []
        for pf in ("sft_patch_none_repair.jsonl", "sft_patch_none_repair_topup.jsonl"):
            for l in open(ROOT / "data/v2/sft" / pf):
                tr = json.loads(l); it = items[tr["item_id"]]
                ep = Episode(it, max_turns=len(tr["model_outputs"]) + 2)
                for i, out in enumerate(tr["model_outputs"]):
                    p = ep.state.user_text()
                    if p not in seen:
                        seen.add(p)
                        patch.append({"item_id": tr["item_id"], "turn_index": i,
                                      "split": "train",
                                      "level": frozen[tr["item_id"]]["depth"]["level"],
                                      "category": frozen[tr["item_id"]]["category"],
                                      "none_gold": True, "reasons": ["none_repair"],
                                      "prompt": p, "target": out,
                                      "target_kind": "FINAL" if '"FINAL"' in out else "TOOL_CALL",
                                      "source": "none_patch",
                                      "panels": [q.name for q in panels_for(it, concepts_in(it))]})
                    if ep.done: break
                    ep.step(out)
        D2 = D1 + patch

        rows = [json.loads(l) for l in open(ROOT / "data/v2/sft/sft_candidates_train_full.jsonl")]
        import re as _re
        UN = _re.compile(r"not available|no calibrated|unavailable", _re.I)
        NO = _re.compile(r"\bnone\b|all within expected|all normal|no significant", _re.I)
        clean = []
        for tr in rows:
            it = items.get(tr["item_id"])
            if it is None or frozen[tr["item_id"]]["split"] != "train": continue
            a = analyse(it, tr)
            calls = [str(t.get("call") or "") for t in tr["turns"] if t["kind"] == "TOOL_CALL"]
            if (tr.get("final_answer") is None or (it.answer_space and tr.get("correct") is False)
                    or len(calls) != len(set(calls))
                    or any(UN.search(str(t.get("observation") or "")) for t in tr["turns"] if t["kind"] == "TOOL_CALL")
                    or (a["scorable"] and a["after_sufficient"])
                    or (NO.search(str(it.gold_answer)) and a["scorable"] and a["S"] < 1.0)):
                continue
            clean.append(tr)
        by = collections.defaultdict(list)
        for tr in clean: by[frozen[tr["item_id"]]["depth"]["level"]].append(tr)
        n_replay = int(REPLAY_PER_DAGGER * len(D1) * DAGGER_REPEAT / DAGGER_REPEAT)  # per unique DAgger ex
        replay = []
        for lv, frac in REPLAY_MIX.items():
            pool = by[lv]; rng.shuffle(pool)
            want = int(n_replay * frac); got = 0
            for tr in pool:
                if got >= want: break
                it = items[tr["item_id"]]; ep = Episode(it, max_turns=len(tr["model_outputs"]) + 2)
                for i, out in enumerate(tr["model_outputs"]):
                    replay.append({"item_id": tr["item_id"], "turn_index": i, "split": "train",
                                   "level": lv, "category": frozen[tr["item_id"]]["category"],
                                   "none_gold": False, "reasons": ["replay"],
                                   "prompt": ep.state.user_text(), "target": out,
                                   "target_kind": "FINAL" if '"FINAL"' in out else "TOOL_CALL",
                                   "source": "replay_clean",
                                   "panels": [q.name for q in panels_for(it, concepts_in(it))]})
                    got += 1
                    if ep.done: break
                    ep.step(out)
        assert all(e["split"] == "train" for e in D1 + D2 + D3 + replay)

        def write(name, exs):
            p = OUT / f"{name}.jsonl"
            with p.open("w") as fh:
                for e in exs: fh.write(json.dumps(e) + "\n")
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            (OUT / f"{name}.sha256").write_text(h + "\n")
            return h[:16]
        def prof(exs):
            n = len(exs)
            return {"n": n,
                    "levels": dict(collections.Counter(e["level"].split("_")[0] for e in exs)),
                    "categories": dict(collections.Counter(e["category"] for e in exs)),
                    "actions": dict(collections.Counter(e["target_kind"] for e in exs)),
                    "none_gold_pct": round(100 * sum(e["none_gold"] for e in exs) / n, 1),
                    "keep_anchor_pct": round(100 * sum(1 for e in exs if "successful_state" in e["reasons"]) / n, 1),
                    "sources": dict(collections.Counter(e["source"] for e in exs)),
                    "reasons": dict(collections.Counter(r for e in exs for r in e["reasons"]).most_common(8))}
        rep = {"seed": SEED, "dagger_repeat": DAGGER_REPEAT, "replay_per_dagger": REPLAY_PER_DAGGER,
               "replay_mix": REPLAY_MIX, "clean_replay_pool_trajectories": len(clean),
               "D1_composition": dict(stat),
               "D1": prof(D1), "D2": prof(D2), "D3": prof(D3), "replay": prof(replay),
               "hashes": {"D1": write("D1", D1), "D2": write("D2", D2), "D3": write("D3", D3),
                          "replay": write("replay", replay)}}
        (OUT / "manifest.json").write_text(json.dumps(rep, indent=1) + "\n")
        for k in ("D1", "D2", "D3", "replay"):
            log.info(f"{k}: {json.dumps({x: rep[k][x] for x in ('n','levels','actions','none_gold_pct','keep_anchor_pct')})}")
        log.info(f"replay pool (clean A-grade trajectories) {len(clean)} | hashes {rep['hashes']}")
        log.info(f"wrote {rel(OUT)}")


if __name__ == "__main__":
    main()
