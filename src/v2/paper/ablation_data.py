#!/usr/bin/env python
"""Training corpus for EVA-Reason, derived from the SAME sources as the final clean set.

    PYTHONPATH=src python -m v2.paper.ablation_data --which raw
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re

from v2.data.grounding import concepts_in
from v2.data.items import read_jsonl
from v2.episode.env import Episode
from v2.eval.usability import panels_for
from v2.paths import ITEMS, RESULTS, ROOT, rel
from v2.util.logging import RunLogger

SEED = 20260916
OUT = ROOT / "data/v2/ablation"
NO = re.compile(r"\bnone\b|all within expected|all normal|no significant", re.I)
QUOTA = {"L1_measurement_traj": 700, "L2_location_traj": 800, "L3_final_repeat": 2}


def write(name, exs, extra, log):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.jsonl"
    with p.open("w") as fh:
        for e in exs:
            fh.write(json.dumps(e) + "\n")
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / f"{name}.sha256").write_text(h + "\n")
    n = len(exs); kinds = collections.Counter(e["target_kind"] for e in exs)
    man = {"n": n, "sha256": h, "seed": SEED, "final_pct": round(100 * kinds["FINAL"] / n, 1),
           "by_source": dict(collections.Counter(e["source"] for e in exs)),
           "level_pct": {k: round(100 * v / n, 1) for k, v in collections.Counter(e["level"].split("_")[0] for e in exs).items()},
           "none_gold_examples": sum(1 for e in exs if e["none_gold"]), "unique_items": len({e["item_id"] for e in exs}), **extra}
    (OUT / f"{name}.manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    for k, v in man.items():
        log.info(f"  {k}: {v}")
    log.info(f"wrote {rel(p)} {h[:16]}")


def raw(log):
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    frozen = {r["item_id"]: r for r in json.loads((ROOT / "manifests/v2/eva_reason_v2_keep_frozen.json").read_text())["items"]}
    lvl = lambda i: frozen[i]["depth"]["level"]
    rng = random.Random(SEED); ex = []; stat = collections.Counter()

    def add(src, item_id, ti, prompt, target, extra=None):
        assert frozen[item_id]["split"] == "train"
        assert "REFERENCE (supervisor" not in prompt and "SUPERVISOR-ONLY" not in prompt and "AVAILABLE EVIDENCE REQUESTS" not in prompt
        try:
            t = json.loads(target)
        except Exception:
            stat["unparseable_target"] += 1; return
        if t.get("action") not in ("TOOL_CALL", "FINAL"):
            stat["invalid_action"] += 1; return
        it = items[item_id]
        ex.append({"item_id": item_id, "turn_index": ti, "split": "train", "level": lvl(item_id),
                   "category": frozen[item_id]["category"], "none_gold": bool(NO.search(str(it.gold_answer))),
                   "reasons": ["raw"], "cls": "raw", "prompt": prompt, "target": target,
                   "target_kind": "FINAL" if t["action"] == "FINAL" else "TOOL_CALL", "source": src,
                   "panels": [p.name for p in panels_for(it, concepts_in(it))], **(extra or {})})

    rows = [json.loads(l) for l in open(ROOT / "data/v2/sft/sft_candidates_train_full.jsonl")]
    by = collections.defaultdict(list)
    for tr in rows:
        if tr["item_id"] in items and frozen.get(tr["item_id"], {}).get("split") == "train":
            by[(lvl(tr["item_id"])[:2], frozen[tr["item_id"]]["category"])].append(tr)
    for k in by:
        rng.shuffle(by[k])
    for (lv, cat), n in (("L1", "Measurement"), QUOTA["L1_measurement_traj"]), (("L2", "Location"), QUOTA["L2_location_traj"]):
        pool = by.get((lv, cat), []); stat[f"subsampled_{lv}_{cat}"] += max(0, len(pool) - n); by[(lv, cat)] = pool[:n]
    for (lv, cat), trs in by.items():
        for tr in trs:
            prompts = tr.get("prompts") or []
            if len(prompts) < len(tr["model_outputs"]):
                it = items[tr["item_id"]]; ep = Episode(it, max_turns=len(tr["model_outputs"]) + 2); prompts = []
                for out in tr["model_outputs"]:
                    prompts.append(ep.user_text())
                    if ep.done:
                        break
                    ep.step(out)
            stat[f"traj_{lv}"] += 1
            for i, out in enumerate(tr["model_outputs"]):
                if i >= len(prompts):
                    break
                reps = QUOTA["L3_final_repeat"] if (lv == "L3" and '"FINAL"' in out) else 1
                for r in range(reps):
                    add("teacher_raw", tr["item_id"], i, prompts[i], out, {"repeat": r > 0})
    for pf in ("sft_patch_none_repair.jsonl", "sft_patch_none_repair_topup.jsonl"):
        for l in open(ROOT / "data/v2/sft" / pf):
            tr = json.loads(l); it = items[tr["item_id"]]; ep = Episode(it, max_turns=len(tr["model_outputs"]) + 2)
            for i, out in enumerate(tr["model_outputs"]):
                p = ep.user_text()
                reps = QUOTA["L3_final_repeat"] if '"FINAL"' in out else 1
                for r in range(reps):
                    add("none_repair_raw", tr["item_id"], i, p, out, {"repeat": r > 0})
                if ep.done:
                    break
                ep.step(out)
    from v2.sft_utils import render
    for cl in ("dagger_labels.jsonl", "dagger2_labels.jsonl"):
        for l in open(RESULTS / cl):
            d = json.loads(l)
            if frozen.get(d["item_id"], {}).get("split") != "train":
                continue
            add("dagger_raw", d["item_id"], d["turn_index"], d["student_input"], render(d["target"]))
    for l in open(RESULTS / "pilot2_pairs.jsonl"):
        p = json.loads(l)
        if frozen.get(p["item_id"], {}).get("split") != "train":
            continue
        for k, s in enumerate(p["states"]):
            add("pair", p["item_id"], p["anchor_turn"] * 10 + k, s["prompt"], s["target"])
    byp = collections.defaultdict(list)
    for e in ex:
        byp[e["prompt"]].append(e)
    final = []
    for pmt, es in byp.items():
        tg = {e["target"] for e in es}
        if len(tg) > 1:
            keep = rng.choice(sorted(tg)); kept_es = [e for e in es if e["target"] == keep]
            stat["conflicting_prompt_kept_one"] += len(es) - len(kept_es); final += kept_es[:1]
        else:
            final += es
    rng.shuffle(final)
    write("raw", final, {"stats": dict(stat), "design": "judge-selected teacher candidates + all Claude DAgger labels + all None repairs + pairs, no deterministic audit"}, log)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--which", choices=["raw"], required=True)
    a = ap.parse_args()
    with RunLogger(f"ablation_data_{a.which}") as log:
        raw(log)


if __name__ == "__main__":
    main()
