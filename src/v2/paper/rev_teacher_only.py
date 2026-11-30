#!/usr/bin/env python
"""Teacher-only EVA-Reason ablation.

    PYTHONPATH=src python -m v2.paper.rev_teacher_only
"""
from __future__ import annotations

import collections
import json
import shutil
import statistics as st

from v2.data.sufficiency import analyse
from v2.eval.canonical import score_canonical
from v2.paper.oneshot import BASE_DIR, TAG as OS_TAG, TO_TAG as R1_TAG, closed_items, frozen_hashes, n_scalars
from v2.paper.rev_common import EVA_TAG
from v2.paper.rev_common import sha
from v2.paper.rev_stats import compare, holm
from v2.paths import ROOT, rel

OUT = ROOT / "results/v2/paper/rev/eva_teacher_only"
CK = ROOT / "data/v2/checkpoints"
TO, EVA = CK / "eva-rev-recipe1-teacher", CK / "eva-reason-abl-raw"
RAW, TO_DATA = ROOT / "data/v2/ablation/raw.jsonl", ROOT / "data/v2/ablation/rev/recipe1_teacher.jsonl"
MODELS = {"Teacher-only": R1_TAG, "EVA-Reason": EVA_TAG, "One-Shot": OS_TAG}


def verify():
    raw = [json.loads(l) for l in RAW.open()]
    teacher = [r for r in raw if r["source"] == "teacher_raw"]
    data = [json.loads(l) for l in TO_DATA.open()]
    ct, ce = json.loads((TO / "config.json").read_text()), json.loads((EVA / "config.json").read_text())
    at, ae = json.loads((TO / "best/adapter_config.json").read_text()), json.loads((EVA / "best/adapter_config.json").read_text())
    same = lambda k: ct.get(k) == ce.get(k)
    checks = {
        "data = the teacher_raw rows of raw.jsonl, row by row": len(teacher) == len(data) == 18978 and teacher == data,
        "excluded sources": sorted({r["source"] for r in raw} - {"teacher_raw"}),
        "trainer: v2.train, unmodified (same trainer as EVA-Reason)": ct.get("trainer", "").startswith("v2.train (unmodified"),
        "base model and init": same("init"),
        "LoRA r/alpha/dropout/targets": same("lora") and at["r"] == ae["r"] and at["lora_alpha"] == ae["lora_alpha"] and at["lora_dropout"] == ae["lora_dropout"] and set(at["target_modules"]) == set(ae["target_modules"]),
        "lr": same("lr"), "epochs": same("epochs"), "grad_accum": same("grad_accum"), "seed": same("seed"),
        "monitor rule": same("monitor"),
        "VAL and test_public unused in training": ct["val_used"] is False and ct["test_public_used"] is False,
        "both configs predate the later _NOIMG trainer change (no 'no_image' field)": "no_image" not in ct and "no_image" not in ce,
        "steps = 2 epochs of the fit set (micro-batch 1 x grad-accum 16)": ct["steps"] == -(-ct["n_fit"] * 2 // ct["grad_accum"]) or abs(ct["steps"] - ct["n_fit"] * 2 / ct["grad_accum"]) < 2,
        "selected adapter hash in config equals file": ct["adapter_sha"]["adapter_model.safetensors"] == sha(TO / "best/adapter_model.safetensors"),
    }
    t_cfg = (TO / "config.json").stat().st_mtime; t_pred = (BASE_DIR / f"{R1_TAG}_test_public_predictions.jsonl").stat().st_mtime
    checks["checkpoint hash recorded before the test_public predictions were written"] = t_cfg < t_pred
    return checks, ct, ce


def scalars_and_reach(it, tr, oneshot):
    turns = ([{"kind": "TOOL_CALL", "call": a["call"], "observation": a["observation"], "outcome": "ok"} for a in tr["acquired"]]
             if oneshot else tr["turns"])
    seen = {}
    for t in turns:
        o = t.get("observation")
        if t.get("kind") == "TOOL_CALL" and isinstance(o, dict) and "error" not in o and t.get("call") not in seen:
            seen[t["call"]] = n_scalars(o)
    an = analyse(it, {"turns": turns})
    calls = tr["budget"]["attempted"] if oneshot else sum(t.get("kind") == "TOOL_CALL" for t in tr["turns"])
    return sum(seen.values()), an, calls


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    before = frozen_hashes()
    checks, ct, ce = verify()
    for name, src in (("training_config.json", TO / "config.json"), ("monitor_log.json", TO / "history.json"), ("eva_reason_config.json", EVA / "config.json")):
        shutil.copyfile(src, OUT / name)
    pairs = closed_items("test_public"); IT = {it.item_id: it for it, _ in pairs}; FR = {it.item_id: fr for it, fr in pairs}
    ids = sorted(IT); subj = {i: IT[i].subject_id for i in ids}
    lv = lambda L: [i for i in ids if FR[i]["depth"]["level"].startswith(L)]
    groups = {"Overall": ids, "L1": lv("L1"), "L2": lv("L2"), "L3": lv("L3")}
    for f in ("Anatomy", "Reasoning", "Presence"):
        groups[f"{f} (L3)"] = [i for i in lv("L3") if FR[i]["category"] == f]
    C, B = {}, {}
    for m, tag in MODELS.items():
        P = {json.loads(l)["item_id"]: json.loads(l) for l in (BASE_DIR / f"{tag}_test_public_predictions.jsonl").open()}
        T = {json.loads(l)["item_id"]: json.loads(l) for l in (BASE_DIR / f"{tag}_test_public_trajectories.jsonl").open()}
        assert set(ids) <= set(P) and set(ids) <= set(T), m
        C[m] = {i: {"correct": bool(score_canonical(P[i].get("final_answer"), IT[i].gold_answer, IT[i].answer_space))} for i in ids}
        B[m] = {i: scalars_and_reach(IT[i], T[i], m == "One-Shot") for i in ids}
    res = {"status": "supplementary ablation; stored predictions only", "checkpoint": rel(TO / "best"),
           "adapter_sha256": sha(TO / "best/adapter_model.safetensors"), "best_step": ct["best_step"], "best_monitor_score": ct["best_monitor_score"],
           "verification": checks, "groups": {}}
    for g, mem in groups.items():
        d = {"n": len(mem), "accuracy_pct": {m: round(100 * sum(C[m][i]["correct"] for i in mem) / len(mem), 1) for m in MODELS},
             "correct": {m: sum(C[m][i]["correct"] for i in mem) for m in MODELS}, "behaviour": {}, "paired": {}}
        for m in MODELS:
            sc = [B[m][i][0] for i in mem]; an = [B[m][i][1] for i in mem if B[m][i][1]["scorable"]]
            d["behaviour"][m] = {"values_per_item": round(st.mean(sc), 2), "tool_calls_per_episode": round(st.mean(B[m][i][2] for i in mem), 2),
                                 "reach_sufficiency": {"reached": sum(a["sufficiency_turn"] is not None for a in an), "n_scorable": len(an),
                                                       "rate_pct": round(100 * sum(a["sufficiency_turn"] is not None for a in an) / len(an), 1) if an else None}}
        cs = {o: compare(g, mem, C["Teacher-only"], C[o], subj) for o in ("EVA-Reason", "One-Shot")}
        for (o, c), hp in zip(cs.items(), holm([c["subject_signflip_p"] for c in cs.values()])):
            d["paired"][f"Teacher-only vs {o}"] = {"delta_pp": c["delta_pp"], "subject_ci95": c["subject_boot_ci95"], "signflip_p": c["subject_signflip_p"],
                                                   "mcnemar_p": c["item_mcnemar_p_exact"], "holm_p": hp, "discordant": [c["discordant_A_only"], c["discordant_B_only"]]}
        res["groups"][g] = d
    res["frozen_unchanged"] = before == frozen_hashes()
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    (OUT / "checkpoint_hash.txt").write_text(f"{res['adapter_sha256']}  {rel(TO / 'best/adapter_model.safetensors')}\n")
    md = ["# Teacher-only EVA-Reason ablation (test_public)", "",
          f"Checkpoint `{rel(TO / 'best')}` (step {ct['best_step']}, adapter sha256 `{res['adapter_sha256'][:16]}…`). Verification: "
          + ("all checks pass." if all(v is True for k, v in checks.items() if k != "excluded sources") else "SEE results.json."), "",
          "| Group | n | Teacher-only | EVA-Reason | One-Shot | TO − EVA pp [CI], Holm p | TO − One-Shot pp [CI], Holm p |", "|---|---|---|---|---|---|---|"]
    for g, d in res["groups"].items():
        a = d["accuracy_pct"]; pe, po = d["paired"]["Teacher-only vs EVA-Reason"], d["paired"]["Teacher-only vs One-Shot"]
        md.append(f"| {g} | {d['n']} | {a['Teacher-only']} | {a['EVA-Reason']} | {a['One-Shot']} | {pe['delta_pp']:+.1f} {pe['subject_ci95']}, {pe['holm_p']:.3g} | {po['delta_pp']:+.1f} {po['subject_ci95']}, {po['holm_p']:.3g} |")
    md += ["", "| Level | Model | values / item | tool calls / episode | reach-sufficiency |", "|---|---|---|---|---|"]
    for g in ("L3", "Overall"):
        for m, b in res["groups"][g]["behaviour"].items():
            r = b["reach_sufficiency"]; md.append(f"| {g} | {m} | {b['values_per_item']} | {b['tool_calls_per_episode']} | {r['reached']}/{r['n_scorable']} = {r['rate_pct']}% |")
    md += ["", f"Frozen artifacts unchanged: {res['frozen_unchanged']}."]
    (OUT / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)); print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
