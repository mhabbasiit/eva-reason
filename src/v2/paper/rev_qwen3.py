#!/usr/bin/env python
"""Backbone-robustness check.

    PYTHONPATH=src python -m v2.paper.rev_qwen3 smoke  --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_qwen3 train  --arm direct   --device cuda:1
    PYTHONPATH=src python -m v2.paper.rev_qwen3 train  --arm required --device cuda:1
    PYTHONPATH=src python -m v2.paper.rev_qwen3 train  --arm eva      --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_qwen3 eval   --arm eva --split test_public --shard 0/2 --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_qwen3 merge  --arm eva --split test_public
    PYTHONPATH=src python -m v2.paper.rev_qwen3 report
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from v2.paths import ROOT, rel

QWEN3 = "Qwen/Qwen3-VL-4B-Instruct"
QWEN3_REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
CK = ROOT / "data/v2/checkpoints"
RES = ROOT / "results/v2/paper/rev/qwen3_backbone"
ARMS = {
    "direct": ("eva-q3-direct-sft", "qwen3_rev_direct", "direct", "eva-rev-direct-sft", "qwen_rev_direct"),
    "required": ("eva-q3-required-sft", "qwen3_rev_required", "required", "eva-rev-required-sft", "qwen_rev_required"),
    "eva": ("eva-q3-eva-reason", "qwen3_eva_reason", "toolon", "eva-reason-abl-raw", "qwen_abl_raw"),
}
EVAL_EVERY = {"direct": 40, "required": 40, "eva": 200}     # as in the Qwen2.5 run of each arm
NAMES = {"direct": "Qwen3-VL Direct-SFT", "required": "Qwen3-VL Static Relevant-Evidence", "eva": "Qwen3-VL EVA-Reason"}


def use_qwen3() -> None:
    """Point the existing loaders at Qwen3-VL-4B."""
    from transformers import Qwen3VLForConditionalGeneration
    import v2.sft_utils as DT
    import v2.train as PT
    import v2.util.qwen_backend as QB
    setattr(sys.modules["transformers"], "Qwen2_5_VLForConditionalGeneration", Qwen3VLForConditionalGeneration)
    from transformers import Qwen2_5_VLForConditionalGeneration as chk
    assert chk is Qwen3VLForConditionalGeneration
    DT.BASE = PT.BASE = QB.MODEL_ID = QWEN3
    DT.REV = PT.REV = QB.REVISION = QWEN3_REV


def _annotate(arm: str, gpu: str, t0: float) -> None:
    from v2.paper.rev_common import sha
    out = CK / ARMS[arm][0]; cfg = json.loads((out / "config.json").read_text())
    import torch, transformers, peft
    cfg.update({"backbone": QWEN3, "backbone_revision": QWEN3_REV, "init": f"fresh LoRA on {QWEN3.split('/')[1]}",
                "base": QWEN3, "base_revision": QWEN3_REV, "rev_arm": f"qwen3_{arm}", "eval_every": EVAL_EVERY[arm],
                "qwen25_counterpart": rel(CK / ARMS[arm][3]),
                "trainer": "v2.paper.rev_train.train_direct" if arm != "eva" else "v2.train (ABL_RAW recipe; arm table extended at import)",
                "env": {"python_env": "envs/qwen3vl", "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
                "gpu": {"device": gpu, "name": torch.cuda.get_device_name(gpu)}, "train_wall_h": round((time.time() - t0) / 3600, 2),
                "deviations": ["backbone Qwen3-VL-4B-Instruct instead of Qwen2.5-VL-3B-Instruct",
                               "transformers 4.57.6 / peft 0.17.1 (qwen3_vl not in 4.51.3); torchvision 0.28.0 (required by the Qwen3-VL processor)"]
                              + (["auxiliary DAgger / paired / None-repair rows are reused from the Qwen2.5-VL-3B student's states (not regenerated on-policy)"] if arm == "eva" else []),
                "adapter_sha": {f.name: sha(f) for f in (out / "best").glob("*.safetensors")}})
    (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")


def train(arm: str, device: str) -> None:
    use_qwen3()
    out = CK / ARMS[arm][0]
    assert not (out / "config.json").exists(), f"{rel(out)} exists; not overwriting"
    t0 = time.time()
    if arm == "eva":
        import v2.train as PT
        PT.ARMS["Q3_EVA"] = "qwen-base"; PT.ARM_DATA["Q3_EVA"] = PT.ARM_DATA["ABL_RAW"]; PT.OUT_NAME["Q3_EVA"] = out.name
        sys.argv = ["v2.train", "--arm", "Q3_EVA", "--device", device, "--epochs", "2", "--lr", "1e-4",
                    "--grad-accum", "16", "--eval-every", str(EVAL_EVERY[arm])]
        PT.main()
    else:
        import v2.paper.rev_train as RT
        f, system, _ = RT.ARMS[arm]; RT.ARMS[f"q3_{arm}"] = (f, system, out.name)
        RT.train_direct(f"q3_{arm}", argparse.Namespace(device=device, epochs=2, lr=1e-4, grad_accum=16, eval_every=EVAL_EVERY[arm]))
    _annotate(arm, device, t0)


def evaluate(arm: str, split: str, shard: str, device: str) -> None:
    use_qwen3()
    import v2.paper.rev_eval as RE
    ck, tag, mode = ARMS[arm][:3]
    best = CK / ck / "best"
    assert (CK / ck / "config.json").exists() and "adapter_sha" in json.loads((CK / ck / "config.json").read_text()), "training not finished"
    sys.argv = ["rev_eval", "--mode", mode, "--tag", tag, "--adapter", str(best), "--split", split, "--shard", shard, "--device", device]
    RE.main()


def merge(arm: str, split: str) -> None:
    import v2.paper.rev_eval as RE
    from v2.eval.frontier_baseline import OUT
    tag = ARMS[arm][1]
    sys.argv = ["rev_eval", "--mode", ARMS[arm][2], "--tag", tag, "--split", split, "--merge"]
    RE.main()
    key = f"{QWEN3}@{QWEN3_REV[:8]}+{rel(CK / ARMS[arm][0] / 'best')} [{ARMS[arm][2]}]"
    for kind in ("predictions", "trajectories"):
        p = OUT / f"{tag}_{split}_{kind}.jsonl"
        rows = [json.loads(l) for l in p.open()]
        for r in rows:
            r["model"] = key
        p.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))


def smoke(device: str) -> None:
    """Compatibility checks before any full training."""
    use_qwen3()
    import random
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from v2.sft_utils import CACHE, MAX_LEN, collate, parse_action
    from v2.data.items import read_jsonl
    from v2.episode.env import DEFAULT_MAX_TURNS
    from v2.eval.frontier_baseline import _panel_path
    from v2.paper.rev_common import OUT_DATA, SYSTEM_DIRECT
    from v2.paper.rev_required import SYSTEM_REQUIRED
    from v2.paper.rev_train import collate_sys
    from v2.paths import ITEMS
    from v2.router.semantic import RoutedEpisode
    from v2.teacher.agent1 import run_episode
    from v2.util.qwen_backend import QwenBackend
    rep = {"backbone": QWEN3, "revision": QWEN3_REV}
    proc = AutoProcessor.from_pretrained(QWEN3, revision=QWEN3_REV, cache_dir=CACHE)
    base = Qwen3VLForConditionalGeneration.from_pretrained(QWEN3, revision=QWEN3_REV, cache_dir=CACHE, torch_dtype=torch.bfloat16, device_map=device)
    rep["head_tokens"] = proc.tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    base.gradient_checkpointing_enable(); base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    lora_mods = sorted({n.split(".lora_")[0] for n, _ in model.named_parameters() if "lora_" in n})
    rep["lora"] = {"n_modules": len(lora_mods), "in_vision_tower": sum("visual" in m for m in lora_mods),
                   "trainable_M": round(sum(p.numel() for n, p in model.named_parameters() if "lora_" in n) / 1e6, 1)}
    rng = random.Random(0)
    files = {"eva": (OUT_DATA.parent / "raw.jsonl", None), "direct": (OUT_DATA / "direct_train.jsonl", SYSTEM_DIRECT),
             "required": (OUT_DATA / "required_train.jsonl", SYSTEM_REQUIRED)}
    rep["data"] = {}
    for arm, (path, system) in files.items():
        exs = [json.loads(l) for l in path.open()]
        longest = sorted(exs, key=lambda e: len(e["prompt"]) + len(e["target"]))[-150:]
        sample = rng.sample(exs, 150) + longest
        lens, masked = [], 0
        for e in sample:
            b = collate([e], proc, "cpu", _panel_path) if system is None else collate_sys([e], proc, "cpu", _panel_path, system)
            lens.append(int(b["attention_mask"].sum())); masked += int((b["labels"] != -100).sum()) == 0
        e = next(x for x in exs if x.get("target_kind") == "TOOL_CALL") if arm == "eva" else exs[0]
        b = collate([e], proc, model.device, _panel_path) if system is None else collate_sys([e], proc, model.device, _panel_path, system)
        model.train(); loss = model(**b).loss; loss.backward()
        gnorm = sum(float(p.grad.norm()) for n, p in model.named_parameters() if "lora_" in n and p.grad is not None)
        model.zero_grad()
        tgt_text = proc.tokenizer.decode(b["input_ids"][0][b["labels"][0] != -100])
        rep["data"][arm] = {"n_rows": len(exs), "max_tokens_sampled": max(lens), "n_over_max_len": sum(l >= MAX_LEN for l in lens),
                            "fully_masked_in_sample": masked, "sample_size": len(sample), "loss": round(float(loss), 4),
                            "lora_grad_norm_sum": round(gnorm, 4), "target_decoded_matches": tgt_text.strip().startswith(e["target"].strip()[:40]),
                            "target_kind": e.get("target_kind", "FINAL")}
    del model, base; torch.cuda.empty_cache()
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    raw = [json.loads(l) for l in (OUT_DATA.parent / "raw.jsonl").open()]
    first = {}
    for r in raw:
        if r["item_id"] in items and items[r["item_id"]].answer_space and r["item_id"] not in first:
            first[r["item_id"]] = r["panels"]
    eps = []
    for iid in rng.sample(sorted(first), 3):
        bk = QwenBackend(panels=tuple(_panel_path(p) for p in first[iid]), device=device, adapter=None, name="qwen3-vl-4b-base")
        tr = run_episode(bk, items[iid], max_turns=DEFAULT_MAX_TURNS, episode_cls=RoutedEpisode)
        outs = tr.get("model_outputs", [])
        eps.append({"split_of_item": items[iid].split if hasattr(items[iid], "split") else "train (raw.jsonl)",
                    "n_turns": tr["summary"]["n_turns"], "n_tool_calls": tr["summary"]["n_tool_calls"], "stop_reason": tr["summary"]["stop_reason"],
                    "parsed_actions": [bool(parse_action(o)) for o in outs][:6], "first_output": (outs[0][:300] if outs else None),
                    "backend_errors": tr.get("backend_errors", [])[:2]})
    rep["toolon_base_episodes"] = eps
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "smoke.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps(rep, indent=1, default=str))


def report() -> None:
    """Paired comparison on test_public with the paper's procedures (rev_stats), Holm over the two contrasts."""
    from v2.eval.canonical import score_canonical
    from v2.eval.frontier_baseline import OUT, frozen_split
    from v2.paper.oneshot import n_scalars
    from v2.paper.rev_stats import compare, holm
    pairs, bad = frozen_split("test_public"); assert not bad
    pairs = [(it, fr) for it, fr in pairs if it.answer_space]
    IT = {it.item_id: it for it, _ in pairs}; FR = {it.item_id: fr for it, fr in pairs}
    ids = sorted(IT); subj = {i: IT[i].subject_id for i in ids}
    lv = lambda L: [i for i in ids if FR[i]["depth"]["level"].startswith(L)]
    G = {"Overall": ids, "L3": lv("L3")}
    for f in ("Anatomy", "Reasoning", "Presence"):
        G[f] = [i for i in lv("L3") if FR[i]["category"] == f]
    C, beh, cost = {}, {}, {}
    for arm, (ck, tag, mode, _, _) in ARMS.items():
        P = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{tag}_test_public_predictions.jsonl").open()}
        T = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{tag}_test_public_trajectories.jsonl").open()}
        assert set(ids) <= set(P), arm
        C[arm] = {i: {"correct": bool(score_canonical(P[i].get("final_answer"), IT[i].gold_answer, IT[i].answer_space))} for i in ids}
        l3 = G["L3"]
        if mode == "toolon":
            vals = []
            for i in l3:
                seen = {}
                for t in T[i]["turns"]:
                    o = t.get("observation")
                    if t.get("kind") == "TOOL_CALL" and isinstance(o, dict) and "error" not in o and t.get("call") not in seen:
                        seen[t["call"]] = n_scalars(o)
                vals.append(sum(seen.values()))
            beh[arm] = {"values_per_L3_item": round(sum(vals) / len(l3), 2),
                        "tool_requests_per_L3_item": round(sum(P[i]["n_tool_calls"] for i in l3) / len(l3), 2)}
        elif mode == "required":
            beh[arm] = {"values_supplied_per_L3_item": round(sum(T[i]["evidence_stats"]["values"] for i in l3) / len(l3), 2),
                        "planned_calls_per_L3_item": round(sum(T[i]["evidence_stats"]["planned"] for i in l3) / len(l3), 2),
                        "retrieved_calls_per_L3_item": round(sum(T[i]["evidence_stats"]["retrieved"] for i in l3) / len(l3), 2),
                        "tool_requests_per_L3_item": 0}
        else:
            beh[arm] = {"values_per_L3_item": 0, "tool_requests_per_L3_item": 0}
        lat = [T[i]["telemetry"]["latency_s"] for i in ids if "telemetry" in T[i]] or [T[i].get("summary", {}).get("latency_s", 0) for i in ids]
        calls = [T[i].get("telemetry", {}).get("model_calls", len(T[i].get("model_outputs", []))) for i in ids]
        cfg = json.loads((CK / ck / "config.json").read_text())
        cost[arm] = {"train_gpu_h": cfg.get("train_wall_h"), "gpu": cfg.get("gpu", {}).get("name"),
                     "test_gpu_s_per_item": round(sum(lat) / len(ids), 2), "test_model_calls_per_item": round(sum(calls) / len(ids), 2),
                     "checkpoint": rel(CK / ck / "best"), "best_step": cfg.get("best_step"), "steps": cfg.get("steps"),
                     "adapter_sha256": cfg.get("adapter_sha", {}).get("adapter_model.safetensors")}
    C25 = {}
    for arm, (_, _, _, _, tag25) in ARMS.items():
        P = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{tag25}_test_public_predictions.jsonl").open()}
        C25[arm] = {i: bool(score_canonical(P[i].get("final_answer"), IT[i].gold_answer, IT[i].answer_space)) for i in ids}
    res = {"backbone": QWEN3, "revision": QWEN3_REV, "groups": {}, "behaviour_L3": beh, "cost": cost,
           "qwen25_reference_acc": {g: {a: round(100 * sum(C25[a][i] for i in mem) / len(mem), 1) for a in ARMS} for g, mem in G.items()}}
    for g, mem in G.items():
        d = {"n": len(mem), "acc": {a: round(100 * sum(C[a][i]["correct"] for i in mem) / len(mem), 1) for a in ARMS}, "paired": {}}
        cs = {o: compare(g, mem, C["eva"], C[o], subj) for o in ("direct", "required")}
        for (o, c), hp in zip(cs.items(), holm([c["subject_signflip_p"] for c in cs.values()])):
            d["paired"][f"EVA vs {o}"] = {"delta_pp": c["delta_pp"], "ci95": c["subject_boot_ci95"], "signflip_p": c["subject_signflip_p"],
                                          "mcnemar_p": c["item_mcnemar_p_exact"], "holm_p": hp, "discordant": [c["discordant_A_only"], c["discordant_B_only"]]}
        res["groups"][g] = d
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    md = ["| Model | Overall | L3 | Anatomy | Reasoning | Presence |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        md.append(f"| {NAMES[a]} | " + " | ".join(str(res["groups"][g]["acc"][a]) for g in G) + " |")
    md += ["", "Qwen2.5-VL-3B reference (reported runs, same scorer):", "", "| Model | Overall | L3 | Anatomy | Reasoning | Presence |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        md.append(f"| {NAMES[a].replace('Qwen3-VL', 'Qwen2.5-VL')} | " + " | ".join(str(res["qwen25_reference_acc"][g][a]) for g in G) + " |")
    md += ["", "| Contrast | Group | Δ pp | subject CI95 | sign-flip p | McNemar p | Holm p |", "|---|---|---|---|---|---|---|"]
    for g in G:
        for k, v in res["groups"][g]["paired"].items():
            md.append(f"| {k} | {g} | {v['delta_pp']:+.1f} | {v['ci95']} | {v['signflip_p']:.3g} | {v['mcnemar_p']:.3g} | {v['holm_p']:.3g} |")
    (RES / "results.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); print(json.dumps({"behaviour_L3": beh, "cost": cost}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "train", "eval", "merge", "report"])
    ap.add_argument("--arm", choices=sorted(ARMS)); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--split", default="test_public", choices=["val", "test_public"]); ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    {"smoke": lambda: smoke(a.device), "train": lambda: train(a.arm, a.device), "eval": lambda: evaluate(a.arm, a.split, a.shard, a.device),
     "merge": lambda: merge(a.arm, a.split), "report": report}[a.cmd]()
