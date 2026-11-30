#!/usr/bin/env python
"""Fine-tuned generation baseline on the controlled 279-subject visual-readout task.

    PYTHONPATH=src python -m v2.paper.rev_probe_finetune --smoke --fold 0 --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_probe_finetune --folds 0,2,4 --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_probe_finetune --report
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import random
import re
import time

import numpy as np

from v2.paper.rev_common import CKPT, OUT_RES, sha
from v2.paper.rev_train import collate_sys
from v2.paper.visual_probe import CLASSES, Q_GEN, SYSTEM_GEN, subjects
from v2.paths import ROOT, rel
from v2.util.logging import RunLogger

SEED = 20260914
EPOCHS = 3
OUT = ROOT / "results/v2/paper/rev/probe_finetune"
IDX = {c: i for i, c in enumerate(CLASSES)}

PROTOCOL = 'Question: can standard language-side fine-tuning close the representation-to-generation gap\non the same task where the frozen probe reaches 0.897/0.965 but direct generation is at\nchance (0.333)?'


def bal_acc(gold, pred):
    """macro recall over the classes present in `gold` (the frozen probe's metric."""
    rec = []
    for c in CLASSES:
        ids = [i for i, g in enumerate(gold) if g == c]
        if ids:
            rec.append(sum(1 for i in ids if pred[i] == c) / len(ids))
    return float(np.mean(rec))


def examples(rows):
    return [{"subject": r["subject"], "label": r["label"], "fold": r["fold"], "panels": list(r["tiles"]),
             "prompt": Q_GEN.format(age=r["age"], sex=r["sex"]), "target": r["label"]} for r in rows]


def balanced(train_ex, rng):
    by = collections.defaultdict(list)
    for e in train_ex:
        by[e["label"]].append(e)
    n = max(len(v) for v in by.values())
    out = []
    for c, v in by.items():
        out += [v[i % len(v)] for i in range(n)]
    rng.shuffle(out)
    return out


def run_fold(fold, device, smoke, log):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from v2.sft_utils import BASE, CACHE, REV
    from PIL import Image

    rows = subjects(); ex = examples(rows)
    tr = [e for e in ex if e["fold"] != fold]; te = [e for e in ex if e["fold"] == fold]
    rng = random.Random(SEED + fold); fit = balanced(tr, rng)
    if smoke:
        fit = fit[:8]; te = te[:4]
    out_dir = CKPT / f"eva-rev-probe-ft-fold{fold}"; out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"fold": fold, "base": BASE, "base_revision": REV, "lora": {"r": 32, "alpha": 64, "dropout": 0.05, "targets": ["q_proj", "k_proj", "v_proj", "o_proj"], "scope": "language side only; vision encoder and projector frozen"},
           "lr": 1e-4, "epochs": EPOCHS, "grad_accum": 16, "micro_batch": 1, "max_len": 4096, "seed": SEED,
           "n_train_subjects": len(tr), "n_train_examples_after_balancing": len(fit), "n_test_subjects": len(te),
           "class_balance": "minority classes oversampled to 1:1:1 within the training folds",
           "checkpoint_rule": "fixed end-of-training checkpoint (no inner validation; leak-free by construction)",
           "decoding": "greedy, max_new_tokens=16, first LOW/NORMAL/HIGH token"}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    log.info(f"fold {fold}: train subjects {len(tr)} -> balanced {len(fit)} | test {len(te)}")

    torch.manual_seed(SEED + fold)
    proc = AutoProcessor.from_pretrained(BASE, revision=REV, cache_dir=CACHE)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE, revision=REV, cache_dir=CACHE, torch_dtype=torch.bfloat16, device_map=device)
    base.gradient_checkpointing_enable(); base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    params = [q for n, q in model.named_parameters() if "lora_" in n]
    assert not any("visual" in n or "merger" in n for n, _ in model.named_parameters() if "lora_" in n)
    opt = torch.optim.AdamW(params, lr=1e-4)
    path = lambda n: n
    model.train(); step = 0; t0 = time.time()
    for ep in range(1 if smoke else EPOCHS):
        for i, e in enumerate(fit):
            b = collate_sys([e], proc, model.device, path, SYSTEM_GEN)
            if int((b["labels"] != -100).sum()) == 0:
                continue
            loss = model(**b).loss / 16
            if not torch.isfinite(loss):
                continue
            loss.backward()
            if (i + 1) % 16 == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
                if step % 10 == 0:
                    log.info(f"fold {fold} ep {ep} step {step} loss {float(loss)*16:.4f} ({time.time()-t0:.0f}s)")
    model.save_pretrained(out_dir / "final")
    cfg["steps"] = step; cfg["adapter_sha"] = {f.name: sha(f) for f in (out_dir / "final").glob("*.safetensors")}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")

    model.eval(); OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (f"fold{fold}.smoke.jsonl" if smoke else f"fold{fold}.jsonl")
    with p.open("w") as fh:
        for e in te:
            imgs = [Image.open(x).convert("RGB") for x in e["panels"]]
            msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_GEN}]},
                    {"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": e["prompt"]}]}]
            t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[t], images=imgs, padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                g = model.generate(**inp, max_new_tokens=16, do_sample=False)
            txt = proc.batch_decode(g[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
            m = re.search(r"\b(LOW|NORMAL|HIGH)\b", txt.upper())
            rec = {"subject": e["subject"], "fold": fold, "gold": e["label"], "pred": m.group(1) if m else None, "raw": txt[:120]}
            fh.write(json.dumps(rec) + "\n")
            if smoke:
                print("   ", rec)
    log.info(f"fold {fold} done: {step} steps, {len(te)} generations -> {rel(p)} ({time.time()-t0:.0f}s)")


def report(log):
    rows = subjects(); gold = {r["subject"]: r["label"] for r in rows}
    R = {}
    for f in sorted(OUT.glob("fold*.jsonl")):
        if ".smoke." in f.name:
            continue
        for l in f.open():
            d = json.loads(l); R[d["subject"]] = d
    have = [r["subject"] for r in rows if r["subject"] in R]
    g = [gold[s] for s in have]; p = [R[s]["pred"] for s in have]
    rng = np.random.default_rng(0); idx = np.arange(len(have)); boots = []
    for _ in range(2000):
        k = rng.integers(0, len(have), len(have))
        boots.append(bal_acc([g[i] for i in k], [p[i] for i in k]))
    boots.sort()
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "n": len(have), "folds_complete": sorted({R[s]["fold"] for s in have}),
           "protocol": PROTOCOL,
           "balanced_accuracy_oof": round(bal_acc(g, p), 4), "ci95_bootstrap_2000_seed0": [round(boots[50], 3), round(boots[1950], 3)],
           "accuracy": round(sum(1 for a, b in zip(g, p) if a == b) / len(have), 4),
           "per_class_recall": {c: round(sum(1 for a, b in zip(g, p) if a == c and b == c) / max(1, sum(1 for a in g if a == c)), 3) for c in CLASSES},
           "prediction_distribution": dict(collections.Counter(p)), "parse_rate": round(sum(1 for x in p if x) / len(have), 3),
           "per_fold": {int(k): {"n": sum(1 for s in have if R[s]["fold"] == k),
                                 "bal_acc": round(bal_acc([gold[s] for s in have if R[s]["fold"] == k], [R[s]["pred"] for s in have if R[s]["fold"] == k]), 3)}
                        for k in sorted({R[s]["fold"] for s in have})},
           "reference": {"frozen direct generation (no fine-tuning)": 0.3333, "frozen linear probe, post-projector": 0.8968, "end-to-end CNN": 0.9621, "chance": 0.3333},
           "artifacts": {rel(f): sha(f) for f in sorted(OUT.glob("fold*.jsonl")) if ".smoke." not in f.name},
           "checkpoints": {f"fold{k}": {"dir": f"data/v2/checkpoints/eva-rev-probe-ft-fold{k}", "config": json.loads((CKPT / f"eva-rev-probe-ft-fold{k}" / "config.json").read_text())}
                           for k in sorted({R[s]["fold"] for s in have}) if (CKPT / f"eva-rev-probe-ft-fold{k}" / "config.json").exists()}}
    OUT_RES.mkdir(parents=True, exist_ok=True)
    (OUT_RES / "probe_finetune.json").write_text(json.dumps(out, indent=1) + "\n")
    md = ["# Fine-tuned generation on the controlled 279-subject task (language-side LoRA, vision + projector frozen)", "",
          f"Pooled out-of-fold over {out['n']} subjects, 5 subject-level folds, greedy decoding, chance 0.333.", "",
          "| Readout | balanced accuracy |", "|---|---:|",
          "| Direct generation, no fine-tuning (frozen) | 0.333 |",
          f"| **Fine-tuned generation (this run)** | **{out['balanced_accuracy_oof']:.3f}** [{out['ci95_bootstrap_2000_seed0'][0]:.3f}, {out['ci95_bootstrap_2000_seed0'][1]:.3f}] |",
          "| Frozen linear probe, post-projector | 0.897 |", "| End-to-end CNN | 0.962 |", "",
          f"Per-class recall (LOW/NORMAL/HIGH): {out['per_class_recall']}. Prediction distribution: {json.dumps(out['prediction_distribution'])}. Parse rate {out['parse_rate']:.3f}.", "",
          "| fold | n | balanced acc |", "|---|---:|---:|"] + [f"| {k} | {v['n']} | {v['bal_acc']:.3f} |" for k, v in out["per_fold"].items()] + [""]
    (OUT_RES / "probe_finetune.md").write_text("\n".join(md) + "\n"); log.info("\n" + "\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds", default=""); ap.add_argument("--fold", type=int)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    with RunLogger(f"rev_probe_finetune_{a.folds or a.fold or 'report'}") as log:
        if a.report:
            return report(log)
        folds = [a.fold] if a.fold is not None else [int(x) for x in a.folds.split(",") if x != ""]
        for f in folds:
            run_fold(f, a.device, a.smoke, log)


if __name__ == "__main__":
    main()
