#!/usr/bin/env python
"""Training entry point for the matched controls and EVA-Reason variants.

    PYTHONPATH=src python -m v2.paper.rev_train --arm direct          --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_train --arm required        --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_train --arm exhaustive      --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_train --arm holdout_cohort  --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_train --arm recipe1_teacher --device cuda:0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time

from v2.paper.rev_common import CKPT, OUT_DATA, SYSTEM_DIRECT, SYSTEM_EXHAUSTIVE, sha
from v2.paths import rel
from v2.util.logging import RunLogger

from v2.paper.rev_required import SYSTEM_REQUIRED
ARMS = {"direct": ("direct_train.jsonl", SYSTEM_DIRECT, "eva-rev-direct-sft"),
        "exhaustive": ("exhaustive_train.jsonl", SYSTEM_EXHAUSTIVE, "eva-rev-exhaustive-sft"),
        "required": ("required_train.jsonl", SYSTEM_REQUIRED, "eva-rev-required-sft")}
RAW_ARMS = {"holdout_cohort": ("raw_holdout_cohort.jsonl", "eva-rev-holdout-cohort"),
            "recipe1_teacher": ("recipe1_teacher.jsonl", "eva-rev-recipe1-teacher")}
MAX_LEN = 4096


def collate_sys(batch, proc, device, panel_root, system):
    """sft_utils.collate with the system prompt as a parameter (otherwise identical."""
    import torch
    from PIL import Image
    texts, images = [], []
    for e in batch:
        imgs = [Image.open(panel_root(n)).convert("RGB") for n in e["panels"]]
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": e["prompt"]}]
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": e["target"]}]}]
        texts.append(proc.apply_chat_template(msgs, tokenize=False)); images.append(imgs)
    flat = [im for ims in images for im in ims]
    enc = proc(text=texts, images=flat or None, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    labels = enc.input_ids.clone(); labels[enc.attention_mask == 0] = -100
    head = proc.tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    for r in range(labels.size(0)):
        ids = enc.input_ids[r].tolist(); cut = None
        for i in range(len(ids) - len(head), -1, -1):
            if ids[i:i + len(head)] == head:
                cut = i + len(head); break
        labels[r, :(cut if cut is not None else labels.size(1))] = -100
    enc["labels"] = labels
    return {k: v.to(device) for k, v in enc.items()}


def train_direct(arm: str, a) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from v2.sft_utils import BASE, CACHE, REV, parse_action
    from v2.eval.frontier_baseline import _panel_path
    from v2.train import SEED

    fname, system, out_name = ARMS[arm]
    data_path = OUT_DATA / fname; out = CKPT / out_name; out.mkdir(parents=True, exist_ok=True)
    with RunLogger(f"rev_train_{arm}") as log:
        exs = [json.loads(l) for l in data_path.open()]
        rng = random.Random(SEED)
        ids = sorted({e["item_id"] for e in exs})
        held = {i for i in ids if int(hashlib.sha256(f"pilot-mon|{i}".encode()).hexdigest()[:8], 16) % 100 < 5}
        mon = [e for e in exs if e["item_id"] in held]; fit = [e for e in exs if e["item_id"] not in held]
        seen = set(); mon = [e for e in mon if not (e["prompt"] in seen or seen.add(e["prompt"]))]
        rng.shuffle(fit)
        cfg = {"arm": arm, "init": "fresh LoRA on Qwen2.5-VL-3B-Instruct", "base": BASE, "base_revision": REV, "init_sha": None,
               "data": rel(data_path), "data_sha": sha(data_path), "system_prompt": system, "lr": a.lr, "epochs": a.epochs,
               "grad_accum": a.grad_accum, "micro_batch": 1, "max_len": MAX_LEN, "seed": SEED, "n_fit": len(fit), "n_monitor": len(mon),
               "lora": {"r": 32, "alpha": 64, "dropout": 0.05, "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
               "monitor": "item-disjoint 5% of the TRAIN items (same hash as EVA-Reason); score = final_answer_acc; VAL never loaded",
               "selection": "best = highest monitor score over checkpoints every 40 steps + final (EVA-Reason protocol)",
               "test_public_used": False, "val_used": False, "recipe": "identical to eva-reason-abl-raw except system prompt + gold-FINAL target"}
        (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        log.info(f"arm {arm}: fit {len(fit)} | monitor {len(mon)} | data {rel(data_path)} {cfg['data_sha'][:16]}")

        torch.manual_seed(SEED)
        import os
        if os.environ.get("REV_MEM_FRACTION"):
            torch.cuda.set_per_process_memory_fraction(float(os.environ["REV_MEM_FRACTION"]), torch.device(a.device))
        proc = AutoProcessor.from_pretrained(BASE, revision=REV, cache_dir=CACHE)
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE, revision=REV, cache_dir=CACHE, torch_dtype=torch.bfloat16, device_map=a.device)
        base.gradient_checkpointing_enable(); base.enable_input_require_grads()
        model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        params = [q for n, q in model.named_parameters() if "lora_" in n]
        log.info(f"trainable {sum(p.numel() for p in params)/1e6:.1f}M")
        opt = torch.optim.AdamW(params, lr=a.lr)

        @torch.no_grad()
        def monitor():
            model.eval(); tot = [0.0, 0]; fin = n_fin = 0; fin_closed = n_closed = 0
            from PIL import Image
            for e in mon[:200]:
                b = collate_sys([e], proc, model.device, _panel_path, system)
                if int((b["labels"] != -100).sum()) == 0:
                    continue
                l = float(model(**b).loss)
                if l == l:
                    tot[0] += l; tot[1] += 1
                imgs = [Image.open(_panel_path(n)).convert("RGB") for n in e["panels"]]
                msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                        {"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": e["prompt"]}]}]
                t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = proc(text=[t], images=imgs or None, padding=True, return_tensors="pt").to(model.device)
                gen = model.generate(**inp, max_new_tokens=256, do_sample=False)
                pred = parse_action(proc.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0])
                tgt = parse_action(e["target"])
                ok = bool(pred) and str(pred.get("answer")).strip().lower() == str(tgt.get("answer")).strip().lower()
                n_fin += 1; fin += ok
                if e.get("closed"):
                    n_closed += 1; fin_closed += ok
            model.train()
            return {"loss": round(tot[0] / max(1, tot[1]), 4), "final_answer_acc": round(fin / max(1, n_fin), 3),
                    "final_answer_acc_closed": round(fin_closed / max(1, n_closed), 3), "n_closed": n_closed}

        score = lambda m: m["final_answer_acc"]
        hist, step, t0, skipped = [], 0, time.time(), 0
        m0 = monitor(); hist.append({"step": 0, **m0}); log.info(f"MON step 0 {m0}")
        best, best_step = score(m0), 0
        model.save_pretrained(out / "step0000"); model.save_pretrained(out / "best")
        model.train()
        for ep_i in range(a.epochs):
            for i in range(len(fit)):
                b = collate_sys([fit[i]], proc, model.device, _panel_path, system)
                if int((b["labels"] != -100).sum()) == 0:
                    skipped += 1; continue
                loss = model(**b).loss / a.grad_accum
                if not torch.isfinite(loss):
                    skipped += 1; continue
                loss.backward()
                if (i + 1) % a.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
                    if step % 10 == 0:
                        log.info(f"ep {ep_i} step {step} loss {float(loss)*a.grad_accum:.4f} ({time.time()-t0:.0f}s)")
                    if step % a.eval_every == 0:
                        m = monitor(); hist.append({"step": step, **m}); log.info(f"MON step {step} {m}")
                        model.save_pretrained(out / f"step{step:04d}")
                        if score(m) > best:
                            best, best_step = score(m), step; model.save_pretrained(out / "best")
                        (out / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
        m = monitor(); hist.append({"step": step, **m}); model.save_pretrained(out / "final")
        if score(m) > best:
            best, best_step = score(m), step; model.save_pretrained(out / "best")
        (out / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
        cfg.update({"steps": step, "best_step": best_step, "best_monitor_score": best, "skipped_examples": skipped,
                    "adapter_sha": {f.name: sha(f) for f in (out / "best").glob("*.safetensors")}})
        (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        log.info(f"done {arm}: {step} steps | best at step {best_step} -> {rel(out/'best')}")


def train_raw_recipe(arm: str, a) -> None:
    """Run v2.train (the exact EVA-Reason trainer) on the reduced raw corpus."""
    import v2.train as PT
    fname, out_name = RAW_ARMS[arm]
    key = arm.upper()
    PT.ARMS[key] = "qwen-base"; PT.ARM_DATA[key] = OUT_DATA / fname; PT.OUT_NAME[key] = out_name
    sys.argv = ["v2.train", "--arm", key, "--device", a.device, "--epochs", str(a.epochs), "--lr", str(a.lr),
                "--grad-accum", str(a.grad_accum), "--eval-every", str(a.eval_every)]
    PT.main()
    cfg_p = CKPT / out_name / "config.json"
    cfg = json.loads(cfg_p.read_text())
    man = json.loads((OUT_DATA / "manifest.json").read_text())
    extra = man["holdout_cohort"] if arm == "holdout_cohort" else man["recipe_ablation"]["conditions"][arm]
    cfg.update({"rev_arm": arm, "trainer": "v2.train (arm table extended at import)",
                "trainer_sha256": sha(PT.__file__), "condition": extra})
    cfg_p.write_text(json.dumps(cfg, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(ARMS) + sorted(RAW_ARMS), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=40)
    a = ap.parse_args()
    if a.arm in ARMS:
        train_direct(a.arm, a)
    else:
        train_raw_recipe(a.arm, a)


if __name__ == "__main__":
    main()
