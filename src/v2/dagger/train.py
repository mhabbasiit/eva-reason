#!/usr/bin/env python
"""ENTRY POINT -- Stage-4 DAgger corrective SFT from Partial-SFT.

    PYTHONPATH=src python -m v2.dagger.train --arm A --device cuda:0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

from v2.paths import ROOT, rel
from v2.util.logging import RunLogger

INIT = ROOT / "data/v2/checkpoints/eva-reason-sft-v1/best"
DATA = ROOT / "data/v2/dagger"
CKPT = ROOT / "data/v2/checkpoints"
SEED = 20260909
ARMS = {"B": ["D2", "replay"]}
BASE = "Qwen/Qwen2.5-VL-3B-Instruct"; REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
CACHE = os.environ.get("HF_CACHE_DIR")
_J = re.compile(r"\{.*\}", re.S)
MAX_LEN = 4096


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_examples(arm, repeat, data=DATA):
    man = json.loads((data / "manifest.json").read_text())
    exs = []
    for name in ARMS[arm]:
        rows = [json.loads(l) for l in open(data / f"{name}.jsonl")]
        exs += rows * (repeat if name != "replay" else 1)
    return exs, man


def collate(batch, proc, device, panel_root):
    import torch
    from PIL import Image
    from v2.episode.protocol import SYSTEM
    texts, images = [], []
    for e in batch:
        imgs = [Image.open(panel_root(n)).convert("RGB") for n in e["panels"]]
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": e["prompt"]}]
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": e["target"]}]}]
        texts.append(proc.apply_chat_template(msgs, tokenize=False)); images.append(imgs)
    flat = [im for ims in images for im in ims]
    enc = proc(text=texts, images=flat or None, padding=True, truncation=True,
               max_length=MAX_LEN, return_tensors="pt")
    labels = enc.input_ids.clone(); labels[enc.attention_mask == 0] = -100
    head = proc.tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    for r in range(labels.size(0)):
        ids = enc.input_ids[r].tolist(); cut = None
        for i in range(len(ids) - len(head), -1, -1):
            if ids[i:i + len(head)] == head: cut = i + len(head); break
        labels[r, :(cut if cut is not None else labels.size(1))] = -100
    enc["labels"] = labels
    return {k: v.to(device) for k, v in enc.items()}


def parse_action(text):
    m = _J.search(text or "")
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=40)
    a = ap.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from v2.eval.usability import PANEL_ROOTS
    def panel_root(name):
        stem = name.replace("_contactsheet.png", "")
        for r in PANEL_ROOTS:
            p = r / stem / name
            if p.exists(): return p
        raise FileNotFoundError(name)

    init, data = INIT, DATA
    out = CKPT / f"eva-reason-dagger-{a.arm}"
    out.mkdir(parents=True, exist_ok=True)
    with RunLogger(f"dagger_train_{a.arm}") as log:
        exs, man = load_examples(a.arm, a.repeat, data)
        rng = random.Random(SEED)
        ids = sorted({e["item_id"] for e in exs})
        held = {i for i in ids if int(hashlib.sha256(f"dagger-mon|{i}".encode()).hexdigest()[:8], 16) % 100 < 5}
        mon = [e for e in exs if e["item_id"] in held]; fit = [e for e in exs if e["item_id"] not in held]
        seen = set(); mon = [e for e in mon if not (e["prompt"] in seen or seen.add(e["prompt"]))]
        rng.shuffle(fit)
        cfg = {"arm": a.arm, "init": rel(init), "init_sha": sha(init / "adapter_model.safetensors"),
               "components": ARMS[a.arm], "data_hashes": man["hashes"],
               "dagger_repeat": a.repeat, "lr": a.lr, "epochs": a.epochs,
               "grad_accum": a.grad_accum, "seed": SEED, "n_fit": len(fit), "n_monitor": len(mon),
               "monitor": "item-disjoint 5% of the arm's own mixture; VAL never loaded",
               "test_public_used": False, "val_used": False}
        (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        log.info(f"arm {a.arm}: fit {len(fit)} | monitor {len(mon)} | "
                 f"sources {json.dumps({s: sum(1 for e in fit if e['source']==s) for s in set(e['source'] for e in fit)})}")

        torch.manual_seed(SEED)
        proc = AutoProcessor.from_pretrained(BASE, revision=REV, cache_dir=CACHE)
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            BASE, revision=REV, cache_dir=CACHE, torch_dtype=torch.bfloat16, device_map=a.device)
        base.gradient_checkpointing_enable(); base.enable_input_require_grads()
        model = PeftModel.from_pretrained(base, str(init), is_trainable=True)
        params = [q for n, q in model.named_parameters() if "lora_" in n]
        log.info(f"trainable {sum(p.numel() for p in params)/1e6:.1f}M (continuing adapter {rel(init)})")
        opt = torch.optim.AdamW(params, lr=a.lr)

        @torch.no_grad()
        def monitor():
            model.eval(); tot = {"all": [0.0, 0], "replay": [0.0, 0]}
            act = arg = fin = 0; n_act = n_arg = n_fin = 0
            for e in mon[:160]:
                b = collate([e], proc, model.device, panel_root)
                l = float(model(**b).loss)
                tot["all"][0] += l; tot["all"][1] += 1
                if e["source"] == "replay_clean": tot["replay"][0] += l; tot["replay"][1] += 1
                pb = {k: v for k, v in b.items() if k != "labels"}
                from PIL import Image
                from v2.episode.protocol import SYSTEM
                imgs = [Image.open(panel_root(n)).convert("RGB") for n in e["panels"]]
                msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                        {"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": e["prompt"]}]}]
                t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = proc(text=[t], images=imgs or None, padding=True, return_tensors="pt").to(model.device)
                gen = model.generate(**inp, max_new_tokens=256, do_sample=False)
                pred = parse_action(proc.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0])
                tgt = parse_action(e["target"])
                if pred and tgt:
                    n_act += 1; act += pred.get("action") == tgt.get("action")
                    if tgt.get("action") == "TOOL_CALL":
                        n_arg += 1; arg += (pred.get("tool") == tgt.get("tool") and
                                            json.dumps(pred.get("args") or {}, sort_keys=True) == json.dumps(tgt.get("args") or {}, sort_keys=True))
                    else:
                        n_fin += 1; fin += str(pred.get("answer")).strip().lower() == str(tgt.get("answer")).strip().lower()
            model.train()
            return {"loss": round(tot["all"][0] / max(1, tot["all"][1]), 4),
                    "replay_loss": round(tot["replay"][0] / max(1, tot["replay"][1]), 4),
                    "action_acc": round(act / max(1, n_act), 3),
                    "tool_arg_acc": round(arg / max(1, n_arg), 3),
                    "final_answer_acc": round(fin / max(1, n_fin), 3)}

        hist, step, t0 = [], 0, time.time()
        m0 = monitor(); hist.append({"step": 0, **m0}); log.info(f"MON step 0 {m0}")
        best, best_step = m0["action_acc"] + m0["tool_arg_acc"] + m0["final_answer_acc"], 0
        model.save_pretrained(out / "step0000")
        model.train()
        for ep_i in range(a.epochs):
            for i in range(0, len(fit)):
                b = collate([fit[i]], proc, model.device, panel_root)
                loss = model(**b).loss / a.grad_accum; loss.backward()
                if (i + 1) % a.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
                    if step % 10 == 0:
                        log.info(f"ep {ep_i} step {step} loss {float(loss)*a.grad_accum:.4f} ({time.time()-t0:.0f}s)")
                    if step % a.eval_every == 0:
                        m = monitor(); hist.append({"step": step, **m}); log.info(f"MON step {step} {m}")
                        model.save_pretrained(out / f"step{step:04d}")
                        sc = m["action_acc"] + m["tool_arg_acc"] + m["final_answer_acc"]
                        if sc > best: best, best_step = sc, step; model.save_pretrained(out / "best")
                        (out / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
        m = monitor(); hist.append({"step": step, **m}); model.save_pretrained(out / "final")
        sc = m["action_acc"] + m["tool_arg_acc"] + m["final_answer_acc"]
        if sc > best: best, best_step = sc, step; model.save_pretrained(out / "best")
        (out / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
        cfg.update({"steps": step, "best_step": best_step, "best_monitor_score": best,
                    "adapter_sha": {f.name: sha(f) for f in (out / "best").glob("*.safetensors")}})
        (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        log.info(f"done arm {a.arm}: {step} steps | best monitor at step {best_step} -> {rel(out/'best')}")


if __name__ == "__main__":
    main()
