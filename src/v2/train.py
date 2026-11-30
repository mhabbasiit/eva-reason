#!/usr/bin/env python
"""EVA-Reason SFT trainer.

    PYTHONPATH=src python -m v2.train --arm ABL_RAW --device cuda:0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time

from v2.sft_utils import BASE, CACHE, REV, collate, parse_action, sha
from v2.paths import ROOT, rel
from v2.util.logging import RunLogger

CKPT = ROOT / "data/v2/checkpoints"
SEED = 20260914
ARMS = {"ABL_RAW": "qwen-base"}
ARM_DATA = {"ABL_RAW": ROOT / "data/v2/ablation/raw.jsonl"}
OUT_NAME = {"ABL_RAW": "eva-reason-abl-raw"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=40)
    a = ap.parse_args()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from v2.eval.usability import PANEL_ROOTS

    def panel_root(name):
        stem = name.replace("_contactsheet.png", "")
        for r in PANEL_ROOTS:
            p = r / stem / name
            if p.exists():
                return p
        raise FileNotFoundError(name)

    data_path = ARM_DATA[a.arm]
    out = CKPT / OUT_NAME[a.arm]; out.mkdir(parents=True, exist_ok=True)
    with RunLogger(f"pilot_train_{a.arm}") as log:
        exs = [json.loads(l) for l in open(data_path)]
        data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
        rng = random.Random(SEED)
        ids = sorted({e["item_id"] for e in exs})
        held = {i for i in ids if int(hashlib.sha256(f"pilot-mon|{i}".encode()).hexdigest()[:8], 16) % 100 < 5}
        mon = [e for e in exs if e["item_id"] in held]; fit = [e for e in exs if e["item_id"] not in held]
        seen = set(); mon = [e for e in mon if not (e["prompt"] in seen or seen.add(e["prompt"]))]
        rng.shuffle(fit)
        init = "fresh LoRA on Qwen2.5-VL-3B-Instruct"
        cfg = {"arm": a.arm, "init": init, "init_sha": None,
               "data": rel(data_path), "data_sha": data_sha, "lr": a.lr, "epochs": a.epochs,
               "grad_accum": a.grad_accum, "seed": SEED, "n_fit": len(fit), "n_monitor": len(mon),
               "lora": {"r": 32, "alpha": 64, "dropout": 0.05, "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
               "monitor": "item-disjoint 5% of the pilot mixture; VAL never loaded",
               "test_public_used": False, "val_used": False}
        (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        log.info(f"arm {a.arm} init {init} | fit {len(fit)} | monitor {len(mon)} | "
                 f"targets {json.dumps({k: sum(1 for e in fit if e['target_kind']==k) for k in ('FINAL','TOOL_CALL')})}")

        torch.manual_seed(SEED)
        proc = AutoProcessor.from_pretrained(BASE, revision=REV, cache_dir=CACHE)
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            BASE, revision=REV, cache_dir=CACHE, torch_dtype=torch.bfloat16, device_map=a.device)
        base.gradient_checkpointing_enable(); base.enable_input_require_grads()
        model = get_peft_model(base, LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        params = [q for n, q in model.named_parameters() if "lora_" in n]
        log.info(f"trainable {sum(p.numel() for p in params)/1e6:.1f}M")
        opt = torch.optim.AdamW(params, lr=a.lr)

        @torch.no_grad()
        def monitor():
            model.eval(); tot = [0.0, 0]
            act = arg = fin = fws = nfa = 0; n_act = n_arg = n_fin = n_fws = n_nfa = 0
            from PIL import Image
            from v2.episode.protocol import SYSTEM
            for e in mon[:200]:
                b = collate([e], proc, model.device, panel_root)
                if int((b["labels"] != -100).sum()) == 0:
                    continue
                l = float(model(**b).loss)
                if l == l:                                   # finite only
                    tot[0] += l; tot[1] += 1
                imgs = [Image.open(panel_root(n)).convert("RGB") for n in e["panels"]]
                msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                        {"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": e["prompt"]}]}]
                t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = proc(text=[t], images=imgs or None, padding=True, return_tensors="pt").to(model.device)
                gen = model.generate(**inp, max_new_tokens=256, do_sample=False)
                pred = parse_action(proc.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0])
                tgt = parse_action(e["target"])
                if not tgt:
                    continue
                pa = pred.get("action") if pred else None
                n_act += 1; act += pa == tgt.get("action")
                if tgt.get("action") == "TOOL_CALL":
                    n_arg += 1; arg += bool(pred) and (pred.get("tool") == tgt.get("tool") and
                                                       json.dumps(pred.get("args") or {}, sort_keys=True) == json.dumps(tgt.get("args") or {}, sort_keys=True))
                else:
                    ok = bool(pred) and str(pred.get("answer")).strip().lower() == str(tgt.get("answer")).strip().lower()
                    n_fin += 1; fin += ok
                    if e.get("evidence") == "S=1" or e.get("cls") in ("P_final", "L3_final"):
                        n_fws += 1; fws += pa == "FINAL"
                    if e.get("cls") == "F1" or (e.get("cls") in ("P_final", "L3_final") and e.get("none_gold")):
                        n_nfa += 1; nfa += ok
            model.train()
            return {"loss": round(tot[0] / max(1, tot[1]), 4),
                    "action_acc": round(act / max(1, n_act), 3), "tool_arg_acc": round(arg / max(1, n_arg), 3),
                    "final_answer_acc": round(fin / max(1, n_fin), 3),
                    "final_when_sufficient": round(fws / max(1, n_fws), 3), "n_sufficient_final": n_fws,
                    "none_final_acc": round(nfa / max(1, n_nfa), 3), "n_none_final": n_nfa}

        score = lambda m: m["action_acc"] + m["tool_arg_acc"] + m["final_answer_acc"]
        hist, step, t0 = [], 0, time.time()
        skipped = 0
        m0 = monitor(); hist.append({"step": 0, **m0}); log.info(f"MON step 0 {m0}")
        best, best_step = score(m0), 0
        model.save_pretrained(out / "step0000"); model.save_pretrained(out / "best")
        model.train()
        for ep_i in range(a.epochs):
            for i in range(len(fit)):
                b = collate([fit[i]], proc, model.device, panel_root)
                if int((b["labels"] != -100).sum()) == 0:
                    skipped += 1; continue
                loss = model(**b).loss / a.grad_accum
                if not torch.isfinite(loss):
                    skipped += 1; continue             # never let a NaN reach the adapter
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
        log.info(f"skipped examples (no target tokens / non-finite loss): {skipped}")
        cfg.update({"steps": step, "best_step": best_step, "best_monitor_score": best, "skipped_examples": skipped,
                    "adapter_sha": {f.name: sha(f) for f in (out / "best").glob("*.safetensors")}})
        (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        log.info(f"done {a.arm}: {step} steps | best at step {best_step} -> {rel(out/'best')}")


if __name__ == "__main__":
    main()
