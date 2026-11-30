#!/usr/bin/env python
"""ENTRY POINT -- SFT of the frozen Qwen base on selected teacher trajectories.

    PYTHONPATH=src python -m v2.sft.train --data <selected.jsonl> --epochs 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

from v2.data.items import read_jsonl
from v2.episode.env import Episode
from v2.episode.protocol import SYSTEM
from v2.paths import ITEMS, RESULTS, ROOT, rel
from v2.util.logging import RunLogger

OUT_ROOT = ROOT / "data" / "v2" / "checkpoints"
SEED = 20260909
BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
BASE_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
CACHE = os.environ.get("HF_CACHE_DIR")
SEALED = "test_private"
HELD_OUT = "test_public"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Example:
    item_id: str
    split: str
    turn: int
    system: str
    user: str
    target: str
    panels: tuple


def expand(traj: dict, item, panels) -> list[Example]:
    """Replay the trajectory to recover the exact prompt state at each turn."""
    ex, ep = [], Episode(item, max_turns=len(traj["model_outputs"]) + 2)
    for i, out in enumerate(traj["model_outputs"]):
        ex.append(Example(item.item_id, item.benchmark_split, i, SYSTEM,
                          ep.state.user_text(), out, panels))
        if ep.done:
            break
        ep.step(out)
    return ex


def build(data_path: Path, log) -> tuple[list, list]:
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    from v2.data.grounding import concepts_in
    from v2.eval.usability import panels_for
    frozen = json.loads(
        (ROOT / "manifests" / "v2" / "eva_reason_v2_keep_frozen.json").read_text())
    split_of = {r["item_id"]: r["split"] for r in frozen["items"]}

    train, val, skipped, rows = [], [], 0, []
    hold_frac = 0.05
    for line in data_path.open():
        tr = json.loads(line)
        it = items.get(tr["item_id"])
        if it is None or tr["item_id"] not in split_of:
            skipped += 1
            continue
        sp = split_of[tr["item_id"]]
        if sp in (SEALED, HELD_OUT):
            raise SystemExit(f"ABORT: {sp} item {tr['item_id']} reached the SFT set")
        panels = tuple(panels_for(it, concepts_in(it)))
        if sp != "train":
            raise SystemExit(f"ABORT: non-train item {tr['item_id']} ({sp}) in the "
                             f"supervision set")
        rows.append((tr, it, panels))

    items_seen = sorted({r[1].item_id for r in rows})
    held = {i for i in items_seen
            if int(hashlib.sha256(f"sft-holdout|{i}".encode()).hexdigest()[:8], 16)
            % 100 < hold_frac * 100}
    for tr, it, panels in rows:
        (val if it.item_id in held else train).extend(expand(tr, it, panels))
    log.info(f"examples: fit {len(train)} | held-out-train monitor {len(val)} "
             f"| skipped {skipped}")
    log.info(f"monitor set is HELD-OUT TRAIN, not val: {len(held)} items")
    if not val:
        raise SystemExit("ABORT: empty monitoring set -- loss would be meaningless")
    fit_items = {e.item_id for e in train}
    assert not (fit_items & {e.item_id for e in val}), "monitor items leaked into fitting"
    return train, val


def collate(batch, proc, device):
    import torch
    from PIL import Image
    texts, images = [], []
    for e in batch:
        imgs = [Image.open(p).convert("RGB") for p in e.panels]
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": e.user}]
        msgs = [{"role": "system", "content": [{"type": "text", "text": e.system}]},
                {"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": e.target}]}]
        texts.append(proc.apply_chat_template(msgs, tokenize=False))
        images.append(imgs)
    flat = [im for ims in images for im in ims]
    enc = proc(text=texts, images=flat or None, padding=True, truncation=True,
               max_length=2560, return_tensors="pt")
    labels = enc.input_ids.clone()
    labels[enc.attention_mask == 0] = -100
    head = proc.tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    for r in range(labels.size(0)):
        ids = enc.input_ids[r].tolist()
        cut = 0
        for i in range(len(ids) - len(head), -1, -1):
            if ids[i:i + len(head)] == head:
                cut = i + len(head)
                break
        labels[r, :cut] = -100
    enc["labels"] = labels
    return {k: v.to(device) for k, v in enc.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="sft1")
    ap.add_argument("--max-steps", type=int, default=0)
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    out = OUT_ROOT / f"eva-reason-sft-{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    with RunLogger(f"sft_{a.tag}") as log:
        data_path = Path(a.data)
        train, val = build(data_path, log)
        random.Random(SEED).shuffle(train)
        if not train:
            raise SystemExit("no training examples")

        cfg = {"base_model": BASE_MODEL, "base_revision": BASE_REVISION,
               "seed": SEED, "epochs": a.epochs, "batch_size": a.batch_size,
               "grad_accum": a.grad_accum, "lr": a.lr, "lora_r": a.lora_r,
               "data": rel(data_path), "data_sha256": sha_file(data_path),
               "n_train_examples": len(train), "n_monitor_examples": len(val),
               "n_train_items": len({e.item_id for e in train}),
               "n_monitor_items": len({e.item_id for e in val}),
               "monitor_set": "held-out TRAIN (5%), item-disjoint from the fitting set",
               "val_split_used_for_training_or_loss": False,
               "test_public_used": False, "test_private_used": False,
               "loss": "assistant tokens only"}
        (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        log.info(json.dumps({k: cfg[k] for k in (
            "n_train_examples", "n_monitor_examples", "n_train_items",
            "n_monitor_items")}))

        torch.manual_seed(SEED)
        proc = AutoProcessor.from_pretrained(BASE_MODEL, revision=BASE_REVISION,
                                             cache_dir=CACHE)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            BASE_MODEL, revision=BASE_REVISION, cache_dir=CACHE,
            torch_dtype=torch.bfloat16, device_map=a.device)
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=a.lora_r, lora_alpha=a.lora_r * 2, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        tr_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info(f"trainable params {tr_params/1e6:.1f}M")
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=a.lr)

        def evaluate() -> float:
            model.eval()
            tot, n = 0.0, 0
            with torch.no_grad():
                for i in range(0, min(len(val), 128), a.batch_size):
                    b = collate(val[i:i + a.batch_size], proc, model.device)
                    tot += float(model(**b).loss); n += 1
            model.train()
            return tot / max(1, n)

        best, hist, step = float("inf"), [], 0
        ckpt_path = out / "best"
        t0 = time.time()
        model.train()
        for ep_i in range(a.epochs):
            for i in range(0, len(train), a.batch_size):
                b = collate(train[i:i + a.batch_size], proc, model.device)
                loss = model(**b).loss / a.grad_accum
                loss.backward()
                if (i // a.batch_size + 1) % a.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step(); opt.zero_grad(); step += 1
                    if step % 10 == 0:
                        log.info(f"epoch {ep_i} step {step} "
                                 f"loss {float(loss)*a.grad_accum:.4f} "
                                 f"({time.time()-t0:.0f}s)")
                    if step % a.eval_every == 0:
                        vl = evaluate()
                        hist.append({"step": step, "val_loss": round(vl, 5),
                                     "train_loss": round(float(loss) * a.grad_accum, 5)})
                        log.info(f"MONITOR(held-out train) step {step} loss {vl:.4f} "
                                 f"(best {best:.4f})")
                        if vl < best:
                            best = vl
                            model.save_pretrained(ckpt_path)
                            (out / "best_meta.json").write_text(json.dumps(
                                {"step": step, "monitor_loss": vl,
                                 "monitor_set": "held-out TRAIN items",
                                 "final_selection": "VAL agent rollout, run separately",
                                 "val_used_for_gradients": False}, indent=1) + "\n")
                        (out / "history.json").write_text(
                            json.dumps(hist, indent=1) + "\n")
                    if a.max_steps and step >= a.max_steps:
                        break
            if a.max_steps and step >= a.max_steps:
                break
        if not hist:
            vl = evaluate(); best = vl
            model.save_pretrained(ckpt_path)
            hist.append({"step": step, "val_loss": round(vl, 5)})
        (out / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
        cfg["best_val_loss"] = best
        cfg["steps"] = step
        cfg["adapter_sha256"] = {f.name: sha_file(f)
                                 for f in sorted(ckpt_path.glob("*")) if f.is_file()}
        (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        log.info(f"best val loss {best:.4f} at step {step} -> {rel(ckpt_path)}")


if __name__ == "__main__":
    main()
