"""Shared SFT utilities."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

BASE = "Qwen/Qwen2.5-VL-3B-Instruct"; REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
CACHE = os.environ.get("HF_CACHE_DIR")  # None -> default Hugging Face cache
_J = re.compile(r"\{.*\}", re.S)
MAX_LEN = 4096


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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


def render(t: dict) -> str:
    """The action grammar the student emits."""
    if t["action"] == "FINAL":
        return json.dumps({"thought": t.get("thought", ""), "action": "FINAL",
                           "answer": t.get("answer")})
    return json.dumps({"thought": t.get("thought", ""), "action": "TOOL_CALL",
                       "tool": t.get("tool"), "args": t.get("args") or {}})
