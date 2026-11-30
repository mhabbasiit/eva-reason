#!/usr/bin/env python
"""Local MedGemma-4B-IT backend (google/medgemma-4b-it, Gemma-3 architecture), frozen weights, no adapter."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

from v2.util.llm import Backend, Response

MODEL_ID = "google/medgemma-4b-it"
REVISION = "290cda5eeccb"
CACHE = os.environ.get("HF_CACHE_DIR")  # None -> default Hugging Face cache

_model = None
_proc = None
_lock = threading.Lock()


def load(device: str = "cuda:0"):
    global _model, _proc
    with _lock:
        if _model is None:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            _proc = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, cache_dir=CACHE)
            _model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, cache_dir=CACHE,
                                                                 torch_dtype=torch.bfloat16, device_map=device, attn_implementation="eager")
            _model.eval()
    return _model, _proc


@dataclass
class MedGemmaBackend(Backend):
    panels: tuple = ()
    name: str = "medgemma-4b-it"
    is_live: bool = True
    device: str = "cuda:0"
    max_new_tokens: int = 512
    calls: int = 0
    errors: int = 0

    def complete(self, system: str, user: str, **kw) -> Response:
        import torch
        model, proc = load(self.device)
        t0 = time.time(); self.calls += 1
        from PIL import Image
        images = [Image.open(p).convert("RGB") for p in self.panels]
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": user}]
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": content}]
        try:
            with _lock:
                inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                  return_dict=True, return_tensors="pt").to(model.device, dtype=torch.bfloat16)
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
                gen = out[:, inputs["input_ids"].shape[1]:]
                reply = proc.batch_decode(gen, skip_special_tokens=True)[0]
        except Exception as e:                                   # noqa: BLE001
            self.errors += 1
            return Response(text="", ok=False, error=repr(e)[:200], http=0, latency_s=round(time.time() - t0, 2))
        return Response(text=reply, ok=True, http=200, latency_s=round(time.time() - t0, 2),
                        usage={"input_tokens": int(inputs["input_ids"].shape[1]), "output_tokens": int(gen.shape[1])})
