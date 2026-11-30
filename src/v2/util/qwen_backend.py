#!/usr/bin/env python
"""Local Qwen2.5-VL backend -- the BASE checkpoint, before any EVA-Reason training."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field

from v2.util.llm import Backend, Response

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"     # the pin used across v1/v2
CACHE = os.environ.get("HF_CACHE_DIR")  # None -> default Hugging Face cache

_model = None
_proc = None
_lock = threading.Lock()


def load(device: str = "cuda:0", adapter: str | None = None):
    """Load once."""
    global _model, _proc
    with _lock:
        if _model is None:
            import torch
            from transformers import (AutoProcessor,
                                      Qwen2_5_VLForConditionalGeneration)
            _proc = AutoProcessor.from_pretrained(
                MODEL_ID, revision=REVISION, cache_dir=CACHE)
            _model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                MODEL_ID, revision=REVISION, cache_dir=CACHE,
                torch_dtype=torch.bfloat16, device_map=device)
            if adapter:
                from peft import PeftModel
                _model = PeftModel.from_pretrained(_model, adapter)
            _model.eval()
    return _model, _proc


@dataclass
class QwenBackend(Backend):
    """The frozen base checkpoint as an EVA-Reason agent."""
    panels: tuple = ()
    adapter: str | None = None
    name: str = "qwen2.5-vl-3b-base"
    is_live: bool = True
    device: str = "cuda:0"
    max_new_tokens: int = 512
    temperature: float = 0.0          # >0 turns on sampling
    calls: int = 0
    errors: int = 0

    def complete(self, system: str, user: str, **kw) -> Response:
        import torch
        model, proc = load(self.device, self.adapter)
        t0 = time.time()
        self.calls += 1
        from PIL import Image
        images = [Image.open(p).convert("RGB") for p in self.panels]
        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": user})
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": content}]
        try:
            with _lock:
                text = proc.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=True)
                inputs = proc(text=[text], images=images or None,
                              padding=True, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    gen_kw = dict(max_new_tokens=self.max_new_tokens)
                    if self.temperature and self.temperature > 0:
                        gen_kw.update(do_sample=True, temperature=self.temperature,
                                      top_p=0.95)
                    else:
                        gen_kw.update(do_sample=False)
                    out = model.generate(**inputs, **gen_kw)
                gen = out[:, inputs.input_ids.shape[1]:]
                reply = proc.batch_decode(gen, skip_special_tokens=True)[0]
        except Exception as e:                                   # noqa: BLE001
            self.errors += 1
            return Response(text="", ok=False, error=repr(e)[:200], http=0,
                            latency_s=round(time.time() - t0, 2))
        return Response(text=reply, ok=True, http=200,
                        latency_s=round(time.time() - t0, 2))
