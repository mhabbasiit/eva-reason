#!/usr/bin/env python
"""Model backends, with a dry-run that never touches the network."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field


@dataclass
class Response:
    text: str
    ok: bool = True
    error: str | None = None
    http: int | None = None
    usage: dict | None = None
    latency_s: float | None = None
    dry_run: bool = False


class Backend:
    name = "abstract"
    is_live = False

    def complete(self, system: str, user: str, **kw) -> Response:
        raise NotImplementedError


class DryRunBackend(Backend):
    """Deterministic synthetic responses."""
    name = "dry-run"
    is_live = False

    def __init__(self, role: str = "teacher"):
        self.role = role
        self.calls = 0

    @staticmethod
    def _h(*parts: str) -> int:
        return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:12], 16)

    def complete(self, system: str, user: str, **kw) -> Response:
        self.calls += 1
        if self.role == "judge":
            return Response(text=self._judge(system, user), dry_run=True)
        return Response(text=self._teacher(user), dry_run=True)

    def _teacher(self, user: str) -> str:
        seed = self._h(user)
        n_done = user.count("\n  ") if "Evidence acquired so far:" in user else 0
        acquired = 0
        if "Evidence acquired so far: none" not in user:
            block = user.split("Evidence acquired so far:")[-1]
            acquired = sum(1 for L in block.splitlines() if L.strip()[:2].rstrip(".").isdigit())
        plan = [
            ("global_measure", {"measure": "intracranial_volume"}),
            ("laterality", {"structure": "Hippocampus"}),
            ("global_measure", {"measure": "total_ventricular_volume"}),
        ]
        variant = seed % 3
        plan = plan[variant:] + plan[:variant]
        if acquired >= 2 + (seed % 2):
            ans = self._answer(user, seed)
            return json.dumps({"thought": "the acquired evidence is sufficient to answer",
                               "action": "FINAL", "answer": ans})
        tool, args = plan[acquired % len(plan)]
        return json.dumps({"thought": f"acquiring {tool} to characterise the structure",
                           "action": "TOOL_CALL", "tool": tool, "args": args})

    @staticmethod
    def _answer(user: str, seed: int) -> str:
        if "Answer options:" in user:
            opts = [L.strip()[2:].strip() for L in
                    user.split("Answer options:")[1].split("\n\n")[0].splitlines()
                    if L.strip().startswith("- ")]
            if opts:
                return opts[seed % len(opts)]
        return "a synthetic dry-run answer"

    def _judge(self, system: str, user: str) -> str:
        from v2.judge.rubric import AXES
        seed = self._h(user)
        scores = {a: 1 + (self._h(user, a) % 5) for a in AXES}
        return json.dumps({
            "scores": scores,
            "rationales": {a: f"dry-run rationale for {a}" for a in AXES},
            "overall": round(sum(scores.values()) / len(scores), 2),
            "answer_correct": bool(seed % 2),
            "sft_eligible": bool(seed % 3),
            "summary": "dry-run judgement; carries no information"})


@dataclass
class VertexBackend(Backend):
    """Routes to v1's transport."""
    model_key: str
    name: str = ""
    is_live: bool = True
    timeout: int = 300
    calls: int = 0 
    errors: int = 0

    def __post_init__(self):
        self.name = self.name or self.model_key

    def complete(self, system: str, user: str, **kw) -> Response:
        from v2.legacy import transport
        t0 = time.time()
        self.calls += 1
        code, text, usage, err, lat = transport().call(
            self.model_key, system, user, timeout=self.timeout)
        if code != 200 or text is None:
            self.errors += 1
            return Response(text="", ok=False, error=err or f"HTTP {code}",
                            http=code, latency_s=lat)
        return Response(text=text, ok=True, http=code, usage=usage,
                        latency_s=lat or round(time.time() - t0, 2))


@dataclass
class VertexImageBackend(Backend):
    """Vertex, with the subject's MRI panel attached to EVERY turn."""
    model_key: str
    panels: tuple = ()
    name: str = ""
    is_live: bool = True
    timeout: int = 300
    calls: int = 0
    errors: int = 0

    def __post_init__(self):
        self.name = self.name or self.model_key

    def complete(self, system: str, user: str, **kw) -> Response:
        from v2.legacy import image_transport
        t0 = time.time()
        self.calls += 1
        if not self.panels:
            return VertexBackend(model_key=self.model_key,
                                 timeout=self.timeout).complete(system, user)
        code, text, usage, err, lat = image_transport().call_with_images(
            self.model_key, system, user, [str(p) for p in self.panels],
            timeout=self.timeout)
        if code != 200 or text is None:
            self.errors += 1
            return Response(text="", ok=False, error=err or f"HTTP {code}",
                            http=code, latency_s=lat)
        return Response(text=text, ok=True, http=code, usage=usage,
                        latency_s=lat or round(time.time() - t0, 2))


def make_backend(kind: str, model_key: str | None = None, role: str = "teacher") -> Backend:
    if kind == "dry-run":
        return DryRunBackend(role=role)
    if kind == "vertex":
        if not model_key:
            raise ValueError("vertex backend needs a model_key")
        return VertexBackend(model_key=model_key)
    raise ValueError(f"unknown backend {kind!r}")
