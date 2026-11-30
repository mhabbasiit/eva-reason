#!/usr/bin/env python
"""Same-hardware inference timing.

    PYTHONPATH=src python -m v2.paper.local_timing run --method eva    --device cuda:0
    PYTHONPATH=src python -m v2.paper.local_timing run --method static --device cuda:0
    PYTHONPATH=src python -m v2.paper.local_timing run --method full   --device cuda:0
    PYTHONPATH=src python -m v2.paper.local_timing report
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics as st
import time

from v2.paper.rev_common import CKPT, EVA_ADAPTER, EVA_TAG, sha
from v2.paths import ROOT, rel

OUT = ROOT / "results/v2/paper/rev/local_timing"
METHODS = {"eva": ("EVA-Reason", EVA_ADAPTER, EVA_TAG), "static": ("Static Relevant-Evidence", CKPT / "eva-rev-required-sft/best", "qwen_rev_required"),
           "full": ("Full-Evidence", CKPT / "eva-rev-exhaustive-sft/best", "qwen_rev_exh")}
T = {"model_s": 0.0, "preproc_s": 0.0, "evidence_s": 0.0, "model_calls": 0, "tool_calls": 0, "new_tokens": 0, "input_tokens": 0}


def _sync():
    import torch
    torch.cuda.synchronize()


def instrument(device, adapter):
    """Wrap execute / processor / generate with timers."""
    import importlib
    import v2.tools.executor as EX
    from v2.util import qwen_backend as QB
    orig_exec = EX.execute

    def timed_exec(*a, **k):
        t = time.perf_counter(); r = orig_exec(*a, **k); T["evidence_s"] += time.perf_counter() - t; T["tool_calls"] += 1
        return r
    for m in ("v2.tools.executor", "v2.router.semantic", "v2.episode.env", "v2.paper.rev_required", "v2.paper.rev_common", "v2.paper.rev_eval"):
        mod = importlib.import_module(m)
        if getattr(mod, "execute", None) is orig_exec:
            mod.execute = timed_exec
    t0 = time.perf_counter(); model, proc = QB.load(device, str(adapter)); _sync(); load_s = time.perf_counter() - t0
    gen = model.generate

    def timed_gen(*a, **k):
        _sync(); t = time.perf_counter(); out = gen(*a, **k); _sync(); T["model_s"] += time.perf_counter() - t
        T["model_calls"] += 1; n_in = k["input_ids"].shape[1]; T["input_tokens"] += n_in; T["new_tokens"] += out.shape[1] - n_in
        return out
    model.generate = timed_gen
    pcls = type(proc); pcall = pcls.__call__

    class _Timed:
        def __init__(self, enc): self.enc = enc
        def to(self, dev):
            r = self.enc.to(dev); _sync(); T["preproc_s"] += time.perf_counter() - self.t; return r

    def timed_call(self, *a, **k):
        t = time.perf_counter(); enc = pcall(self, *a, **k)
        w = _Timed(enc); w.t = t
        return w
    pcls.__call__ = timed_call
    return load_s


def one_item(method, it, fr, device, adapter):
    from v2.episode.env import DEFAULT_MAX_TURNS, Episode
    from v2.episode.parser import FINAL, ParseError, parse
    from v2.eval.frontier_baseline import _panel_path
    panels = tuple(_panel_path(p) for p in fr["panels"])
    if method == "eva":
        from v2.router.semantic import RoutedEpisode
        from v2.teacher.agent1 import run_episode
        from v2.util.qwen_backend import QwenBackend
        tr = run_episode(QwenBackend(panels=panels, device=device, adapter=str(adapter)), it, max_turns=DEFAULT_MAX_TURNS, episode_cls=RoutedEpisode)
        return tr["final_answer"], {"values": None}
    import v2.paper.rev_eval as RE
    state = Episode(it).state.model_facing()
    if method == "static":
        blk, ev = RE.required_render(it); system, user = RE.SYSTEM_REQUIRED, RE.required_user(it, blk)
    else:
        blk, ev = RE.exhaustive_evidence(it); system, user = RE.SYSTEM_EXHAUSTIVE, RE.exhaustive_user(state, blk)
    p = parse(RE.generate(system, user, panels, device, str(adapter)))
    return (p.answer if (not isinstance(p, ParseError) and p.kind == FINAL) else None), ev


def run(method: str, device: str) -> None:
    import torch
    import transformers
    from v2.eval.canonical import score_canonical
    from v2.eval.frontier_baseline import OUT as BASE, frozen_split
    from v2.paper.oneshot import n_scalars  # noqa: F401  (same scalar counter as the paper; used in report)
    OUT.mkdir(parents=True, exist_ok=True)
    name, adapter, tag = METHODS[method]
    out_p = OUT / f"timing_{method}.jsonl"
    assert not out_p.exists(), f"{rel(out_p)} exists; one timing run per method"
    test = [(i, f) for i, f in frozen_split("test_public")[0] if i.answer_space and f["depth"]["level"].startswith("L3")]
    val = [(i, f) for i, f in frozen_split("val")[0] if i.answer_space and f["depth"]["level"].startswith("L3")][:3]
    assert len(test) == 225
    load_s = instrument(device, adapter)
    for it, fr in val:                                       # warm-up, discarded
        one_item(method, it, fr, device, adapter)
    frozen = {json.loads(l)["item_id"]: json.loads(l) for l in (BASE / f"{tag}_test_public_predictions.jsonl").open()}
    t_all = time.perf_counter()
    with out_p.open("w") as f:
        for it, fr in test:
            for k in T:
                T[k] = 0 if isinstance(T[k], int) else 0.0
            _sync(); t = time.perf_counter()
            final, ev = one_item(method, it, fr, device, adapter)
            _sync(); wall = time.perf_counter() - t
            row = {"item_id": it.item_id, "category": it.category, "final_answer": final,
                   "correct": bool(score_canonical(final, it.gold_answer, it.answer_space)),
                   "same_answer_as_frozen": str(final) == str(frozen[it.item_id].get("final_answer")),
                   "wall_s": wall, **{k: v for k, v in T.items()}, "other_s": wall - T["model_s"] - T["preproc_s"] - T["evidence_s"],
                   "values_supplied": ev.get("values") if method != "eva" else None}
            f.write(json.dumps(row) + "\n"); f.flush()
    total = time.perf_counter() - t_all
    cfg = {"method": name, "checkpoint": rel(adapter), "adapter_sha256": sha(adapter / "adapter_model.safetensors"), "n_items": len(test),
           "device": device, "gpu": torch.cuda.get_device_name(device), "driver_cuda": torch.version.cuda, "torch": torch.__version__,
           "transformers": transformers.__version__, "python": platform.python_version(), "host": platform.node(),
           "decoding": "greedy, max_new_tokens 512 (protocol default)", "warmup": "3 VAL L3 items, discarded",
           "model_load_s": round(load_s, 2), "total_runtime_s": round(total, 2), "gpu_exclusive": "run alone on this GPU; methods run sequentially"}
    (OUT / f"config_{method}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    print(json.dumps(cfg, indent=1))


def report() -> None:
    import numpy as np
    from v2.eval.frontier_baseline import OUT as BASE
    from v2.paper.oneshot import n_scalars
    res, md = {}, ["| Method | L3 acc | model calls / item | tool requests / item | values / item | model s (mean / median / p95) | evidence s (mean) | preproc s (mean) | other s (mean) | wall s (mean / median / p95) | total runtime (225 items) |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, (name, adapter, tag) in METHODS.items():
        rows = [json.loads(l) for l in (OUT / f"timing_{m}.jsonl").open()]
        cfg = json.loads((OUT / f"config_{m}.json").read_text())
        assert len(rows) == 225
        if m == "eva":
            tr = {json.loads(l)["item_id"]: json.loads(l) for l in (BASE / f"{tag}_test_public_trajectories.jsonl").open()}
            vals = []
            for r in rows:
                seen = {}
                for t in tr[r["item_id"]]["turns"]:
                    o = t.get("observation")
                    if t.get("kind") == "TOOL_CALL" and isinstance(o, dict) and "error" not in o and t.get("call") not in seen:
                        seen[t["call"]] = n_scalars(o)
                vals.append(sum(seen.values()))
            tools = [r["tool_calls"] for r in rows]
        else:
            vals = [r["values_supplied"] for r in rows]; tools = [0] * len(rows)
        q = lambda k: (float(np.mean([r[k] for r in rows])), float(np.median([r[k] for r in rows])), float(np.percentile([r[k] for r in rows], 95)))
        d = {"n": len(rows), "acc_pct": round(100 * sum(r["correct"] for r in rows) / len(rows), 1),
             "same_answer_as_frozen_pct": round(100 * sum(r["same_answer_as_frozen"] for r in rows) / len(rows), 1),
             "model_calls_per_item": round(st.mean(r["model_calls"] for r in rows), 2), "tool_requests_per_item": round(st.mean(tools), 2),
             "tool_layer_executions_per_item": round(st.mean(r["tool_calls"] for r in rows), 2),
             "values_per_item": round(st.mean(vals), 2) if all(v is not None for v in vals) else None,
             "input_tokens_per_item": round(st.mean(r["input_tokens"] for r in rows)), "new_tokens_per_item": round(st.mean(r["new_tokens"] for r in rows)),
             **{f"{k}_mean_median_p95": [round(x, 3) for x in q(k)] for k in ("model_s", "evidence_s", "preproc_s", "other_s", "wall_s")},
             "total_runtime_s": cfg["total_runtime_s"], "model_load_s": cfg["model_load_s"], "gpu": cfg["gpu"], "checkpoint": cfg["checkpoint"], "adapter_sha256": cfg["adapter_sha256"]}
        res[name] = d
        f3 = lambda k: "{} / {} / {}".format(*d[f"{k}_mean_median_p95"])
        md.append(f"| {name} | {d['acc_pct']} | {d['model_calls_per_item']} | {d['tool_requests_per_item']} | {d['values_per_item']} | {f3('model_s')} | {d['evidence_s_mean_median_p95'][0]} | {d['preproc_s_mean_median_p95'][0]} | {d['other_s_mean_median_p95'][0]} | {f3('wall_s')} | {d['total_runtime_s']} s |")
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n"); (OUT / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)); print(json.dumps({k: {x: v[x] for x in ("same_answer_as_frozen_pct", "tool_layer_executions_per_item", "input_tokens_per_item", "new_tokens_per_item", "model_load_s")} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--method", choices=sorted(METHODS)); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    run(a.method, a.device) if a.cmd == "run" else report()
