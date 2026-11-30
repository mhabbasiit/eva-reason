#!/usr/bin/env python
"""Inference-efficiency table from the FROZEN evaluation logs.

    PYTHONPATH=src python -m v2.paper.rev_inference_cost --recount-eva
    PYTHONPATH=src python -m v2.paper.rev_inference_cost            # telemetry only
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import statistics as st

from v2.eval.frontier_baseline import OUT, frozen_split
from v2.paper.rev_common import OUT_RES, sha
from v2.paths import ROOT, rel
from v2.util.logging import RunLogger

ARMS = [("EVA-Reason (Qwen2.5-VL-3B + LoRA, local L40S)", "qwen_abl_raw", "local"),
        ("Claude Sonnet 5", "claude_sonnet5", "api"), ("Gemini 2.5 Pro", "gemini", "api"),
        ("GPT-5.5", "gpt55", "api"), ("Claude Opus 5", "claude_opus5", "api")]
IN_KEYS = ("prompt_tokens", "promptTokenCount", "input_tokens")
OUT_KEYS = ("completion_tokens", "candidatesTokenCount", "output_tokens")
THINK_KEYS = ("thoughtsTokenCount",)
CACHE_KEYS = ("cache_read_input_tokens", "cachedContentTokenCount", "cache_creation_input_tokens")


def pick(u, keys):
    return sum(u[k] for k in keys if k in u)


def recount_eva(ids, T, log):
    """Exact token counts for the local arm, rebuilt from the stored prompts/outputs."""
    from PIL import Image
    from transformers import AutoProcessor
    from v2.sft_utils import BASE, CACHE, REV
    from v2.eval.frontier_baseline import _panel_path
    proc = AutoProcessor.from_pretrained(BASE, revision=REV, cache_dir=CACHE)
    out = {}
    for n, i in enumerate(ids):
        tr = T[i]
        panels = [_panel_path(p) for p in tr["panels"]]
        imgs = [Image.open(p).convert("RGB") for p in panels]
        tin = tout = 0
        for usr, gen in zip(tr["prompts"], tr["model_outputs"]):
            msgs = [{"role": "system", "content": [{"type": "text", "text": tr["system_prompt"]}]},
                    {"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": usr}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = proc(text=[text], images=imgs or None, padding=True, return_tensors="pt")
            tin += int(enc.input_ids.shape[1])
            tout += int(proc.tokenizer(gen, return_tensors="pt").input_ids.shape[1])
        out[i] = {"input_tokens": tin, "output_tokens": tout}
        if (n + 1) % 50 == 0:
            log.info(f"recount {n+1}/{len(ids)}")
    return out


def cell(ids, P, T, recon=None):
    calls, lat, tin, tout, think, cache, tools = [], [], [], [], [], [], []
    miss_usage = 0
    for i in ids:
        tr, pr = T[i], P[i]
        tel = tr.get("telemetry") or {}
        calls.append(tel.get("model_calls"))
        lat.append(tel.get("latency_s"))
        tools.append(pr.get("n_tool_calls", 0))
        u = tel.get("usage") or {}
        if recon is not None and i in recon:
            tin.append(recon[i]["input_tokens"]); tout.append(recon[i]["output_tokens"])
        elif u:
            tin.append(pick(u, IN_KEYS)); tout.append(pick(u, OUT_KEYS))
            think.append(pick(u, THINK_KEYS)); cache.append(pick(u, CACHE_KEYS))
        else:
            miss_usage += 1
    m = lambda v: round(st.mean(v), 1) if v else None
    return {"n_items": len(ids), "model_calls_per_item": m(calls), "tool_calls_per_item": m(tools),
            "latency_s_per_item": m(lat), "latency_s_median": round(st.median([x for x in lat if x is not None]), 1) if lat else None,
            "input_tokens_per_item": m(tin), "output_tokens_per_item": m(tout),
            "reasoning_tokens_per_item": m(think) if any(think) else None,
            "cached_or_cache_write_tokens_per_item": m(cache) if any(cache) else None,
            "episodes_without_token_usage": miss_usage,
            "total_input_tokens": sum(tin) if tin else None, "total_output_tokens": sum(tout) if tout else None,
            "total_latency_s": round(sum(x for x in lat if x is not None), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recount-eva", action="store_true"); ap.add_argument("--cells", default="L3,Overall")
    a = ap.parse_args()
    with RunLogger("rev_inference_cost") as log:
        pairs, bad = frozen_split("test_public"); assert not bad
        frz = {it.item_id: fr for it, fr in pairs}
        closed = sorted(it.item_id for it, _ in pairs if it.answer_space)
        l3 = [i for i in closed if frz[i]["depth"]["level"].startswith("L3")]
        cells = {"L3": l3, "Overall": closed}
        load = lambda p: {json.loads(l)["item_id"]: json.loads(l) for l in p.open()}
        out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "method": __doc__.strip(),
               "telemetry_semantics": {"model_calls": "API/forward calls the episode made (v2.teacher.agent1.run_episode)",
                                       "latency_s": "SUM of per-call backend latencies in the episode, not wall-clock",
                                       "usage": "verbatim provider usage; empty for the local arm"},
               "local_arm_hardware": "1x NVIDIA L40S, greedy decoding, generation serialised (v2.util.qwen_backend); "
                                     "the test_public run used two shards, one process per GPU, workers=1 (LOCAL arms are forced single-threaded)",
               "pricing": "NOT COMPUTED. No price list exists in this repository and none is assumed here.",
               "cells_n": {k: len(v) for k, v in cells.items()}, "arms": {}, "artifacts": {}}
        recon = None
        for name, tag, kind in ARMS:
            pp = OUT / f"{tag}_test_public_predictions.canon.jsonl"; tp = OUT / f"{tag}_test_public_trajectories.jsonl"
            if not tp.exists():
                log.info(f"[absent] {tag}"); continue
            P, T = load(pp), load(tp)
            r = None
            if kind == "local":
                if a.recount_eva:
                    r = recount_eva([i for i in closed if i in T], T, log)
                    (OUT_RES / "inference_tokens_eva.json").write_text(json.dumps(r, indent=1) + "\n")
                elif (OUT_RES / "inference_tokens_eva.json").exists():
                    r = json.loads((OUT_RES / "inference_tokens_eva.json").read_text())
            arm = {"tag": tag, "kind": kind, "token_source": ("provider usage" if kind == "api" else
                   ("reconstructed offline from the stored prompts/outputs" if r else "NOT LOGGED")), "cells": {}}
            for c, ids in cells.items():
                ids = [i for i in ids if i in T and i in P]
                arm["cells"][c] = cell(ids, P, T, r)
            out["arms"][name] = arm
            out["artifacts"][rel(tp)] = sha(tp)
        (OUT_RES / "inference_cost.json").write_text(json.dumps(out, indent=1) + "\n")

        md = ["# Inference efficiency from the frozen evaluation logs (no re-run)", "",
              "`latency` is the **sum of per-call backend latencies** of an episode, so client-side parallelism does not "
              "distort it; it is not wall-clock and not a throughput measurement. Token counts for the API arms are the "
              "providers' own `usage` fields. EVA-Reason logged no token counts (local backend); its numbers are "
              "reconstructed offline from the stored system prompt, user prompts, generations and panel, with the same "
              "processor and chat template, and include the vision tokens of the MRI panel. "
              "**No dollar figures**: this repository records no price list and none is assumed.", ""]
        for c in a.cells.split(","):
            md += [f"## {c} cell (n = {out['cells_n'][c]})", "",
                   "| Model | model calls / item | tool calls / item | input tok / item | output tok / item | reasoning tok / item | latency s / item (mean, median) |",
                   "|---|---:|---:|---:|---:|---:|---:|"]
            for name, arm in out["arms"].items():
                r = arm["cells"][c]
                md.append("| %s | %s | %s | %s | %s | %s | %s, %s |" % (name, r["model_calls_per_item"], r["tool_calls_per_item"],
                          "{:,}".format(int(r["input_tokens_per_item"])) if r["input_tokens_per_item"] else "—",
                          "{:,}".format(int(r["output_tokens_per_item"])) if r["output_tokens_per_item"] else "—",
                          "{:,}".format(int(r["reasoning_tokens_per_item"])) if r["reasoning_tokens_per_item"] else "—",
                          r["latency_s_per_item"], r["latency_s_median"]))
            md.append("")
        md += ["Token source per arm: " + "; ".join(f"{n} — {a2['token_source']}" for n, a2 in out["arms"].items()) + ".", "",
               "Local arm hardware: " + out["local_arm_hardware"] + ".", "",
               "Artifacts (sha256): " + ", ".join(f"`{k}` {v[:12]}" for k, v in out["artifacts"].items()), ""]
        (OUT_RES / "inference_cost.md").write_text("\n".join(md) + "\n"); log.info("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
