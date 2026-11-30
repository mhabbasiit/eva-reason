#!/usr/bin/env python
"""Evaluation runner for the matched controls and evidence interventions (local Qwen2.5-VL-3B, greedy).

    PYTHONPATH=src python -m v2.paper.rev_eval --mode direct     --tag qwen_rev_direct --adapter data/v2/checkpoints/eva-rev-direct-sft/best
    PYTHONPATH=src python -m v2.paper.rev_eval --mode direct     --tag qwen_rev_direct_blank --adapter data/v2/checkpoints/eva-rev-direct-sft/best --blank-image
    PYTHONPATH=src python -m v2.paper.rev_eval --mode required   --tag qwen_rev_required --adapter data/v2/checkpoints/eva-rev-required-sft/best
    PYTHONPATH=src python -m v2.paper.rev_eval --mode exhaustive --tag qwen_rev_exh --adapter data/v2/checkpoints/eva-rev-exhaustive-sft/best
    PYTHONPATH=src python -m v2.paper.rev_eval --mode noimg      --tag qwen_abl_raw_noimg
    PYTHONPATH=src python -m v2.paper.rev_eval --mode shuffle    --tag qwen_abl_raw_shuffle
    PYTHONPATH=src python -m v2.paper.rev_eval --mode toolon     --tag qwen_rev_holdout_cohort --adapter data/v2/checkpoints/eva-rev-holdout-cohort/best
    PYTHONPATH=src python -m v2.paper.rev_eval --mode toolon     --tag qwen_rev_recipe1 --adapter data/v2/checkpoints/eva-rev-recipe1-teacher/best
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time

from v2.data.items import read_jsonl
from v2.episode.env import DEFAULT_MAX_TURNS
from v2.episode.parser import FINAL, ParseError, parse
from v2.eval.canonical import canonicalize_closed, score_canonical
from v2.eval.frontier_baseline import OUT, _panel_path, frozen_split, score
from v2.paper.rev_common import (EVA_ADAPTER, EVA_TAG, SEED, SYSTEM_DIRECT, SYSTEM_EXHAUSTIVE, blank_panel,
                                 direct_user, exhaustive_evidence, exhaustive_user)
from v2.paper.rev_required import SYSTEM_REQUIRED, render as required_render, user_text as required_user
from v2.paper.tables import lenient_ok
from v2.paths import ITEMS, ROOT, rel
from v2.teacher.agent1 import run_episode
from v2.tools.executor import execute
from v2.util.logging import RunLogger

ONE_SHOT = {"direct", "exhaustive", "required"}
EPISODIC = {"toolon", "noimg"}


def generate(system: str, user: str, panels, device: str, adapter: str | None, prefix: str = "", max_new_tokens: int = 512):
    """Greedy generation with the shared loaded model."""
    import torch
    from PIL import Image
    from v2.util.qwen_backend import load
    model, proc = load(device, adapter)
    images = [Image.open(p).convert("RGB") for p in panels]
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": user}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
    inputs = proc(text=[text], images=images or None, padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return prefix + proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]


def final_turn(system, user, panels, device, adapter):
    """One model turn."""
    raw = generate(system, user, panels, device, adapter)
    p = parse(raw)
    if not isinstance(p, ParseError) and p.kind == FINAL:
        return raw, p.answer, False, "final_answer"
    thought = "" if isinstance(p, ParseError) else p.thought
    prefix = json.dumps({"thought": thought})[:-1] + ', "action": "FINAL", "answer": "'
    raw2 = generate(system, user, panels, device, adapter, prefix=prefix, max_new_tokens=128)
    p2 = parse(raw2)
    if not isinstance(p2, ParseError) and p2.kind == FINAL:
        return raw2, p2.answer, True, "final_answer_forced"
    return raw2, None, True, "no_final_after_forcing"


def pred_row(it, fr, tag, model_key, final, extra):
    resolved, rule = canonicalize_closed(final, it.answer_space)
    return {"item_id": it.item_id, "baseline": tag, "model": model_key, "cohort": it.cohort, "category": it.category,
            "question_type": it.question_type, "level": fr["depth"]["level"], "final_answer": final, "raw_final_answer": final,
            "canonical_final_answer": resolved, "canon_rule": rule, "gold_answer": it.gold_answer,
            "correct_raw": score(final, it.gold_answer, it.answer_space), "correct": score_canonical(final, it.gold_answer, it.answer_space),
            "correct_lenient": lenient_ok(final, it.gold_answer, it.answer_space), "scored_objectively": True, **extra}


def donor_for(it, tr, pool, rng):
    """A different subject of the same cohort for which every SUCCESSFUL bound call of the original trajectory also succeeds -- so the shuffled episode returns the same number of observations with the same schema."""
    ok_calls = [(t["tool"], t["args"]) for t in tr["turns"] if t["kind"] == "TOOL_CALL" and t.get("outcome") == "ok"]
    cands = [d for d in pool if d.subject_id != it.subject_id]
    rng.shuffle(cands)
    for d in cands:
        dd = swap_subject(it, d)
        if all(execute(dd, tool, args).ok for tool, args in ok_calls):
            return d
    return None


def swap_subject(it, donor):
    """The original item with ONLY the measurement store and the normative-table key replaced by the donor's."""
    dd = copy.copy(it)
    dd.measurements = dict(donor.measurements); dd.subject_id = donor.subject_id
    dd.available_measurements = list(donor.available_measurements); dd.missing_measurements = list(donor.missing_measurements)
    return dd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=sorted(ONE_SHOT | EPISODIC | {"shuffle"}), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA dir; default EVA_ADAPTER for toolon/noimg/shuffle")
    ap.add_argument("--split", default="test_public", choices=["val", "test_public"])
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--merge", action="store_true")
    ap.add_argument("--items", default=None, help="optional JSON {items:[...]} subset (e.g. the VAL dev subset)")
    ap.add_argument("--blank-image", action="store_true", help="replace every panel by the constant black sheet (any mode)")
    a = ap.parse_args()
    shard = tuple(int(x) for x in a.shard.split("/"))
    with RunLogger(f"rev_eval_{a.mode}_{a.tag}_{a.split}") as log:
        if a.merge:
            for kind in ("predictions", "trajectories"):
                base = OUT / f"{a.tag}_{a.split}_{kind}.jsonl"; rows = {}
                for f in [base] + sorted(OUT.glob(f"{a.tag}_{a.split}_{kind}.shard*.jsonl")):
                    if f.exists():
                        for l in f.open():
                            r = json.loads(l)
                            if r.get("backend_failed") and r["item_id"] in rows:
                                continue
                            rows[r["item_id"]] = r
                base.write_text("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)))
                log.info(f"merged {len(rows)} -> {rel(base)}")
            return
        adapter = a.adapter if a.adapter else (None if a.mode in ONE_SHOT else str(EVA_ADAPTER))
        if adapter == "none":
            adapter = None
        model_key = "Qwen/Qwen2.5-VL-3B-Instruct@66285546" + (f"+{rel(ROOT / adapter) if adapter else 'base'}") + f" [{a.mode}]"
        pairs, bad = frozen_split(a.split); assert not bad, bad[:3]
        pairs = [(it, fr) for it, fr in pairs if it.answer_space]
        if a.items:
            keep = set(json.loads(open(a.items).read())["items"]); pairs = [(it, fr) for it, fr in pairs if it.item_id in keep]
        traj_path = OUT / f"{a.tag}_{a.split}_trajectories.jsonl"; pred_path = OUT / f"{a.tag}_{a.split}_predictions.jsonl"
        done = set()
        if traj_path.exists():
            done = {json.loads(l)["item_id"] for l in traj_path.open() if not json.loads(l).get("backend_failed")}
        todo = [(it, fr) for it, fr in pairs if it.item_id not in done]
        if shard[1] > 1:
            todo = [x for i, x in enumerate(todo) if i % shard[1] == shard[0]]
            traj_path = traj_path.with_suffix(f".shard{shard[0]}.jsonl"); pred_path = pred_path.with_suffix(f".shard{shard[0]}.jsonl")
        log.info(f"{a.tag} [{a.mode}] {a.split}: {len(pairs)} closed items, {len(todo)} to run ({len(done)} done); adapter {adapter}")
        if a.mode == "shuffle":
            eva_tr = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{EVA_TAG}_{a.split}_trajectories.jsonl").open()}
            eva_pred = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{EVA_TAG}_{a.split}_predictions.jsonl").open()}
            by_cohort = {}
            for it, fr in pairs:
                by_cohort.setdefault(it.cohort, {})[it.subject_id] = it
        tf, pf = traj_path.open("a"), pred_path.open("a"); t0 = time.time()
        for n, (it, fr) in enumerate(todo, 1):
            panels = tuple(_panel_path(p) for p in fr["panels"])
            if a.blank_image:
                panels = tuple(blank_panel() for _ in panels)
            elif a.mode == "noimg":
                panels = ()
            t_start = time.time()
            if a.mode in ONE_SHOT:
                from v2.episode.env import Episode
                state = Episode(it).state.model_facing(); assert not state["history"]
                if a.mode == "direct":
                    system, user, ev = SYSTEM_DIRECT, direct_user(state), {}
                elif a.mode == "required":
                    blk, ev = required_render(it); system, user = SYSTEM_REQUIRED, required_user(it, blk)
                else:
                    blk, ev = exhaustive_evidence(it); system, user = SYSTEM_EXHAUSTIVE, exhaustive_user(state, blk)
                assert "Available tools" not in user and "REFERENCE (supervisor" not in user
                raw = generate(system, user, panels, a.device, adapter)
                p = parse(raw)
                final = p.answer if (not isinstance(p, ParseError) and p.kind == FINAL) else None
                stop = "final_answer" if final is not None else ("parse_error" if isinstance(p, ParseError) else "tool_call_without_tools")
                tr = {"item_id": it.item_id, "baseline": a.tag, "model": model_key, "system_prompt": system, "prompt": user, "panels": [p_.name for p_ in panels],
                      "raw_output": raw, "turns": [], "model_outputs": [raw], "final_answer": final, "stop_reason": stop, "backend_failed": False,
                      "evidence_stats": ev, "telemetry": {"model_calls": 1, "latency_s": round(time.time() - t_start, 3)}}
                pred = pred_row(it, fr, a.tag, model_key, final, {"n_turns": 1, "n_tool_calls": 0, "distinct_calls": 0, "stop_reason": stop,
                                                                   "backend_failed": False, "n_backend_errors": 0, "evidence_values_supplied": ev.get("n_values", 0)})
            elif a.mode in EPISODIC:
                from v2.router.semantic import RoutedEpisode
                from v2.util.qwen_backend import QwenBackend
                backend = QwenBackend(panels=panels, device=a.device, adapter=adapter)
                tr = run_episode(backend, it, max_turns=DEFAULT_MAX_TURNS, episode_cls=RoutedEpisode)
                tr["baseline"] = a.tag; tr["panels"] = [p_.name for p_ in panels]; tr["image_condition"] = a.mode
                s = tr["summary"]
                pred = pred_row(it, fr, a.tag, model_key, tr["final_answer"], {"n_turns": s["n_turns"], "n_tool_calls": s["n_tool_calls"], "distinct_calls": s["distinct_calls"],
                                                                                "stop_reason": s["stop_reason"], "backend_failed": tr["backend_failed"], "n_backend_errors": len(tr["backend_errors"])})
            else:
                from v2.episode.protocol import SYSTEM
                from v2.episode.trajectory import from_episode
                from v2.router.semantic import RoutedEpisode
                from v2.teacher.prompts import user_prompt
                extra = {}
                src = eva_tr[it.item_id]; rng = random.Random(f"{SEED}|{it.item_id}")
                donor = donor_for(it, src, list(by_cohort[it.cohort].values()), rng)
                if donor is None:
                    ep = RoutedEpisode(it, max_turns=DEFAULT_MAX_TURNS); scripted = []
                    extra = {"donor_subject_hash": None, "donor_found": False}
                else:
                    ep = RoutedEpisode(swap_subject(it, donor), max_turns=DEFAULT_MAX_TURNS); scripted = []
                    for o in src["model_outputs"]:
                        p = parse(o)
                        if not isinstance(p, ParseError) and p.kind == FINAL:
                            break
                        if ep.done:
                            break
                        ep.step(o); scripted.append(o)
                    extra = {"donor_subject_hash": donor.h, "donor_found": True, "original_correct": eva_pred[it.item_id]["correct"],
                             "original_final_answer": eva_pred[it.item_id]["final_answer"], "original_n_tool_calls": src["summary"]["n_tool_calls"]}
                if ep.done:
                    raw, final, forced, stop = "", None, False, f"episode_ended_before_model_turn:{ep.state.stop_reason}"
                else:
                    user = user_prompt(ep.state)
                    raw, final, forced, stop = final_turn(SYSTEM, user, panels, a.device, adapter)
                    if final is not None:
                        ep.step(raw)
                tr = from_episode(ep, generator=f"{a.tag}", prompts=[user] if not ep.state.stop_reason or final is not None or raw else [], system_prompt=SYSTEM).to_dict()
                tr.update({"item_id": it.item_id, "baseline": a.tag, "model": model_key, "panels": [p_.name for p_ in panels], "scripted_outputs": scripted,
                           "model_raw_output": raw, "forced_final": forced, "backend_failed": False, "backend_errors": [], "routing": ep.routing_events,
                           "telemetry": {"model_calls": 1 if raw else 0, "latency_s": round(time.time() - t_start, 3)}, **extra})
                s = tr["summary"]
                pred = pred_row(it, fr, a.tag, model_key, final, {"n_turns": s["n_turns"], "n_tool_calls": s["n_tool_calls"], "distinct_calls": s["distinct_calls"],
                                                                   "stop_reason": stop, "forced_final": forced, "backend_failed": False, "n_backend_errors": 0, **extra})
            tf.write(json.dumps(tr, default=str) + "\n"); tf.flush(); pf.write(json.dumps(pred, default=str) + "\n"); pf.flush()
            if n % 50 == 0:
                el = time.time() - t0; log.info(f"{a.tag} {n}/{len(todo)} in {el:.0f}s (eta {el/n*(len(todo)-n):.0f}s)")
        tf.close(); pf.close()
        log.info(f"done {a.tag} {a.split}: {len(todo)} items -> {rel(pred_path)}")


if __name__ == "__main__":
    main()
