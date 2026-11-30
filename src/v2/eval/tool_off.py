#!/usr/bin/env python
"""Tool-OFF (direct-answer) arm for the frontier comparison -- paper question.

    PYTHONPATH=src python -m v2.eval.tool_off --model claude --workers 4      # LIVE, one call / item
    PYTHONPATH=src python -m v2.eval.tool_off --report
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import statistics as st
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from v2.data.items import read_jsonl
from v2.episode.env import Episode
from v2.episode.parser import FINAL, ParseError, parse
from v2.eval.canonical import canonicalize_closed, score_canonical
from v2.eval.frontier_baseline import MODELS, _panel_path, frozen_split, score
from v2.paper.tables import boot, lenient_ok, mcnemar
from v2.paths import ITEMS, RESULTS, rel
from v2.teacher.agent1 import MAX_BACKEND_RETRIES, RETRY_BACKOFF_S
from v2.util.llm import VertexImageBackend
from v2.util.logging import RunLogger

OUT = RESULTS / "baselines"
ARM = [("Claude Sonnet 4.6", "claude"), ("GPT-5.5 (gateway)", "gpt55"), ("MedGemma-4B-IT (local, open-weight medical VLM)", "medgemma_4b"), ("Claude Sonnet 5 (gateway)", "claude_sonnet5"), ("Claude Opus 5 (gateway)", "claude_opus5"),
       ("Gemini 2.5 Pro", "gemini"), ("Gemini 2.5 Flash", "gemini_flash"), ("GPT-4o (gateway)", "gpt4o"),
       ("Llama-4 Maverick (open-weight)", "llama4_maverick")]

SYSTEM_DIRECT = """You are an expert neuroimaging analyst answering one question about one subject's brain MRI.

Answer directly from the MRI panel(s) and the question. No measurement tools are available in this setting.

Respond with a single valid JSON object and nothing else:
  {"thought": "<how the image supports this conclusion>", "action": "FINAL", "answer": "<your answer>"}

Guidance:
- For a question with answer options, "answer" must be exactly one of the listed options, verbatim.
- Do not write any text outside the JSON object."""


def direct_user(state: dict) -> str:
    """The Tool-ON user turn (v2.episode.protocol.render_user) minus the tool schema, the evidence history and the turn counter."""
    p = [f"Question: {state['question']}"]
    if state.get("answer_space"):
        p.append("Answer options:\n" + "\n".join(f"  - {o}" for o in state["answer_space"]))
    else:
        p.append("This is an open-ended question; answer in your own words.")
    ctx = [f"cohort: {state['cohort']}"]
    if state.get("disclosed_age"):
        ctx.append(f"age: {state['disclosed_age']}")
    block = "Subject context:\n" + "\n".join(f"  - {c}" for c in ctx)
    if state.get("age_caveat"):
        block += "\n" + state["age_caveat"]
    p.append(block)
    p.append("Give your final answer from the MRI panel(s). Return the single JSON object now.")
    return "\n\n".join(p)


SPLIT = "val"
DEVICE, SHARD = "cuda:0", (0, 1)   # local models only
REF_TAG = {"val": ("EVA-Reason", "qwen_abl_raw"), "test_public": ("EVA-Reason", "qwen_abl_raw")}


def closed_val():
    pairs, bad = frozen_split(SPLIT)
    assert not bad, f"frozen {SPLIT} mismatch"
    return [(it, fr) for it, fr in pairs if it.answer_space]


def run(tag: str, workers: int, log):
    model_key = MODELS[tag]
    pairs = closed_val()
    traj_path = OUT / f"{tag}_tooloff_{SPLIT}_trajectories.jsonl"; pred_path = OUT / f"{tag}_tooloff_{SPLIT}_predictions.jsonl"
    done = set()
    if traj_path.exists():
        done = {json.loads(l)["item_id"] for l in traj_path.open() if not json.loads(l).get("backend_failed")}
    todo = [(it, fr) for it, fr in pairs if it.item_id not in done]
    if SHARD[1] > 1:
        todo = [x for i, x in enumerate(todo) if i % SHARD[1] == SHARD[0]]
        traj_path = traj_path.with_suffix(f".shard{SHARD[0]}.jsonl"); pred_path = pred_path.with_suffix(f".shard{SHARD[0]}.jsonl")
    log.info(f"{tag} tool-OFF: {len(pairs)} closed {SPLIT} items, {len(todo)} to run ({len(done)} done) with {model_key}")
    lock = threading.Lock(); tf, pf = traj_path.open("a"), pred_path.open("a"); t0, n = time.time(), 0

    def one(pair):
        it, fr = pair
        panels = tuple(_panel_path(p) for p in fr["panels"])
        if tag == "medgemma_4b":
            from v2.util.medgemma_backend import MedGemmaBackend
            backend = MedGemmaBackend(panels=panels, device=DEVICE)
        else:
            backend = VertexImageBackend(model_key=model_key, panels=panels)
        state = Episode(it).state.model_facing()
        assert "history" in state and not state["history"]
        usr = direct_user(state)
        assert "REFERENCE (supervisor" not in usr and "Available tools" not in usr
        resp, errors = None, []
        for attempt in range(MAX_BACKEND_RETRIES):
            resp = backend.complete(SYSTEM_DIRECT, usr)
            if resp.ok:
                break
            errors.append({"attempt": attempt + 1, "error": resp.error, "http": resp.http})
            if attempt < MAX_BACKEND_RETRIES - 1:
                time.sleep(RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)])
        failed = resp is None or not resp.ok
        raw = "" if failed else resp.text
        final, stop = None, "backend_failure" if failed else "no_final"
        if not failed:
            parsed = parse(raw)
            if isinstance(parsed, ParseError):
                stop = "parse_error"
            elif parsed.kind == FINAL:
                final, stop = parsed.answer, "final_answer"
            else:
                stop = "tool_call_without_tools"
        resolved, rule = canonicalize_closed(final, it.answer_space)
        tr = {"item_id": it.item_id, "baseline": f"{tag}_tooloff", "model": model_key, "system_prompt": SYSTEM_DIRECT,
              "prompt": usr, "panels": [p.name for p in panels], "raw_output": raw, "stop_reason": stop,
              "backend_errors": errors, "backend_failed": failed,
              "telemetry": {"model_calls": 0 if failed else 1, "latency_s": round(float(getattr(resp, "latency_s", 0) or 0), 3),
                            "usage": dict(getattr(resp, "usage", None) or {})}}
        pred = {"item_id": it.item_id, "baseline": f"{tag}_tooloff", "model": model_key, "cohort": it.cohort,
                "category": it.category, "question_type": it.question_type, "level": fr["depth"]["level"],
                "final_answer": final, "raw_final_answer": final, "canonical_final_answer": resolved, "canon_rule": rule,
                "gold_answer": it.gold_answer, "correct_raw": score(final, it.gold_answer, it.answer_space),
                "correct": score_canonical(final, it.gold_answer, it.answer_space),
                "correct_lenient": lenient_ok(final, it.gold_answer, it.answer_space),
                "scored_objectively": True, "n_turns": 1, "n_tool_calls": 0, "stop_reason": stop, "backend_failed": failed,
                "n_backend_errors": len(errors)}
        return tr, pred

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tr, pred in ex.map(one, todo):
            with lock:
                tf.write(json.dumps(tr, default=str) + "\n"); tf.flush(); pf.write(json.dumps(pred, default=str) + "\n"); pf.flush(); n += 1
                if n % 100 == 0:
                    el = time.time() - t0; log.info(f"{tag} tool-OFF {n}/{len(todo)} in {el:.0f}s (eta {el/n*(len(todo)-n):.0f}s)")
    tf.close(); pf.close()


def _load(path):
    rows = {}
    for l in path.open():
        r = json.loads(l); rows[r["item_id"]] = r         # last write wins (resumed rows)
    return rows


def report(log):
    from naturalqa.h1_models import REGISTRY
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    pairs = closed_val(); prim = sorted(it.item_id for it, _ in pairs); lvl = {it.item_id: fr["depth"]["level"][:2] for it, fr in pairs}
    cat = {i: items[i].category for i in prim}
    cells = {"Overall": prim, "L1": [i for i in prim if lvl[i] == "L1"], "L2": [i for i in prim if lvl[i] == "L2"], "L3": [i for i in prim if lvl[i] == "L3"],
             "Anatomy-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Anatomy"], "Reasoning-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Reasoning"],
             "Presence-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Presence"],
             "None-gold L3": [i for i in prim if lvl[i] == "L3" and str(items[i].gold_answer).strip().lower().startswith("none")]}
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "split": f"{SPLIT} (frozen), closed primary items", "n_items": len(prim),
           "n_split_items": len(frozen_split(SPLIT)[0]), "primary_item_ids_sha256": hashlib.sha256("\n".join(prim).encode()).hexdigest(),
           "cells": {k: len(v) for k, v in cells.items()}, "protocol": {
               "tool_on": "existing frontier run: adaptive tool loop through the semantic router, DEFAULT_MAX_TURNS, canonical strict scoring",
               "tool_off": "one model call per item; same panels / question / options / subject context; no tool schema, no tool execution; "
                           "system prompt SYSTEM_DIRECT (see src/v2/eval/tool_off.py); decoding = the model's registry entry, identical to Tool-ON",
               "scoring_primary": "canonical strict exact match (v2.eval.canonical)", "scoring_secondary": "uniform option-prefix leniency (v2.paper.tables.lenient_ok), all models",
               "excluded": "none" if SPLIT == "test_public" else "GPT-5 family (per request)"}, "models": {}}
    md = [f"# Tool access ablation — frontier multimodal models, frozen {SPLIT.upper()} closed subset (N = {len(prim)} of {out['n_split_items']} items; L3 = {len(cells['L3'])}; item-id sha256 {out['primary_item_ids_sha256'][:16]})", "",
          "Tool ON = the existing frontier run (adaptive measurement tools via the router). Tool OFF = the same model, same panels, same question/options/subject context, "
          "ONE call, no tools. Primary scoring: canonical strict exact match. Paired differences are Tool ON − Tool OFF on identical items (bootstrap 95% CI, exact McNemar).", "",
          "| Model | N | Overall ON / OFF | L1 ON / OFF | L2 ON / OFF | **L3 ON / OFF** | Anatomy-L3 | Reasoning-L3 | Presence-L3 | None-gold L3 | Δ L3 (ON − OFF, pp) [95% CI], McNemar p | Δ Overall (pp), p | Answer rate ON / OFF |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|"]
    sec = ["| Model | Overall ON / OFF (lenient) | L3 ON / OFF (lenient) | Δ L3 lenient (pp), p | OFF strict→lenient change (items) |", "|---|---:|---:|---|---:|"]
    tel = ["| Model | model id | decoding (registry) | ON calls / L3 item | ON latency / L3 item | ON tokens (L3) | OFF latency / L3 item | OFF tokens (L3) | OFF no-answer (parse / tool-call / backend) |", "|---|---|---|---:|---:|---:|---:|---:|---|"]
    hashes = {}
    for name, tag in ARM:
        on_p = OUT / f"{tag}_{SPLIT}_predictions.canon.jsonl"; off_p = OUT / f"{tag}_tooloff_{SPLIT}_predictions.jsonl"
        if not on_p.exists() or not off_p.exists():
            log.info(f"[absent] {tag}"); continue
        ON, OFF = _load(on_p), _load(off_p)
        OFF = {i: r for i, r in OFF.items() if not r.get("backend_failed")}      # failed calls are re-run, never scored
        have = [i for i in prim if i in ON and i in OFF]
        if not have:
            log.info(f"[no usable Tool-OFF rows yet] {tag}"); continue
        if len(have) < len(prim):
            log.info(f"{tag}: {len(prim) - len(have)} items missing in one arm (partial run)")
        c_on = {i: int(bool(ON[i]["correct"])) for i in have}; c_off = {i: int(bool(OFF[i]["correct"])) for i in have}
        l_on = {i: int(lenient_ok(ON[i]["final_answer"], ON[i]["gold_answer"], items[i].answer_space)) for i in have}
        l_off = {i: int(lenient_ok(OFF[i]["final_answer"], OFF[i]["gold_answer"], items[i].answer_space)) for i in have}
        reg = REGISTRY.get(MODELS[tag], {"model_id": MODELS[tag], "provider": "local (one GPU)", "decoding": "greedy (HF, do_sample=False, max_new_tokens 512)"})
        r = {"tag": tag, "model_id": reg["model_id"], "provider": reg["provider"], "decoding": reg["decoding"], "n_paired": len(have),
             "paired_item_ids_sha256": hashlib.sha256("\n".join(have).encode()).hexdigest(),
             "paired_ids_equal_primary_set": have == prim,
             "tool_on_n_predictions": len(ON), "tool_off_n_predictions": len(OFF),
             "tool_off_backend_failed": sum(1 for i in have if OFF[i].get("backend_failed")), "cells": {}, "lenient": {}}
        for c, ids in cells.items():
            ids = [i for i in ids if i in ON and i in OFF]
            if not ids:
                continue
            a = 100 * sum(c_on[i] for i in ids) / len(ids); b = 100 * sum(c_off[i] for i in ids) / len(ids)
            bb = sum(1 for i in ids if c_on[i] and not c_off[i]); cc = sum(1 for i in ids if c_off[i] and not c_on[i])
            lo, hi = boot(ids, c_on, c_off)
            r["cells"][c] = {"n": len(ids), "tool_on": round(a, 1), "tool_off": round(b, 1), "delta_on_minus_off_pp": round(a - b, 1),
                             "ci95": [round(lo, 1), round(hi, 1)], "mcnemar_p": round(mcnemar(bb, cc), 4), "on_only": bb, "off_only": cc}
            la = 100 * sum(l_on[i] for i in ids) / len(ids); lb = 100 * sum(l_off[i] for i in ids) / len(ids)
            lbb = sum(1 for i in ids if l_on[i] and not l_off[i]); lcc = sum(1 for i in ids if l_off[i] and not l_on[i])
            r["lenient"][c] = {"n": len(ids), "tool_on": round(la, 1), "tool_off": round(lb, 1), "delta_pp": round(la - lb, 1), "mcnemar_p": round(mcnemar(lbb, lcc), 4)}
        def tele(traj_path, ids):
            if not traj_path.exists():
                return {}
            T = _load(traj_path); rows = [T[i] for i in ids if i in T and T[i].get("telemetry")]
            if not rows:
                return {}
            tok = sum(sum(v for k, v in x["telemetry"].get("usage", {}).items() if isinstance(v, (int, float)) and "total" in k.lower()) for x in rows)
            if tok == 0:
                tok = sum(sum(v for k, v in x["telemetry"].get("usage", {}).items() if isinstance(v, (int, float))) for x in rows)
            return {"n": len(rows), "calls": round(st.mean(x["telemetry"]["model_calls"] for x in rows), 2),
                    "latency_s": round(st.mean(x["telemetry"]["latency_s"] for x in rows), 1), "tokens_total": int(tok)}
        l3 = [i for i in cells["L3"] if i in ON and i in OFF]
        r["telemetry"] = {"tool_on_L3": tele(OUT / f"{tag}_{SPLIT}_trajectories.jsonl", l3), "tool_off_L3": tele(OUT / f"{tag}_tooloff_{SPLIT}_trajectories.jsonl", l3)}
        r["tool_off_stop_reasons"] = dict(__import__("collections").Counter(OFF[i]["stop_reason"] for i in have))
        r["tool_off_answer_rate"] = round(100 * sum(1 for i in have if OFF[i]["final_answer"] is not None) / len(have), 1)
        r["tool_on_answer_rate"] = round(100 * sum(1 for i in have if ON[i]["final_answer"] is not None) / len(have), 1)
        for p in (on_p, off_p, OUT / f"{tag}_tooloff_{SPLIT}_trajectories.jsonl"):
            if p.exists():
                hashes[rel(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        out["models"][name] = r
        C = r["cells"]; f = lambda c: "%.1f / %.1f" % (C[c]["tool_on"], C[c]["tool_off"]) if c in C else "—"
        d3, d0 = C["L3"], C["Overall"]
        md.append("| %s | %d | %s | %s | %s | **%s** | %s | %s | %s | %s | %+.1f [%+.1f, %+.1f], p=%.3f | %+.1f, p=%.3f | %.1f / %.1f |" % (
            name, len(have), f("Overall"), f("L1"), f("L2"), f("L3"), f("Anatomy-L3"), f("Reasoning-L3"), f("Presence-L3"), f("None-gold L3"),
            d3["delta_on_minus_off_pp"], d3["ci95"][0], d3["ci95"][1], d3["mcnemar_p"], d0["delta_on_minus_off_pp"], d0["mcnemar_p"], r["tool_on_answer_rate"], r["tool_off_answer_rate"]))
        L = r["lenient"]; chg = sum(1 for i in have if l_off[i] != c_off[i])
        sec.append("| %s | %.1f / %.1f | %.1f / %.1f | %+.1f, p=%.3f | %d |" % (name, L["Overall"]["tool_on"], L["Overall"]["tool_off"], L["L3"]["tool_on"], L["L3"]["tool_off"], L["L3"]["delta_pp"], L["L3"]["mcnemar_p"], chg))
        ton, toff = r["telemetry"]["tool_on_L3"], r["telemetry"]["tool_off_L3"]; sr = r["tool_off_stop_reasons"]
        tel.append("| %s | `%s` | `%s` | %s | %s | %s | %s | %s | %d / %d / %d |" % (
            name, r["model_id"], json.dumps(r["decoding"]), ton.get("calls", "—"), ("%.1f s" % ton["latency_s"]) if ton else "—", ton.get("tokens_total", "—"),
            ("%.1f s" % toff["latency_s"]) if toff else "—", toff.get("tokens_total", "—"), sr.get("parse_error", 0), sr.get("tool_call_without_tools", 0), sr.get("backend_failure", 0)))
    out["artifact_sha256"] = hashes
    ref_name, ref_tag = REF_TAG[SPLIT]; ev = OUT / f"{ref_tag}_{SPLIT}_predictions.canon.jsonl"
    if ev.exists():
        E = _load(ev); e3 = [i for i in cells["L3"] if i in E]
        ref = "Reference (same items, Tool ON only; the local 3B model is trained for the tool loop): %s overall %.1f, L3 %.1f." % (ref_name,
            100 * sum(bool(E[i]["correct"]) for i in prim if i in E) / len(prim), 100 * sum(bool(E[i]["correct"]) for i in e3) / len(e3))
        out["reference_eva_reason"] = ref; md += ["", ref]
    md += ["", "Secondary sensitivity analysis — UNIFORM option-prefix leniency (an answer that begins with exactly one option verbatim is graded on that option; applied to every model in both arms). "
           "Kept for Claude Opus 5, whose Tool-ON answers append measured values to the option text; strict canonical scoring above remains primary.", "", *sec, "",
           "Run metadata and telemetry (statistics over the paired L3 items; Tool-ON telemetry is from the existing run's per-episode records). Decoding is the registry entry used by BOTH arms "
           "(Claude Sonnet 4.6's Vertex entry uses temperature 1 with extended thinking, provider-required; all others temperature 0).", "", *tel, "",
           "Artifact hashes (sha256):", "", *["- `%s` `%s`" % (k, v) for k, v in hashes.items()], ""]
    stem = "tool_access_ablation" if SPLIT == "val" else "tool_access_test_public"
    (RESULTS / f"paper/{stem}.json").write_text(json.dumps(out, indent=1) + "\n")
    (RESULTS / f"paper/{stem}.md").write_text("\n".join(md) + "\n")
    log.info("\n" + "\n".join(md[:12]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=[t for _, t in ARM])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--split", default="val", choices=["val", "test_public"])
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    global SPLIT, DEVICE, SHARD; SPLIT = a.split; DEVICE = a.device; SHARD = tuple(int(x) for x in a.shard.split("/"))
    with RunLogger(f"tool_off_{a.split}_{a.model or 'report'}") as log:
        if a.model and a.merge:
            for kind in ("predictions", "trajectories"):
                base = OUT / f"{a.model}_tooloff_{SPLIT}_{kind}.jsonl"; rows = {}
                for f in [base] + sorted(OUT.glob(f"{a.model}_tooloff_{SPLIT}_{kind}.shard*.jsonl")):
                    if f.exists():
                        for l in f.open():
                            r = json.loads(l); rows[r["item_id"]] = r
                with base.open("w") as fh:
                    for i in sorted(rows):
                        fh.write(json.dumps(rows[i]) + "\n")
                log.info(f"merged {len(rows)} -> {base.name}")
        elif a.model:
            run(a.model, 1 if a.model == "medgemma_4b" else a.workers, log)
        if a.report or not a.model:
            report(log)


if __name__ == "__main__":
    main()
