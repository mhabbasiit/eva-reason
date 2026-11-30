#!/usr/bin/env python
"""NO-IMAGE sensitivity runs for the nine frontier comparison models on frozen test_public.

    PYTHONPATH=src python -m v2.paper.rev_noimg --model claude --mode toolon --workers 4
    PYTHONPATH=src python -m v2.paper.rev_noimg --model medgemma_4b --mode toolon --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_noimg --report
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
from v2.data.sufficiency import analyse
from v2.episode.env import DEFAULT_MAX_TURNS, Episode
from v2.episode.parser import FINAL, ParseError, parse
from v2.eval.canonical import canonicalize_closed, score_canonical
from v2.eval.frontier_baseline import MODELS, OUT, frozen_split, score
from v2.eval.tool_off import SYSTEM_DIRECT, direct_user
from v2.paper.rev_common import OUT_RES
from v2.paper.rev_stats import cluster_boot, sign_flip
from v2.paper.tables import boot, lenient_ok, mcnemar
from v2.paths import ITEMS, rel
from v2.teacher.agent1 import MAX_BACKEND_RETRIES, RETRY_BACKOFF_S, run_episode
from v2.util.llm import VertexImageBackend
from v2.util.logging import RunLogger

ARM = [("Claude Sonnet 5", "claude_sonnet5"), ("Gemini 2.5 Pro", "gemini"), ("GPT-5.5", "gpt55"), ("Claude Sonnet 4.6", "claude"),
       ("Claude Opus 5", "claude_opus5"), ("Gemini 2.5 Flash", "gemini_flash"), ("GPT-4o", "gpt4o"),
       ("Llama-4 Maverick", "llama4_maverick"), ("MedGemma-4B-IT", "medgemma_4b")]


def backend_for(tag, device):
    if tag == "medgemma_4b":
        from v2.util.medgemma_backend import MedGemmaBackend
        return MedGemmaBackend(panels=(), device=device)
    return VertexImageBackend(model_key=MODELS[tag], panels=())


def run(tag, mode, workers, device, log):
    pairs, bad = frozen_split("test_public"); assert not bad
    pairs = [(it, fr) for it, fr in pairs if it.answer_space]
    stem = f"{tag}_noimg" if mode == "toolon" else f"{tag}_tooloff_noimg"
    tp, pp = OUT / f"{stem}_test_public_trajectories.jsonl", OUT / f"{stem}_test_public_predictions.jsonl"
    done = {json.loads(l)["item_id"] for l in tp.open() if not json.loads(l).get("backend_failed")} if tp.exists() else set()
    todo = [(it, fr) for it, fr in pairs if it.item_id not in done]
    log.info(f"{stem}: {len(pairs)} closed items, {len(todo)} to run ({len(done)} done)")
    lock = threading.Lock(); tf, pf = tp.open("a"), pp.open("a"); t0, n = time.time(), 0

    def one(pair):
        it, fr = pair; backend = backend_for(tag, device)
        if mode == "toolon":
            from v2.router.semantic import RoutedEpisode
            tr = run_episode(backend, it, max_turns=DEFAULT_MAX_TURNS, episode_cls=RoutedEpisode)
            tr["baseline"] = stem; tr["panels"] = []; tr["image_condition"] = "no_image"
            s = tr["summary"]; final = tr["final_answer"]
            extra = {"n_turns": s["n_turns"], "n_tool_calls": s["n_tool_calls"], "distinct_calls": s["distinct_calls"], "stop_reason": s["stop_reason"],
                     "backend_failed": tr["backend_failed"], "n_backend_errors": len(tr["backend_errors"])}
        else:
            state = Episode(it).state.model_facing(); usr = direct_user(state)
            resp, errors = None, []
            for attempt in range(MAX_BACKEND_RETRIES):
                resp = backend.complete(SYSTEM_DIRECT, usr)
                if resp.ok:
                    break
                errors.append({"attempt": attempt + 1, "error": resp.error, "http": resp.http})
                if attempt < MAX_BACKEND_RETRIES - 1:
                    time.sleep(RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)])
            failed = resp is None or not resp.ok; raw = "" if failed else resp.text
            final, stop = None, "backend_failure" if failed else "no_final"
            if not failed:
                p = parse(raw)
                if isinstance(p, ParseError):
                    stop = "parse_error"
                elif p.kind == FINAL:
                    final, stop = p.answer, "final_answer"
                else:
                    stop = "tool_call_without_tools"
            tr = {"item_id": it.item_id, "baseline": stem, "model": MODELS[tag], "system_prompt": SYSTEM_DIRECT, "prompt": usr, "panels": [], "image_condition": "no_image",
                  "raw_output": raw, "turns": [], "stop_reason": stop, "backend_errors": errors, "backend_failed": failed,
                  "telemetry": {"model_calls": 0 if failed else 1, "latency_s": round(float(getattr(resp, "latency_s", 0) or 0), 3), "usage": dict(getattr(resp, "usage", None) or {})}}
            extra = {"n_turns": 1, "n_tool_calls": 0, "distinct_calls": 0, "stop_reason": stop, "backend_failed": failed, "n_backend_errors": len(errors)}
        resolved, rule = canonicalize_closed(final, it.answer_space)
        pred = {"item_id": it.item_id, "baseline": stem, "model": MODELS[tag], "cohort": it.cohort, "category": it.category, "question_type": it.question_type,
                "level": fr["depth"]["level"], "final_answer": final, "raw_final_answer": final, "canonical_final_answer": resolved, "canon_rule": rule,
                "gold_answer": it.gold_answer, "correct_raw": score(final, it.gold_answer, it.answer_space), "correct": score_canonical(final, it.gold_answer, it.answer_space),
                "correct_lenient": lenient_ok(final, it.gold_answer, it.answer_space), "scored_objectively": True, **extra}
        return tr, pred

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tr, pred in ex.map(one, todo):
            with lock:
                tf.write(json.dumps(tr, default=str) + "\n"); tf.flush(); pf.write(json.dumps(pred, default=str) + "\n"); pf.flush(); n += 1
                if n % 100 == 0:
                    el = time.time() - t0; log.info(f"{stem} {n}/{len(todo)} in {el:.0f}s (eta {el/n*(len(todo)-n):.0f}s)")
    tf.close(); pf.close(); log.info(f"done {stem}: {len(todo)} items")


def load(p):
    rows = {}
    for l in p.open():
        r = json.loads(l); rows[r["item_id"]] = r
    return rows


def report(log):
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    pairs, bad = frozen_split("test_public"); assert not bad
    prim = sorted(it.item_id for it, _ in pairs if it.answer_space); frz = {it.item_id: fr for it, fr in pairs}
    subj = {i: frz[i]["subject_hash"] for i in prim}; lvl = {i: frz[i]["depth"]["level"][:2] for i in prim}; cat = {i: items[i].category for i in prim}
    cells = {"Overall": prim, "L3": [i for i in prim if lvl[i] == "L3"], "Anatomy-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Anatomy"],
             "Reasoning-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Reasoning"], "Presence-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Presence"],
             "None-gold L3": [i for i in prim if lvl[i] == "L3" and str(items[i].gold_answer).strip().lower().startswith("none")]}
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "split": "test_public (frozen), closed items", "cells_n": {k: len(v) for k, v in cells.items()},
           "protocol": "no-image = identical prompts/router/schemas/decoding, MRI contact sheets not attached (panels=()); compared with the existing normal-MRI runs on the same items", "toolon": {}, "tooloff": {}, "artifacts": {}}
    md = [f"# No-image sensitivity — frozen test_public (closed items; Overall {len(prim)}, L3 {len(cells['L3'])})", "",
          "Tool-ON no-image: same router, schemas, backend, 12-turn loop and decoding as the normal run; contact sheets not attached; prompts byte-identical. "
          "Δ = normal-MRI − no-image on identical items (exact McNemar; item bootstrap; subject-cluster bootstrap 4,000/seed 0; subject sign-flip 20,000/seed 0).", ""]
    for mode, key, hdr in (("toolon", "toolon", "Tool-ON"), ("tooloff", "tooloff", "Tool-OFF (secondary diagnostic)")):
        md += [f"## {hdr}", "", "| Model | n | Overall MRI / no-img | L3 MRI / no-img | Anatomy | Reasoning | Presence | None-gold | Answer rate no-img | calls/L3 no-img | reach-suff. L3 no-img | Δ L3 (pp) [item CI] p | subject CI, sign-flip p | Δ Overall (pp) p |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
        for name, tag in ARM:
            if mode == "toolon":
                pn, pi = OUT / f"{tag}_test_public_predictions.canon.jsonl", OUT / f"{tag}_noimg_test_public_predictions.jsonl"; ti = OUT / f"{tag}_noimg_test_public_trajectories.jsonl"
            else:
                pn, pi = OUT / f"{tag}_tooloff_test_public_predictions.jsonl", OUT / f"{tag}_tooloff_noimg_test_public_predictions.jsonl"; ti = None
            if not pn.exists() or not pi.exists():
                md.append(f"| {name} | — | absent | | | | | | | | | | | |"); continue
            N, I = load(pn), load(pi); N = {i: r for i, r in N.items() if not r.get("backend_failed")}; I = {i: r for i, r in I.items() if not r.get("backend_failed")}
            have = [i for i in prim if i in N and i in I]
            if not have:
                continue
            T = load(ti) if ti and ti.exists() else {}
            r = {"n_paired": len(have), "complete": len(have) == len(prim), "cells": {}, "paired": {}}
            for c, ids in cells.items():
                ids2 = [i for i in ids if i in N and i in I]
                if not ids2:
                    continue
                a = {i: int(bool(N[i]["correct"])) for i in ids2}; b = {i: int(bool(I[i]["correct"])) for i in ids2}
                r["cells"][c] = {"n": len(ids2), "normal": round(100 * sum(a.values()) / len(ids2), 1), "no_image": round(100 * sum(b.values()) / len(ids2), 1)}
                if c in ("Overall", "L3"):
                    x = sum(1 for i in ids2 if a[i] and not b[i]); y = sum(1 for i in ids2 if b[i] and not a[i]); lo, hi = boot(ids2, a, b); cci, m = cluster_boot(ids2, a, b, subj); pf_, kind, _ = sign_flip(ids2, a, b, subj)
                    r["paired"][c] = {"delta_pp": round(100 * (sum(a.values()) - sum(b.values())) / len(ids2), 1), "item_ci95": [round(lo, 1), round(hi, 1)], "mcnemar_p": mcnemar(x, y),
                                      "normal_only": x, "noimg_only": y, "subject_ci95": cci, "subject_signflip_p": pf_, "n_subjects": m}
            l3 = [i for i in cells["L3"] if i in I]
            r["no_image_behaviour"] = {"answer_rate_all": round(100 * sum(I[i]["final_answer"] is not None for i in have) / len(have), 1),
                                       "calls_per_L3": round(st.mean(I[i].get("n_tool_calls", 0) for i in l3), 2) if l3 else None}
            if T:
                reach = ns = 0
                for i in l3:
                    if i in T:
                        an = analyse(items[i], T[i])
                        if an["scorable"]:
                            ns += 1; reach += an["sufficiency_turn"] is not None
                r["no_image_behaviour"]["reach_sufficiency_L3"] = {"reached": reach, "n_scorable": ns, "rate": round(100 * reach / ns, 1) if ns else None}
            for p in (pi, ti):
                if p and p.exists():
                    out["artifacts"][rel(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
            out[key][name] = r
            C, P3, P0, B = r["cells"], r["paired"].get("L3"), r["paired"].get("Overall"), r["no_image_behaviour"]
            g = lambda c: "%.1f / %.1f" % (C[c]["normal"], C[c]["no_image"]) if c in C else "—"
            rs = B.get("reach_sufficiency_L3"); rs_s = ("%d/%d = %.1f%%" % (rs["reached"], rs["n_scorable"], rs["rate"])) if rs and rs.get("rate") is not None else "n/a"
            fp = lambda p: ("%.1e" % p) if p < 1e-3 else ("%.4f" % p)
            md.append("| %s | %d%s | %s | %s | %s | %s | %s | %s | %.1f | %s | %s | %+.1f [%+.1f, %+.1f] p=%s | [%+.1f, %+.1f], p=%s | %+.1f p=%s |" % (
                name, len(have), "" if r["complete"] else "*", g("Overall"), g("L3"), g("Anatomy-L3"), g("Reasoning-L3"), g("Presence-L3"), g("None-gold L3"), B["answer_rate_all"], B["calls_per_L3"] if B["calls_per_L3"] is not None else "—", rs_s,
                P3["delta_pp"], *P3["item_ci95"], fp(P3["mcnemar_p"]), *P3["subject_ci95"], fp(P3["subject_signflip_p"]), P0["delta_pp"], fp(P0["mcnemar_p"])))
        md.append("")
    md += ["Values: normal-MRI / no-image, canonical strict. `*` = partial run. Artifacts (sha256): " + ", ".join(f"`{k}` {v[:12]}" for k, v in out["artifacts"].items()), ""]
    OUT_RES.mkdir(parents=True, exist_ok=True)
    (OUT_RES / "noimage_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n"); (OUT_RES / "noimage_sensitivity.md").write_text("\n".join(md) + "\n")
    log.info("\n" + "\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=[t for _, t in ARM]); ap.add_argument("--mode", default="toolon", choices=["toolon", "tooloff"])
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    with RunLogger(f"rev_noimg_{a.mode}_{a.model or 'report'}") as log:
        if a.model:
            run(a.model, a.mode, 1 if a.model == "medgemma_4b" else a.workers, a.device, log)
        if a.report or not a.model:
            report(log)


if __name__ == "__main__":
    main()
