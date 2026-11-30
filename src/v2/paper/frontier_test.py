#!/usr/bin/env python
"""Tool-ON comparison on the frozen test_public split (main results table).

    PYTHONPATH=src python -m v2.paper.frontier_test
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import statistics as st

from v2.data.items import read_jsonl
from v2.data.sufficiency import analyse
from v2.eval.canonical import canonicalize_closed, score_canonical
from v2.eval.frontier_baseline import MODELS, frozen_split
from v2.paper.tables import NO, boot, lenient_ok, mcnemar
from v2.paths import ITEMS, RESULTS, ROOT, rel
from v2.util.logging import RunLogger

BASE = RESULTS / "baselines"
REF = "qwen_abl_raw"
ROWS = [("Claude Sonnet 4.6", "claude", "vertex"), ("Claude Sonnet 5", "claude_sonnet5", "gateway"), ("Claude Opus 5", "claude_opus5", "gateway"),
        ("GPT-5.5", "gpt55", "gateway"), ("Gemini 2.5 Pro", "gemini", "vertex"), ("Gemini 2.5 Flash", "gemini_flash", "vertex"), ("GPT-4o", "gpt4o", "gateway"),
        ("Llama-4 Maverick (open-weight)", "llama4_maverick", "vertex"), ("MedGemma-4B-IT (open-weight medical VLM, local)", "medgemma_4b", "local"),
        ("EVA-Reason (3B, local)", REF, "local")]
CODE = ["src/v2/eval/frontier_baseline.py", "src/v2/router/semantic.py", "src/v2/episode/env.py", "src/v2/episode/protocol.py", "src/v2/eval/canonical.py",
        "src/v2/data/sufficiency.py", "src/naturalqa/h1_models.py", "src/v2/paper/frontier_test.py", "manifests/v2/eva_reason_v2_keep_frozen.json"]
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def canonicalise(tag, test, log):
    """Write <tag>_test_public_predictions.canon.jsonl with the canonical scorer."""
    src = BASE / f"{tag}_test_public_predictions.jsonl"; out = BASE / f"{tag}_test_public_predictions.canon.jsonl"
    rows = {}
    for l in src.open():
        r = json.loads(l); rows[r["item_id"]] = r
    changed = 0
    with out.open("w") as f:
        for iid in sorted(rows):
            r = dict(rows[iid]); it = test[iid]
            assert it.gold_answer == r["gold_answer"], iid
            resolved, rule = canonicalize_closed(r["final_answer"], it.answer_space)
            new = score_canonical(r["final_answer"], it.gold_answer, it.answer_space)
            changed += (r["correct"] != new)
            r.update({"raw_final_answer": r["final_answer"], "canonical_final_answer": resolved, "canon_rule": rule, "correct_raw": r["correct"], "correct": new})
            f.write(json.dumps(r) + "\n")
    log.info(f"{tag}: {len(rows)} rows canonicalised, {changed} score changes -> {rel(out)}")
    return {json.loads(l)["item_id"]: json.loads(l) for l in out.open()}, changed


def load(tag, test, log):
    src = BASE / f"{tag}_test_public_predictions.jsonl"
    if not src.exists():
        return None, None, None
    rows = {}
    for l in src.open():
        r = json.loads(l); rows[r["item_id"]] = r
    out = BASE / f"{tag}_test_public_predictions.canon.jsonl"; changed = 0
    with out.open("w") as f:
        for iid in sorted(rows):
            r = dict(rows[iid]); it = test[iid]; assert it.gold_answer == r["gold_answer"], iid
            resolved, rule = canonicalize_closed(r["final_answer"], it.answer_space); new = score_canonical(r["final_answer"], it.gold_answer, it.answer_space)
            changed += (r["correct"] != new)
            r.update({"raw_final_answer": r["final_answer"], "canonical_final_answer": resolved, "canon_rule": rule, "correct_raw": r["correct"], "correct": new}); f.write(json.dumps(r) + "\n")
    T = {}
    tp = BASE / f"{tag}_test_public_trajectories.jsonl"
    if tp.exists():
        for l in tp.open():
            t = json.loads(l); T[t["item_id"]] = t
    log.info(f"{tag}: {len(rows)} predictions, {changed} canonicalisation score changes")
    return {json.loads(l)["item_id"]: json.loads(l) for l in out.open()}, T, changed


def main():
    from naturalqa.h1_models import REGISTRY
    with RunLogger("paper_frontier_test") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        pairs, bad = frozen_split("test_public"); assert not bad
        test = {it.item_id: it for it, _ in pairs}; frz = {it.item_id: fr for it, fr in pairs}
        prim = sorted(i for i in test if test[i].answer_space)
        prim_hash = hashlib.sha256("\n".join(prim).encode()).hexdigest()
        lvl = {i: frz[i]["depth"]["level"][:2] for i in prim}; cat = {i: items[i].category for i in prim}
        cells = {"Overall": prim, "L1": [i for i in prim if lvl[i] == "L1"], "L2": [i for i in prim if lvl[i] == "L2"], "L3": [i for i in prim if lvl[i] == "L3"],
                 "Anatomy-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Anatomy"], "Reasoning-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Reasoning"],
                 "Presence-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Presence"],
                 "None-gold L3": [i for i in prim if lvl[i] == "L3" and str(items[i].gold_answer).strip().lower().startswith("none")],
                 "No-abnormality L3": [i for i in prim if lvl[i] == "L3" and NO.search(str(items[i].gold_answer))]}
        R, TR, changes = {}, {}, {}
        for name, tag, prov in ROWS:
            P, T, ch = load(tag, test, log)
            if P is not None:
                R[tag], TR[tag], changes[tag] = P, T, ch
        assert REF in R, "EVA-Reason test predictions required"
        ref_ids = sorted(i for i in R[REF] if R[REF][i]["scored_objectively"])
        assert ref_ids == prim, "reference scored set differs from the frozen closed set"
        out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "split": "test_public (frozen eva-reason-v2-keep-1)", "n_split_items": len(pairs),
               "n_primary_closed": len(prim), "primary_item_ids_sha256": prim_hash, "cells_n": {k: len(v) for k, v in cells.items()},
               "protocol": "v2.eval.frontier_baseline --split test_public --router; one run per item; registry decoding per model (identical to the VAL runs); "
                           "pinned MRI panels; allow-listed model-facing state (no gold / v6 / privileged metadata); canonical strict scoring primary, uniform option-prefix leniency secondary",
               "reference": REF, "code_sha256": {p: sha(p) for p in CODE}, "models": {}}
        ref = {i: int(bool(R[REF][i]["correct"])) for i in prim}; ref_l = {i: int(lenient_ok(R[REF][i]["final_answer"], R[REF][i]["gold_answer"], items[i].answer_space)) for i in prim}
        for name, tag, prov in ROWS:
            if tag not in R:
                log.info(f"[absent] {tag}"); continue
            P, T = R[tag], TR[tag]
            have = [i for i in prim if i in P]
            corr = {i: int(bool(P[i]["correct"])) for i in have}; len_ = {i: int(lenient_ok(P[i]["final_answer"], P[i]["gold_answer"], items[i].answer_space)) for i in have}
            ids_hash = hashlib.sha256("\n".join(have).encode()).hexdigest()
            reg = REGISTRY.get(MODELS[tag], {}) if prov != "local" else {}
            m = {"tag": tag, "provider_lane": prov, "model_id": reg.get("model_id", MODELS[tag]), "decoding": reg.get("decoding", "greedy (local HF, do_sample=False)"),
                 "n_predictions": len(P), "n_scored": len(have), "scored_ids_match_reference": ids_hash == prim_hash, "canonicalisation_score_changes": changes[tag],
                 "backend_failures": sum(1 for r in P.values() if r.get("backend_failed")),
                 "output_files": {k: rel(BASE / f"{tag}_test_public_{k}.jsonl") for k in ("predictions", "predictions.canon", "trajectories")},
                 "accuracy": {}, "lenient": {}, "paired_vs_ref": {}, "paired_vs_ref_lenient": {}, "behaviour": {}}
            for c, ids in cells.items():
                ids = [i for i in ids if i in P]
                if not ids:
                    continue
                m["accuracy"][c] = {"n": len(ids), "correct": sum(corr[i] for i in ids), "acc": round(100 * sum(corr[i] for i in ids) / len(ids), 1)}
                m["lenient"][c] = {"n": len(ids), "acc": round(100 * sum(len_[i] for i in ids) / len(ids), 1)}
                if tag != REF:
                    for key, a, b in (("paired_vs_ref", corr, ref), ("paired_vs_ref_lenient", len_, ref_l)):
                        x = sum(1 for i in ids if a[i] and not b[i]); y = sum(1 for i in ids if b[i] and not a[i]); lo, hi = boot(ids, a, b)
                        m[key][c] = {"n": len(ids), "model_minus_ref_pp": round(100 * (sum(a[i] for i in ids) - sum(b[i] for i in ids)) / len(ids), 1),
                                     "ci95": [round(lo, 1), round(hi, 1)], "model_wins": x, "ref_wins": y, "mcnemar_p": round(mcnemar(x, y), 4)}
            for g, ids in (("all_closed", have), ("L3", [i for i in cells["L3"] if i in P])):
                reach = S = ns = errs = unprod = noans = 0; calls = []; dup = []; lat = []; mc = []; tok = 0; ntel = 0; routing = collections.Counter(); berr = 0
                for i in ids:
                    tr = T.get(i); r = P[i]
                    if not tr:
                        continue
                    an = analyse(items[i], tr)
                    if an["scorable"]:
                        ns += 1; S += an["S"]; reach += an["sufficiency_turn"] is not None
                    errs += sum(1 for t in tr["turns"] if t["kind"] == "TOOL_CALL" and t.get("outcome") == "error")
                    berr += len(tr.get("backend_errors") or [])
                    calls.append(r["n_tool_calls"]); dup.append(r["n_tool_calls"] - r["distinct_calls"])
                    unprod += "unproductive" in str(r["stop_reason"]); noans += r["final_answer"] is None
                    for ev in tr.get("routing") or []:
                        routing[ev.get("reason", "?")] += 1
                    tel = tr.get("telemetry")
                    if tel:
                        ntel += 1; lat.append(tel["latency_s"]); mc.append(tel["model_calls"]); u = tel.get("usage") or {}
                        tok += sum(v for k, v in u.items() if k in ("totalTokenCount", "total_tokens")) or (u.get("input_tokens", 0) + u.get("output_tokens", 0))
                m["behaviour"][g] = {"n": len(ids), "answer_rate": round(100 * (1 - noans / max(1, len(ids))), 1), "n_no_answer": noans,
                                     "reach_sufficiency": {"reached": reach, "n_scorable": ns, "rate": round(100 * reach / max(1, ns), 1)}, "mean_S": round(S / max(1, ns), 3),
                                     "tool_calls_per_episode": round(st.mean(calls), 2) if calls else None, "redundant_calls_per_episode": round(st.mean(dup), 2) if dup else None,
                                     "tool_errors_total": errs, "backend_error_retries": berr, "episodes_unproductive_stop": unprod, "routing_events": dict(routing),
                                     "model_calls_per_episode": round(st.mean(mc), 2) if mc else None, "latency_s_per_episode": round(st.mean(lat), 1) if lat else None,
                                     "tokens_total": tok or None, "n_with_telemetry": ntel}
            out["models"][name] = m
        out["artifact_sha256"] = {}
        for name, m in out["models"].items():
            for k, p in m["output_files"].items():
                f = ROOT / p
                if f.exists():
                    out["artifact_sha256"][p] = hashlib.sha256(f.read_bytes()).hexdigest()
        (RESULTS / "paper/frontier_test_public.json").write_text(json.dumps(out, indent=1) + "\n")
        md = [f"# Frontier comparison on the frozen test_public split (final paper table)", "",
              f"test_public of eva-reason-v2-keep-1: {len(pairs)} items; primary scored set = {len(prim)} closed YN/MCQ items (L3 = {len(cells['L3'])}; item-id sha256 `{prim_hash[:16]}`), "
              f"identical to the EVA-Reason test scoring. Protocol: router ON, one run per item, per-model registry decoding as in the VAL runs, canonical strict scoring (primary). "
              f"Paired tests: model − EVA-Reason on identical items (bootstrap 95% CI, exact McNemar, discordant wins/losses). Generated {out['generated']}.", "",
              "| Model | N | Overall | L1 | L2 | **L3** | Anatomy-L3 | Reasoning-L3 | Presence-L3 | None-gold L3 | Answer rate | Reach-suff. L3 | Calls/ep L3 | Redund./ep | Tool err | Backend retries | Δ L3 vs EVA-Reason (pp) [95% CI], wins/losses, p | Δ Overall (pp), p |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for name, m in out["models"].items():
            A = m["accuracy"]; B = m["behaviour"].get("L3", {}); Ba = m["behaviour"].get("all_closed", {}); rs = B.get("reach_sufficiency", {})
            f = lambda c: "%.1f" % A[c]["acc"] if c in A else "—"
            if m["tag"] == REF:
                d3 = d0 = "— (reference)"
            else:
                p3 = m["paired_vs_ref"]["L3"]; p0 = m["paired_vs_ref"]["Overall"]
                d3 = "%+.1f [%+.1f, %+.1f], %d/%d, p=%.3f" % (p3["model_minus_ref_pp"], p3["ci95"][0], p3["ci95"][1], p3["model_wins"], p3["ref_wins"], p3["mcnemar_p"])
                d0 = "%+.1f, %d/%d, p=%.3f" % (p0["model_minus_ref_pp"], p0["model_wins"], p0["ref_wins"], p0["mcnemar_p"])
            md.append("| %s | %d | %s | %s | %s | **%s** | %s | %s | %s | %s | %.1f | %d/%d = %.1f | %s | %s | %s | %s | %s | %s |" % (
                name, m["n_scored"], f("Overall"), f("L1"), f("L2"), f("L3"), f("Anatomy-L3"), f("Reasoning-L3"), f("Presence-L3"), f("None-gold L3"), Ba.get("answer_rate", 0),
                rs.get("reached", 0), rs.get("n_scorable", 0), rs.get("rate", 0), B.get("tool_calls_per_episode"), B.get("redundant_calls_per_episode"), B.get("tool_errors_total"), B.get("backend_error_retries"), d3, d0))
        md += ["", "Secondary sensitivity analysis — UNIFORM option-prefix leniency (an answer that begins with exactly one option verbatim is graded on that option; applied identically to every model):", "",
               "| Model | Overall (lenient) | L3 (lenient) | Δ L3 vs EVA-Reason (lenient, pp), wins/losses, p |", "|---|---:|---:|---|"]
        for name, m in out["models"].items():
            L = m["lenient"]; d = "— (reference)" if m["tag"] == REF else "%+.1f, %d/%d, p=%.3f" % tuple(m["paired_vs_ref_lenient"]["L3"][k] for k in ("model_minus_ref_pp", "model_wins", "ref_wins", "mcnemar_p"))
            md.append("| %s | %.1f | %.1f | %s |" % (name, L["Overall"]["acc"], L["L3"]["acc"], d))
        md += ["", "Run metadata and telemetry (L3 episodes; local models run on one A6000-class GPU with no API calls):", "",
               "| Model | model id | lane | decoding | model calls / L3 ep | latency / L3 ep | tokens (L3 total) | backend failures | canonicalisation changes | scored ids = reference |", "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
        for name, m in out["models"].items():
            B = m["behaviour"].get("L3", {})
            md.append("| %s | `%s` | %s | `%s` | %s | %s | %s | %d | %d | %s |" % (name, m["model_id"], m["provider_lane"], json.dumps(m["decoding"]) if not isinstance(m["decoding"], str) else m["decoding"],
                                                                                B.get("model_calls_per_episode", "—"), ("%.1f s" % B["latency_s_per_episode"]) if B.get("latency_s_per_episode") is not None else "—",
                                                                                B.get("tokens_total") or "—", m["backend_failures"], m["canonicalisation_score_changes"], m["scored_ids_match_reference"]))
        md += ["", "Artifact hashes (sha256):", "", *["- `%s` %s" % (p, h) for p, h in out["artifact_sha256"].items()], "",
               "Evaluation code: " + ", ".join("`%s` %s" % (p, h[:16]) for p, h in out["code_sha256"].items()), ""]
        (RESULTS / "paper/frontier_test_public.md").write_text("\n".join(md) + "\n")
        log.info("\n" + "\n".join(md[:14]))


if __name__ == "__main__":
    main()
