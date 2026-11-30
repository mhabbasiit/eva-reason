#!/usr/bin/env python
"""Report for the matched controls and evidence interventions (no model calls).

    PYTHONPATH=src python -m v2.paper.rev_report
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import statistics as st

from v2.data.items import read_jsonl
from v2.data.sufficiency import analyse
from v2.eval.canonical import canonicalize_closed, score_canonical
from v2.eval.frontier_baseline import OUT, frozen_split
from v2.paper.rev_common import CKPT, EVA_TAG, HOLDOUT_COHORT, OUT_DATA, OUT_RES, sha, template_of
from v2.paper.tables import boot, lenient_ok, mcnemar
from v2.paths import ITEMS, ROOT, rel
from v2.util.logging import RunLogger

ROWS = [
    ("Qwen-3B Direct-SFT (Tool-OFF)", "qwen_rev_direct", "eva-rev-direct-sft/best", "oneshot"),
    ("Qwen-3B Direct-SFT, blank image", "qwen_rev_direct_blank", "eva-rev-direct-sft/best", "oneshot"),
    ("Qwen-3B Static Relevant-Evidence", "qwen_rev_required", "eva-rev-required-sft/best", "oneshot"),
    ("Qwen-3B Full-Evidence", "qwen_rev_exh", "eva-rev-exhaustive-sft/best", "oneshot"),
    ("EVA-Reason, no image (Tool-ON)", "qwen_abl_raw_noimg", "eva-reason-abl-raw/best", "episodic"),
    ("EVA-Reason, shuffled evidence (donor subject, same calls)", "qwen_abl_raw_shuffle", "eva-reason-abl-raw/best", "scripted"),
    ("EVA-Reason, normal adaptive Tool-ON", EVA_TAG, "eva-reason-abl-raw/best", "episodic"),
]
HOLDOUT_ROWS = [("Cohort holdout (−%s), Tool-ON" % HOLDOUT_COHORT, "qwen_rev_holdout_cohort", "eva-rev-holdout-cohort/best")]
CODE = ["src/v2/paper/rev_common.py", "src/v2/paper/rev_data.py", "src/v2/paper/rev_train.py", "src/v2/paper/rev_eval.py", "src/v2/paper/rev_report.py",
        "src/v2/eval/canonical.py", "src/v2/paper/tables.py", "src/v2/eval/tool_off.py", "src/v2/router/semantic.py", "src/v2/episode/env.py",
        "src/v2/util/qwen_backend.py", "src/v2/train.py", "src/v2/data/sufficiency.py"]


def load(p):
    rows = {}
    for l in p.open():
        r = json.loads(l); rows[r["item_id"]] = r
    return rows


def canonicalise(tag, split, test, log):
    src = OUT / f"{tag}_{split}_predictions.jsonl"; out = OUT / f"{tag}_{split}_predictions.canon.jsonl"
    rows = load(src); changed = 0
    with out.open("w") as f:
        for iid in sorted(rows):
            r = dict(rows[iid])
            if iid not in test:
                continue
            it = test[iid]; assert str(it.gold_answer) == str(r["gold_answer"]), iid
            resolved, rule = canonicalize_closed(r["final_answer"], it.answer_space)
            new = score_canonical(r["final_answer"], it.gold_answer, it.answer_space)
            changed += (bool(r["correct"]) != bool(new))
            r.update({"raw_final_answer": r["final_answer"], "canonical_final_answer": resolved, "canon_rule": rule, "correct_raw": r.get("correct_raw", r["correct"]),
                      "correct": new, "correct_lenient": lenient_ok(r["final_answer"], it.gold_answer, it.answer_space)})
            f.write(json.dumps(r) + "\n")
    return load(out), changed


def n_values(obs) -> int:
    """numeric leaves of one tool observation (same convention as the exhaustive block)"""
    if not isinstance(obs, dict) or "error" in obs:
        return 0
    v = obs.get("value")
    if isinstance(v, (int, float)):
        return 1
    if isinstance(v, dict):
        return sum(1 for x in v.values() if isinstance(x, (int, float))) or 1
    return 1


def behaviour(items, P, T, ids):
    reach = S = ns = errs = noans = forced = 0; calls = []; vals = []; unprod = 0
    for i in ids:
        r = P[i]; tr = T.get(i)
        noans += r["final_answer"] is None
        calls.append(r.get("n_tool_calls", 0))
        forced += bool(r.get("forced_final"))
        if tr is None:
            continue
        if tr.get("turns"):
            an = analyse(items[i], tr)
            if an["scorable"]:
                ns += 1; S += an["S"]; reach += an["sufficiency_turn"] is not None
            errs += sum(1 for t in tr["turns"] if t["kind"] == "TOOL_CALL" and t.get("outcome") == "error")
            vals.append(sum(n_values(t.get("observation")) for t in tr["turns"] if t["kind"] == "TOOL_CALL"))
        else:
            vals.append(tr.get("evidence_stats", {}).get("n_values", 0))
        unprod += "unproductive" in str(r.get("stop_reason"))
    return {"n": len(ids), "answer_rate": round(100 * (1 - noans / len(ids)), 1), "n_no_answer": noans,
            "reach_sufficiency": {"reached": reach, "n_scorable": ns, "rate": round(100 * reach / ns, 1) if ns else None},
            "mean_S": round(S / ns, 3) if ns else None, "tool_calls_per_episode": round(st.mean(calls), 2),
            "tool_errors_total": errs, "episodes_unproductive_stop": unprod, "forced_final": forced,
            "evidence_values_per_item": round(st.mean(vals), 1) if vals else None}


def ckpt_info(ck):
    if ck is None:
        return {"checkpoint": None, "adapter_sha256": None, "training_config": None}
    d = CKPT / ck; cfg_p = d.parent / "config.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    keep = ("arm", "init", "data", "data_sha", "lr", "epochs", "grad_accum", "seed", "steps", "best_step", "best_monitor_score", "lora", "monitor", "selection", "rev_arm", "trainer_sha256", "skipped_examples")
    return {"checkpoint": rel(d), "adapter_sha256": sha(d / "adapter_model.safetensors") if (d / "adapter_model.safetensors").exists() else None,
            "training_config": {k: cfg.get(k) for k in keep if k in cfg}, "config_file": rel(cfg_p) if cfg_p.exists() else None}


def cells_for(prim, lvl, cat, items):
    return {"Overall": prim, "L1": [i for i in prim if lvl[i] == "L1"], "L2": [i for i in prim if lvl[i] == "L2"], "L3": [i for i in prim if lvl[i] == "L3"],
            "Anatomy-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Anatomy"], "Reasoning-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Reasoning"],
            "Presence-L3": [i for i in prim if lvl[i] == "L3" and cat[i] == "Presence"],
            "None-gold L3": [i for i in prim if lvl[i] == "L3" and str(items[i].gold_answer).strip().lower().startswith("none")]}


def arm_block(name, tag, ck, kind, split, test, frz, items, cells, ref, log):
    pj = OUT / f"{tag}_{split}_predictions.jsonl"
    if not pj.exists():
        log.info(f"[absent] {tag} {split}"); return None
    P, changed = canonicalise(tag, split, test, log)
    tp = OUT / f"{tag}_{split}_trajectories.jsonl"; T = load(tp) if tp.exists() else {}
    prim = cells["Overall"] if "Overall" in cells else sorted({i for v in cells.values() for i in v}); have = [i for i in prim if i in P]
    arm = {"name": name, "tag": tag, "kind": kind, **ckpt_info(ck), "n_predictions": len(P), "n_scored": len(have), "complete": len(have) == len(prim),
           "canonicalisation_score_changes": changed, "accuracy": {}, "behaviour": {}, "paired_vs_eva": {}}
    corr = {i: int(bool(P[i]["correct"])) for i in have}; len_ = {i: int(bool(P[i].get("correct_lenient", lenient_ok(P[i]["final_answer"], P[i]["gold_answer"], items[i].answer_space)))) for i in have}
    for c, ids in cells.items():
        ids = [i for i in ids if i in P]
        if not ids:
            continue
        arm["accuracy"][c] = {"n": len(ids), "correct": sum(corr[i] for i in ids), "acc": round(100 * sum(corr[i] for i in ids) / len(ids), 1),
                              "acc_lenient": round(100 * sum(len_[i] for i in ids) / len(ids), 1)}
        if ref is not None and tag != EVA_TAG:
            a, b = corr, ref
            ids2 = [i for i in ids if i in b]
            x = sum(1 for i in ids2 if a[i] and not b[i]); y = sum(1 for i in ids2 if b[i] and not a[i]); lo, hi = boot(ids2, a, b)
            arm["paired_vs_eva"][c] = {"n": len(ids2), "arm_minus_eva_pp": round(100 * (sum(a[i] for i in ids2) - sum(b[i] for i in ids2)) / len(ids2), 1),
                                       "ci95": [round(lo, 1), round(hi, 1)], "arm_only": x, "eva_only": y, "mcnemar_p": round(mcnemar(x, y), 4)}
    for g in ("Overall", "L3"):
        ids = [i for i in cells.get(g, []) if i in P]
        if ids:
            arm["behaviour"][g] = behaviour(items, P, T, ids)
    if kind == "scripted" and T:
        l3 = [i for i in cells["L3"] if i in T]
        arm["forced_final_rate_L3"] = round(100 * sum(bool(T[i].get("forced_final")) for i in l3) / max(1, len(l3)), 1)
        if "shuffle" in tag:
            arm["donor_found_rate"] = round(100 * sum(bool(T[i].get("donor_found")) for i in have if i in T) / max(1, len(have)), 1)
            same = [i for i in have if i in T and T[i].get("donor_found")]
            arm["answer_changed_vs_original_rate_L3"] = round(100 * sum(1 for i in same if i in cells["L3"] and P[i]["final_answer"] != T[i].get("original_final_answer")) / max(1, sum(1 for i in same if i in cells["L3"])), 1)
    arm["artifact_sha256"] = {rel(p): sha(p) for p in (pj, OUT / f"{tag}_{split}_predictions.canon.jsonl", tp) if p.exists()}
    return arm


def main() -> None:
    OUT_RES.mkdir(parents=True, exist_ok=True)
    with RunLogger("rev_report") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "code_sha256": {p: sha(ROOT / p) for p in CODE if (ROOT / p).exists()},
               "data_manifest": json.loads((OUT_DATA / "manifest.json").read_text()), "splits": {}}
        for split in ("test_public", "val"):
            pairs, bad = frozen_split(split); assert not bad
            test = {it.item_id: it for it, _ in pairs}; frz = {it.item_id: fr for it, fr in pairs}
            prim = sorted(i for i in test if test[i].answer_space)
            lvl = {i: frz[i]["depth"]["level"][:2] for i in prim}; cat = {i: items[i].category for i in prim}
            cells = cells_for(prim, lvl, cat, items)
            sp = {"n_split_items": len(pairs), "cells_n": {k: len(v) for k, v in cells.items()}, "arms": {}, "holdout": {}}
            if split == "test_public":
                exp = {"Overall": 939, "L3": 225, "Anatomy-L3": 57, "Reasoning-L3": 93, "Presence-L3": 75, "None-gold L3": 49}
                sp["count_verification"] = {k: {"expected": v, "found": len(cells[k]), "ok": len(cells[k]) == v} for k, v in exp.items()}
                assert all(x["ok"] for x in sp["count_verification"].values()), sp["count_verification"]
            ref = None
            evap = OUT / f"{EVA_TAG}_{split}_predictions.jsonl"
            if evap.exists():
                E, _ = canonicalise(EVA_TAG, split, test, log); ref = {i: int(bool(E[i]["correct"])) for i in prim if i in E}
            for name, tag, ck, kind in ROWS:
                a = arm_block(name, tag, ck, kind, split, test, frz, items, cells, ref, log)
                if a:
                    sp["arms"][tag] = a
            coh_ids = [i for i in prim if frz[i]["cohort"] == HOLDOUT_COHORT]
            for (name, tag, ck), ids, key in ((HOLDOUT_ROWS[0], coh_ids, "cohort"),):
                sub = {"held-out items (all closed)": ids, "held-out L3": [i for i in ids if lvl[i] == "L3"],
                       "held-out Anatomy-L3": [i for i in ids if lvl[i] == "L3" and cat[i] == "Anatomy"], "held-out Reasoning-L3": [i for i in ids if lvl[i] == "L3" and cat[i] == "Reasoning"],
                       "held-out Presence-L3": [i for i in ids if lvl[i] == "L3" and cat[i] == "Presence"],
                       "held-out None-gold L3": [i for i in ids if lvl[i] == "L3" and str(items[i].gold_answer).strip().lower().startswith("none")]}
                if True:
                    sub["held-out L1"] = [i for i in ids if lvl[i] == "L1"]; sub["held-out L2"] = [i for i in ids if lvl[i] == "L2"]
                    sub["rest-of-split L3 (non-held-out cohorts)"] = [i for i in prim if lvl[i] == "L3" and i not in set(ids)]
                sub = {k: v for k, v in sub.items() if v}
                a = arm_block(name, tag, ck, "episodic", split, test, frz, items, sub, ref, log)
                if a:
                    a["held_out_definition"] = out["data_manifest"]["holdout_" + key]
                    e = arm_block("EVA-Reason normal on the same held-out items", EVA_TAG, "eva-reason-abl-raw/best", "episodic", split, test, frz, items, sub, None, log)
                    sp["holdout"][key] = {"arm": a, "eva_reference": e, "cells_n": {k: len(v) for k, v in sub.items()}}
            out["splits"][split] = sp
        (OUT_RES / "ablations.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        md = ["# Ablations — frozen test_public (closed YN/MCQ, canonical strict scoring)", "",
              f"Generated {out['generated']}. Items: {out['splits']['test_public']['cells_n']}. Count verification: " +
              ", ".join(f"{k} {v['found']}/{v['expected']} {'OK' if v['ok'] else 'MISMATCH'}" for k, v in out["splits"]["test_public"]["count_verification"].items()), "",
              "| Row | Overall strict | L3 strict | L3 lenient | Anatomy-L3 | Reasoning-L3 | Presence-L3 | None-gold L3 | Answer rate (L3) | Reach-suff. L3 | Mean tool calls L3 | Mean evidence values (L3) | Δ L3 vs EVA (pp), p | complete |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        sp = out["splits"]["test_public"]
        for name, tag, ck, kind in ROWS:
            a = sp["arms"].get(tag)
            if not a:
                md.append(f"| {name} | — | — | — | — | — | — | — | — | — | — | — | — | absent |"); continue
            A, B = a["accuracy"], a["behaviour"].get("L3", {})
            f = lambda c: "%.1f" % A[c]["acc"] if c in A else "—"
            rs = B.get("reach_sufficiency", {}); rs_s = ("%d/%d = %.1f%%" % (rs["reached"], rs["n_scorable"], rs["rate"])) if rs.get("rate") is not None else "n/a"
            d = a["paired_vs_eva"].get("L3"); d_s = ("%+.1f [%+.1f, %+.1f], p=%.4f" % (d["arm_minus_eva_pp"], d["ci95"][0], d["ci95"][1], d["mcnemar_p"])) if d else "(reference)"
            md.append("| %s | %s | **%s** | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                name, f("Overall"), f("L3"), ("%.1f" % A["L3"]["acc_lenient"]) if "L3" in A else "—", f("Anatomy-L3"), f("Reasoning-L3"), f("Presence-L3"), f("None-gold L3"),
                B.get("answer_rate", "—"), rs_s, B.get("tool_calls_per_episode", "—"), B.get("evidence_values_per_item", "—"), d_s, "yes" if a["complete"] else f"{a['n_scored']}/{sp['cells_n']['Overall']}"))
        md += ["", "Overall-level paired differences vs EVA-Reason normal (pp, exact McNemar p):", ""]
        for name, tag, ck, kind in ROWS:
            a = sp["arms"].get(tag)
            if a and a["paired_vs_eva"].get("Overall"):
                d = a["paired_vs_eva"]["Overall"]; md.append("- %s: %+.1f [%+.1f, %+.1f], p=%.4f (arm-only %d / eva-only %d)" % (name, d["arm_minus_eva_pp"], d["ci95"][0], d["ci95"][1], d["mcnemar_p"], d["arm_only"], d["eva_only"]))
        for key, title in (("cohort", f"Leave-one-cohort-out (−{HOLDOUT_COHORT})"),):
            for split in ("test_public", "val"):
                h = out["splits"][split]["holdout"].get(key)
                if not h:
                    continue
                md += ["", f"## {title} — {split}", "", "| Cell | N | holdout model | EVA-Reason normal (trained with it) | Δ (pp), p |", "|---|---:|---:|---:|---|"]
                for c, n in h["cells_n"].items():
                    a = h["arm"]["accuracy"].get(c); e = h["eva_reference"]["accuracy"].get(c) if h["eva_reference"] else None; d = h["arm"]["paired_vs_eva"].get(c)
                    md.append("| %s | %d | %s | %s | %s |" % (c, n, ("%.1f (%d/%d)" % (a["acc"], a["correct"], a["n"])) if a else "—", ("%.1f" % e["acc"]) if e else "—",
                                                            ("%+.1f, p=%.4f" % (d["arm_minus_eva_pp"], d["mcnemar_p"])) if d else "—"))
                b = h["arm"]["behaviour"]
                md.append("")
                md.append("Behaviour on the held-out L3 items (holdout model): " + json.dumps(b.get("L3", {})))
        va = out["splits"]["val"]["arms"]
        if va:
            md += ["", "## VAL (frozen; reporting only — nothing was selected on it)", "", "| Row | Overall | L3 | L3 lenient | Answer rate L3 | n |", "|---|---:|---:|---:|---:|---:|"]
            for name, tag, ck, kind in ROWS:
                a = va.get(tag)
                if a and "L3" in a["accuracy"]:
                    md.append("| %s | %.1f | %.1f | %.1f | %s | %d |" % (name, a["accuracy"]["Overall"]["acc"], a["accuracy"]["L3"]["acc"], a["accuracy"]["L3"]["acc_lenient"], a["behaviour"].get("L3", {}).get("answer_rate", "—"), a["n_scored"]))
        md += ["", "## Provenance", ""]
        for name, tag, ck, kind in ROWS + [(n, t, c, "episodic") for n, t, c in HOLDOUT_ROWS]:
            a = sp["arms"].get(tag) or (sp["holdout"].get("cohort", {}).get("arm") if tag.endswith("cohort") else None)
            if a:
                md.append(f"- **{name}** — tag `{tag}`; checkpoint `{a['checkpoint']}` adapter sha256 `{a['adapter_sha256']}`; training config {json.dumps(a['training_config'])[:300]}; artifacts " +
                          ", ".join(f"`{p}` {h[:12]}" for p, h in a["artifact_sha256"].items()))
        md += ["- Data manifest: `data/v2/ablation/rev/manifest.json` (holdout definitions, dataset hashes, blank panel sha256 " + out["data_manifest"]["files"]["blank_panel"]["sha256"][:16] + ")",
               "- Code sha256: " + ", ".join(f"`{p}` {h[:12]}" for p, h in out["code_sha256"].items()), ""]
        (OUT_RES / "ablations.md").write_text("\n".join(md) + "\n")
        log.info("\n" + "\n".join(md[:30]))


if __name__ == "__main__":
    main()
