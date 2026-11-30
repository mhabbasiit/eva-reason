#!/usr/bin/env python
"""Statistics: subject-cluster uncertainty and a Holm multiple-comparison audit.

    PYTHONPATH=src python -m v2.paper.rev_stats

Reads ONLY the existing per-item test_public prediction files (canonical strict scoring,
as already reported); writes results/v2/paper/rev/cluster_stats.{md,json}. Nothing existing
is overwritten.

Subject-cluster analysis (per comparison, per cell): items are grouped by the frozen
manifest's `subject_hash`; (a) a cluster bootstrap resamples SUBJECTS with replacement
(4,000 resamples, seed 0, percentile 95% CI of the accuracy difference computed over all
items of the sampled subjects); (b) a subject-level paired sign-flip test: d_s = sum over
the subject's items of (correct_A - correct_B); T = sum_s d_s; the signs of d_s are flipped
at random (20,000 Monte-Carlo flips, seed 0; exact enumeration when <= 16 subjects);
two-sided p = P(|T*| >= |T|), with the observed statistic counted (add-one estimate).
The item-level exact McNemar p and item bootstrap CI are recomputed alongside for
reference and are identical to the published ones.

Holm audit: across ALL nine EVA-Reason vs Tool-ON comparison-model L3 tests (and,
separately, the nine Overall tests), using exact McNemar p-values recomputed from the
stored discordant counts (no rounding).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import random

from v2.data.items import read_jsonl
from v2.eval.frontier_baseline import OUT, frozen_split
from v2.paper.rev_common import EVA_TAG, OUT_RES
from v2.paper.tables import boot, mcnemar
from v2.paths import ITEMS, rel

MODELS = [("Claude Sonnet 5", "claude_sonnet5"), ("Gemini 2.5 Pro", "gemini"), ("GPT-5.5", "gpt55"), ("Claude Sonnet 4.6", "claude"),
          ("Claude Opus 5", "claude_opus5"), ("Gemini 2.5 Flash", "gemini_flash"), ("GPT-4o", "gpt4o"),
          ("Llama-4 Maverick", "llama4_maverick"), ("MedGemma-4B-IT", "medgemma_4b")]
HEADLINE = {"claude_sonnet5", "gemini", "gpt55", "claude"}
N_BOOT, N_FLIP, SEED = 4000, 20000, 0


def load(p):
    return {json.loads(l)["item_id"]: json.loads(l) for l in p.open()}


def cluster_boot(ids, a, b, subj):
    groups = {}
    for i in ids:
        groups.setdefault(subj[i], []).append(a[i] - b[i])
    S = list(groups.values()); rng = random.Random(SEED); m = len(S); s = []
    for _ in range(N_BOOT):
        tot = n = 0
        for _ in range(m):
            g = S[rng.randrange(m)]; tot += sum(g); n += len(g)
        s.append(tot / n)
    s.sort(); return [round(100 * s[int(0.025 * N_BOOT)], 1), round(100 * s[int(0.975 * N_BOOT)], 1)], m


def sign_flip(ids, a, b, subj):
    groups = {}
    for i in ids:
        groups[subj[i]] = groups.get(subj[i], 0) + (a[i] - b[i])
    d = [v for v in groups.values() if v != 0]; T = abs(sum(d)); m = len(d)
    if m == 0:
        return 1.0, "exact", 0
    if m <= 16:
        cnt = sum(1 for signs in itertools.product((1, -1), repeat=m) if abs(sum(s * x for s, x in zip(signs, d))) >= T)
        return cnt / 2 ** m, "exact", m
    rng = random.Random(SEED); cnt = 0
    for _ in range(N_FLIP):
        if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= T:
            cnt += 1
    return (cnt + 1) / (N_FLIP + 1), "monte-carlo", m


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i]); adj = [None] * len(pvals); running = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (len(pvals) - rank) * pvals[i]); running = max(running, v); adj[i] = running
    return adj


def compare(name, ids, A, B, subj):
    a = {i: int(bool(A[i]["correct"])) for i in ids}; b = {i: int(bool(B[i]["correct"])) for i in ids}
    x = sum(1 for i in ids if a[i] and not b[i]); y = sum(1 for i in ids if b[i] and not a[i])
    lo, hi = boot(ids, a, b); clo, m = cluster_boot(ids, a, b, subj); p_flip, kind, m_nz = sign_flip(ids, a, b, subj)
    return {"n_items": len(ids), "n_subjects": m, "acc_A": round(100 * sum(a.values()) / len(ids), 1), "acc_B": round(100 * sum(b.values()) / len(ids), 1),
            "delta_pp": round(100 * (sum(a.values()) - sum(b.values())) / len(ids), 1), "discordant_A_only": x, "discordant_B_only": y,
            "item_mcnemar_p_exact": mcnemar(x, y), "item_boot_ci95": [round(lo, 1), round(hi, 1)],
            "subject_boot_ci95": clo, "subject_signflip_p": p_flip, "subject_signflip_method": kind, "n_subjects_with_nonzero_diff": m_nz}


def main() -> None:
    OUT_RES.mkdir(parents=True, exist_ok=True)
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    pairs, bad = frozen_split("test_public"); assert not bad
    prim = sorted(it.item_id for it, _ in pairs if it.answer_space); frz = {it.item_id: fr for it, fr in pairs}
    subj = {i: frz[i]["subject_hash"] for i in prim}; lvl = {i: frz[i]["depth"]["level"][:2] for i in prim}
    cells = {"Overall": prim, "L3": [i for i in prim if lvl[i] == "L3"]}
    E = load(OUT / f"{EVA_TAG}_test_public_predictions.canon.jsonl")
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "split": "test_public (frozen), closed items", "cells_n": {k: len(v) for k, v in cells.items()},
           "n_subjects": {k: len({subj[i] for i in v}) for k, v in cells.items()}, "items_per_subject_L3": None,
           "method": __doc__.strip(), "eva_vs_toolon": {}, "toolon_vs_tooloff": {}, "holm": {}, "artifacts": {}}
    from collections import Counter
    c = Counter(subj[i] for i in cells["L3"]); out["items_per_subject_L3"] = {"mean": round(sum(c.values()) / len(c), 2), "max": max(c.values()), "n_subjects": len(c)}
    for name, tag in MODELS:
        p = OUT / f"{tag}_test_public_predictions.canon.jsonl"
        if not p.exists():
            continue
        M = load(p); out["artifacts"][rel(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        out["eva_vs_toolon"][name] = {cell: compare(name, [i for i in ids if i in M and i in E], E, M, subj) for cell, ids in cells.items()}
    for name, tag in MODELS:
        pon = OUT / f"{tag}_test_public_predictions.canon.jsonl"; poff = OUT / f"{tag}_tooloff_test_public_predictions.jsonl"
        if not pon.exists() or not poff.exists():
            continue
        ON, OFF = load(pon), load(poff); OFF = {i: r for i, r in OFF.items() if not r.get("backend_failed")}
        out["artifacts"][rel(poff)] = hashlib.sha256(poff.read_bytes()).hexdigest()
        out["toolon_vs_tooloff"][name] = {cell: compare(name, [i for i in ids if i in ON and i in OFF], ON, OFF, subj) for cell, ids in cells.items()}
    for cell in cells:
        names = [n for n, _ in MODELS if n in out["eva_vs_toolon"]]
        raw = [out["eva_vs_toolon"][n][cell]["item_mcnemar_p_exact"] for n in names]; adj = holm(raw)
        out["holm"][cell] = {n: {"delta_pp": out["eva_vs_toolon"][n][cell]["delta_pp"], "raw_p": r, "holm_p": a, "significant_0.05_after_holm": a < 0.05} for n, r, a in zip(names, raw, adj)}
    (OUT_RES / "cluster_stats.json").write_text(json.dumps(out, indent=1) + "\n")
    f = lambda p: ("%.2e" % p) if p < 1e-3 else ("%.4f" % p)
    md = [f"# Subject-cluster uncertainty and Holm audit — frozen test_public (closed items; Overall n={len(prim)}, L3 n={len(cells['L3'])}; "
          f"subjects: Overall {out['n_subjects']['Overall']}, L3 {out['n_subjects']['L3']}; L3 items per subject mean {out['items_per_subject_L3']['mean']}, max {out['items_per_subject_L3']['max']})", "",
          "Item-level numbers reproduce the published ones (exact two-sided McNemar; item bootstrap 4,000/seed 0). Subject-cluster CI: 4,000 bootstrap resamples of subjects (seed 0), percentile. "
          "Subject sign-flip: paired permutation of per-subject summed differences, two-sided (20,000 Monte-Carlo flips, seed 0; exact when <= 16 subjects).", "",
          "## EVA-Reason minus comparison model, Tool-ON", "",
          "| Model | Cell | EVA | Model | Δ (pp) | item 95% CI | McNemar p (item) | subject-cluster 95% CI | sign-flip p (subject) | subjects |", "|---|---|---:|---:|---:|---|---:|---|---:|---:|"]
    for name in out["eva_vs_toolon"]:
        for cell in ("L3", "Overall"):
            r = out["eva_vs_toolon"][name][cell]; star = " **(headline)**" if [t for n, t in MODELS if n == name][0] in HEADLINE and cell == "L3" else ""
            md.append("| %s%s | %s | %.1f | %.1f | %+.1f | [%+.1f, %+.1f] | %s | [%+.1f, %+.1f] | %s | %d |" % (name, star, cell, r["acc_A"], r["acc_B"], r["delta_pp"], *r["item_boot_ci95"], f(r["item_mcnemar_p_exact"]), *r["subject_boot_ci95"], f(r["subject_signflip_p"]), r["n_subjects"]))
    md += ["", "## Tool-ON minus Tool-OFF, same model", "", "| Model | Cell | ON | OFF | Δ (pp) | item 95% CI | McNemar p (item) | subject-cluster 95% CI | sign-flip p (subject) | subjects |", "|---|---|---:|---:|---:|---|---:|---|---:|---:|"]
    for name in out["toolon_vs_tooloff"]:
        for cell in ("L3", "Overall"):
            r = out["toolon_vs_tooloff"][name][cell]
            md.append("| %s | %s | %.1f | %.1f | %+.1f | [%+.1f, %+.1f] | %s | [%+.1f, %+.1f] | %s | %d |" % (name, cell, r["acc_A"], r["acc_B"], r["delta_pp"], *r["item_boot_ci95"], f(r["item_mcnemar_p_exact"]), *r["subject_boot_ci95"], f(r["subject_signflip_p"]), r["n_subjects"]))
    for cell in ("L3", "Overall"):
        md += ["", f"## Holm correction across all nine EVA-Reason vs Tool-ON model tests — {cell}", "", "| Model | Δ (pp, EVA − model) | raw exact McNemar p | Holm-adjusted p | significant at 0.05 after Holm |", "|---|---:|---:|---:|---|"]
        for n, r in sorted(out["holm"][cell].items(), key=lambda kv: kv[1]["raw_p"]):
            md.append("| %s | %+.1f | %s | %s | %s |" % (n, r["delta_pp"], f(r["raw_p"]), f(r["holm_p"]), "yes" if r["significant_0.05_after_holm"] else "no"))
    md += ["", "Artifacts (sha256): " + ", ".join(f"`{k}` {v[:12]}" for k, v in out["artifacts"].items()), ""]
    (OUT_RES / "cluster_stats.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
