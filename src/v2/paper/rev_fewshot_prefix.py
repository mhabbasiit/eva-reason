#!/usr/bin/env python
"""3-shot x uniform option-prefix leniency, from stored predictions only (no model calls).

    PYTHONPATH=src python -m v2.paper.rev_fewshot_prefix
"""
from __future__ import annotations

import json

from v2.data.items import read_jsonl
from v2.eval.frontier_baseline import OUT, frozen_split
from v2.paper.rev_common import EVA_TAG, OUT_RES, sha
from v2.paper.rev_fewshot import ARMS
from v2.paper.rev_stats import compare
from v2.paper.tables import lenient_ok
from v2.paths import ITEMS, rel

RES = OUT_RES / "fewshot_prefix"


def load(p):
    return {r["item_id"]: r for r in map(json.loads, open(p))}


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    pairs, bad = frozen_split("test_public"); assert not bad
    test = {it.item_id: it for it, _ in pairs}; frz = {it.item_id: fr for it, fr in pairs}
    l3 = sorted(i for i in test if test[i].answer_space and frz[i]["depth"]["level"].startswith("L3"))
    assert len(l3) == 225, len(l3)
    subj = {i: frz[i]["subject_hash"] for i in l3}

    def scored(path):
        P = load(path); assert set(l3) <= set(P), (path, len(set(l3) - set(P)))
        raw = lambda r: r.get("raw_final_answer", r["final_answer"])
        S = {i: {"correct": bool(P[i]["correct"])} for i in l3}
        L = {i: {"correct": lenient_ok(raw(P[i]), items[i].gold_answer, items[i].answer_space)} for i in l3}
        return P, S, L

    files = {"EVA-Reason": OUT / f"{EVA_TAG}_test_public_predictions.canon.jsonl"}
    for arm, name in ARMS.items():
        files[f"{name} | zero-shot"] = OUT / f"{arm}_test_public_predictions.canon.jsonl"
        files[f"{name} | 3-shot"] = OUT / f"{arm}_fs3_test_public_predictions.canon.jsonl"
    R = {k: scored(p) for k, p in files.items()}
    _, ES, EL = R["EVA-Reason"]
    acc = lambda C: round(100 * sum(C[i]["correct"] for i in l3) / len(l3), 1)

    out = {"n_L3": len(l3), "method": __doc__.strip(), "artifacts_sha256": {rel(p): sha(p) for p in files.values()}, "models": {}}
    for k, (P, S, L) in R.items():
        up = [i for i in l3 if L[i]["correct"] and not S[i]["correct"]]; down = [i for i in l3 if S[i]["correct"] and not L[i]["correct"]]
        m = {"strict": acc(S), "prefix": acc(L), "format_only_gains": len(up), "format_only_losses": len(down),
             "format_only_items": [{"item_id": i, "raw_final_answer": P[i].get("raw_final_answer", P[i]["final_answer"]),
                                    "gold": items[i].gold_answer, "strict": S[i]["correct"], "prefix": L[i]["correct"]} for i in up + down]}
        if k != "EVA-Reason":
            m["eva_minus_model_strict"] = compare(k, l3, ES, S, subj)
            m["eva_minus_model_prefix"] = compare(k, l3, EL, L, subj)
        out["models"][k] = m
    (RES / "results.json").write_text(json.dumps(out, indent=1) + "\n")

    f = lambda p: ("%.2e" % p) if p < 1e-3 else ("%.3f" % p)
    md = ["# 3-shot + option-prefix leniency — L3 test_public (225 items), stored predictions only", "",
          "| Model | condition | strict L3 | prefix L3 | format-only +/− | EVA − model, strict: Δ [subject 95% CI], p | EVA − model, prefix: Δ [subject 95% CI], p | discordant (prefix) EVA/model |",
          "|---|---|---:|---:|---|---|---|---|"]
    e = out["models"]["EVA-Reason"]
    md.append("| EVA-Reason | — | %.1f | %.1f | +%d/−%d | — | — | — |" % (e["strict"], e["prefix"], e["format_only_gains"], e["format_only_losses"]))
    for k, m in out["models"].items():
        if k == "EVA-Reason":
            continue
        name, cond = k.split(" | ")
        a, b = m["eva_minus_model_strict"], m["eva_minus_model_prefix"]
        md.append("| %s | %s | %.1f | %.1f | +%d/−%d | %+.1f [%+.1f, %+.1f], p=%s | %+.1f [%+.1f, %+.1f], p=%s | %d/%d |" % (
            name, cond, m["strict"], m["prefix"], m["format_only_gains"], m["format_only_losses"],
            a["delta_pp"], *a["subject_boot_ci95"], f(a["subject_signflip_p"]),
            b["delta_pp"], *b["subject_boot_ci95"], f(b["subject_signflip_p"]), b["discordant_A_only"], b["discordant_B_only"]))
    md += ["", "p = subject-cluster sign-flip; item-level McNemar in results.json. Prefix = uniform option-prefix leniency (answer begins with exactly one option verbatim), applied to every model including EVA-Reason.",
           "", "Artifacts (sha256): " + ", ".join(f"`{p}` {h[:12]}" for p, h in out["artifacts_sha256"].items()), ""]
    (RES / "results.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
