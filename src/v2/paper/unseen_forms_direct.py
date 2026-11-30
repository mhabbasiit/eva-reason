#!/usr/bin/env python
"""Direct-SFT on the L3 unseen question forms (test_public), against the finalized EVA-Reason run.

    PYTHONPATH=src python -m v2.paper.unseen_forms_direct run --device cuda:0
    PYTHONPATH=src python -m v2.paper.unseen_forms_direct report

Items: exactly the 164 test_public items of v2.paper.unseen_forms (same item ids, questions, option
order, gold). Model: the frozen Direct-SFT checkpoint `eva-rev-direct-sft/best` (Qwen2.5-VL-3B),
evaluated by v2.paper.rev_eval in its `direct` mode (Tool-OFF prompt, one greedy call), unchanged.
Scoring: score_canonical. EVA-Reason predictions are read from the finalized unseen-forms run.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from v2.paper.rev_common import CKPT, sha
from v2.paths import ROOT, rel

OUT = ROOT / "results/v2/paper/rev/unseen_forms_direct_sft"
ADAPTER = CKPT / "eva-rev-direct-sft/best"
TAG, LABEL = "qwen_rev_direct_unseen", "test_public"


def items():
    from v2.paper.unseen_forms import pairs
    P = pairs("test_public")
    assert len(P) == 164, len(P)
    return P


def run(device: str) -> None:
    import v2.paper.rev_eval as RE
    OUT.mkdir(parents=True, exist_ok=True)
    P = items()
    cfg = {"items": "v2.paper.unseen_forms.pairs('test_public')", "n_items": len(P),
           "items_sha256": sha(ROOT / "results/v2/paper/rev/unseen_forms/items.json"),
           "checkpoint": rel(ADAPTER), "adapter_sha256": sha(ADAPTER / "adapter_model.safetensors"),
           "mode": "rev_eval --mode direct (unchanged)", "decoding": "greedy", "runs": 1, "device": device}
    if not (OUT / "config.json").exists():
        (OUT / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    RE.frozen_split = lambda _: (P, [])
    RE.OUT = OUT
    sys.argv = ["rev_eval", "--mode", "direct", "--tag", TAG, "--adapter", str(ADAPTER), "--split", LABEL, "--device", device]
    RE.main()


def report() -> None:
    from v2.eval.canonical import score_canonical
    from v2.paper.rev_stats import compare
    from v2.paper.unseen_forms import FORMS, SPLITS
    P = items(); IT = {it.item_id: it for it, _ in P}; FORM = {it.item_id: fr["category"][-2:] for it, fr in P}
    ids = sorted(IT); subj = {i: IT[i].subject_id for i in ids}
    dpred = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{TAG}_{LABEL}_predictions.jsonl").open()}
    assert set(ids) == set(dpred), "Direct-SFT run incomplete"
    epred = {}
    for form, (_, d, tag, label) in SPLITS["test_public"]["forms"].items():
        for l in (d / f"{tag}_{label}_predictions.jsonl").open():
            r = json.loads(l)
            if r["item_id"] in IT and FORM[r["item_id"]] == form:
                epred[r["item_id"]] = r
    assert set(ids) == set(epred)
    ok = lambda pr, i: bool(score_canonical(pr[i].get("final_answer"), IT[i].gold_answer, IT[i].answer_space))
    C = {"EVA-Reason": {i: {"correct": ok(epred, i)} for i in ids}, "Direct-SFT": {i: {"correct": ok(dpred, i)} for i in ids}}
    res = {"status": "supplementary; Direct-SFT evaluated once on the finalized unseen-form test items",
           "checkpoint": rel(ADAPTER), "adapter_sha256": sha(ADAPTER / "adapter_model.safetensors"), "n": len(ids),
           "direct_no_final": sum(dpred[i].get("final_answer") is None for i in ids),
           "direct_answers_outside_options": sum(dpred[i].get("canonical_final_answer") is None for i in ids), "groups": {}}
    md = ["| Form | n | Majority | Direct-SFT | EVA-Reason | EVA − Direct pp [95% CI] | sign-flip p | McNemar p |", "|---|---|---|---|---|---|---|---|"]
    for g in (*FORMS, "All"):
        mem = ids if g == "All" else [i for i in ids if FORM[i] == g]
        if g == "All":
            maj = sum(Counter(IT[i].gold_answer for i in ids if FORM[i] == f).most_common(1)[0][1] for f in FORMS)
        else:
            maj = Counter(IT[i].gold_answer for i in mem).most_common(1)[0][1]
        c = compare(g, mem, C["EVA-Reason"], C["Direct-SFT"], subj)
        acc = {m: round(100 * sum(C[m][i]["correct"] for i in mem) / len(mem), 1) for m in C}
        d = {"n": len(mem), "majority_pct": round(100 * maj / len(mem), 1), "acc": acc, "delta_pp": c["delta_pp"], "ci95": c["subject_boot_ci95"],
             "signflip_p": c["subject_signflip_p"], "mcnemar_p": c["item_mcnemar_p_exact"], "discordant_eva_only_direct_only": [c["discordant_A_only"], c["discordant_B_only"]],
             "direct_answer_distribution": dict(Counter(str(dpred[i].get("final_answer")) for i in mem))}
        res["groups"][g] = d
        md.append(f"| {g} | {len(mem)} | {d['majority_pct']} | {acc['Direct-SFT']} | {acc['EVA-Reason']} | {c['delta_pp']:+.1f} {c['subject_boot_ci95']} | {c['subject_signflip_p']:.3g} | {c['item_mcnemar_p_exact']:.3g} |")
    md.append("\nMajority for All = sum over forms of each form's majority answer (per-form majority baseline).")
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n"); (OUT / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)); print(json.dumps({k: res[k] for k in ("direct_no_final", "direct_answers_outside_options")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "report"]); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    run(a.device) if a.cmd == "run" else report()
