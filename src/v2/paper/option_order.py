#!/usr/bin/env python
"""Option-order perturbation of the L3 multiple-choice items (supplementary).

    PYTHONPATH=src python -m v2.paper.option_order build                         # manifest + checks, no model call
    PYTHONPATH=src python -m v2.paper.option_order run --model eva    --device cuda:0
    PYTHONPATH=src python -m v2.paper.option_order run --model static --device cuda:1
    PYTHONPATH=src python -m v2.paper.option_order report
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict

from v2.paper.rev_common import CKPT, EVA_ADAPTER, EVA_TAG, FAMILY_CLUSTERS, sha
from v2.paths import ITEMS, ROOT, rel

OUT = ROOT / "results/v2/paper/rev/option_composition"
MANIFEST, MANIFEST_SHA = OUT / "manifest.json", OUT / "manifest.sha256"
STATIC_ADAPTER = CKPT / "eva-rev-required-sft/best"
MODELS = {"eva": ("EVA-Reason", "toolon", EVA_ADAPTER, "qwen_abl_raw_optorder", EVA_TAG),
          "static": ("Static Relevant-Evidence", "required", STATIC_ADAPTER, "qwen_rev_required_optorder", "qwen_rev_required")}
FORM = {q: (fam, q) for fam, v in FAMILY_CLUSTERS.items() for _, _, q in v}


def base_items():
    from v2.eval.frontier_baseline import frozen_split
    pairs, bad = frozen_split("test_public"); assert not bad
    l3 = [(it, fr) for it, fr in pairs if it.answer_space and fr["depth"]["level"].startswith("L3")]
    mcq = [(it, fr) for it, fr in l3 if it.question_type == "MCQ"]
    return l3, mcq


def derangement(item_id: str, opts: list) -> list:
    n = len(opts)
    D = sorted(p for p in itertools.permutations(range(n)) if all(p[i] != i for i in range(n)))
    k = int(hashlib.sha256(f"option-order|{item_id}".encode()).hexdigest(), 16) % len(D)
    return [opts[j] for j in D[k]]


def build() -> None:
    from v2.data.failure_audit import PRESENT, option_status
    from v2.data.items import read_jsonl
    OUT.mkdir(parents=True, exist_ok=True)
    assert not MANIFEST.exists(), "manifest already frozen; not rebuilding"
    l3, mcq = base_items()
    allit = list(read_jsonl(ITEMS / "items_v1.jsonl"))
    train = [i for i in allit if i.benchmark_split == "train"]
    tr_sets, tr_orders, pool = defaultdict(set), defaultdict(set), defaultdict(set)
    for i in allit:
        if i.question_type == "MCQ" and i.answer_space and i.asked() in FORM:
            pool[i.asked()].update(i.answer_space)
    for i in train:
        if i.question_type == "MCQ" and i.answer_space and i.asked() in FORM:
            tr_sets[i.asked()].add(frozenset(i.answer_space)); tr_orders[i.asked()].add(tuple(i.answer_space))
    rows, checks = {}, Counter()
    for it, fr in mcq:
        q = it.asked(); assert q in FORM, q
        orig = list(it.answer_space); new = derangement(it.item_id, orig)
        g = str(it.gold_answer)
        c = {"same_option_multiset": sorted(new) == sorted(orig), "options_distinct": len(set(new)) == len(new),
             "gold_exactly_once": sum(o == g for o in new) == 1, "gold_moved": new.index(g) != orig.index(g),
             "no_option_kept_position": all(a != b for a, b in zip(orig, new)), "question_unchanged": q == fr["question"],
             "gold_unchanged": g == str(fr["gold_answer"])}
        assert all(c.values()), (it.item_id, c)
        checks.update(k for k, v in c.items() if v)
        rows[it.item_id] = {"form": FORM[q][0], "question": q, "original_options": orig, "options": new, "gold": g,
                            "gold_pos_original": orig.index(g), "gold_pos_perturbed": new.index(g),
                            "option_set_in_train": frozenset(new) in tr_sets[q], "ordered_options_in_train": tuple(new) in tr_orders[q],
                            "type": "position_only"}
    rec = {}
    for q, (fam, _) in FORM.items():
        mine = [r for r in rows.values() if r["question"] == q]
        rec[q] = {"family": fam, "n_items": len(mine), "pool_size": len(pool[q]), "distinct_option_sets_in_benchmark": len({s for s in tr_sets[q]} | {frozenset(r["original_options"]) for r in mine})}
    not_present = [(it, fr) for it, fr in mcq if "NOT present" in it.asked()]
    supported = 0
    for it, _ in not_present:
        cand = [o for o in pool[it.asked()] if o not in it.answer_space]
        supported += any(option_status(it, o)[0] == PRESENT for o in cand)
    man = {"experiment": "option-order perturbation (supplementary)", "split": "test_public", "seed_rule": "derangement index = sha256('option-order|'+item_id) mod D",
           "n_l3_closed": len(l3), "n_l3_yn_excluded": len(l3) - len(mcq), "n_items": len(rows), "items": rows}
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    MANIFEST_SHA.write_text(f"{sha(MANIFEST)}  {rel(MANIFEST)}\n")
    chk = {"per_item_checks_passed": dict(checks), "n_items": len(rows),
           "eligibility": {"L3_closed": len(l3), "YN_excluded": len(l3) - len(mcq), "MCQ_eligible": len(mcq),
                           "by_form": dict(Counter(r["form"] + " | " + r["question"] for r in rows.values()))},
           "novelty": {"option_set_in_train": sum(r["option_set_in_train"] for r in rows.values()),
                       "ordered_options_in_train": sum(r["ordered_options_in_train"] for r in rows.values()),
                       "ordered_options_absent_from_train": sum(not r["ordered_options_in_train"] for r in rows.values())},
           "gold_position_original": dict(Counter(r["gold_pos_original"] for r in rows.values())),
           "gold_position_perturbed": dict(Counter(r["gold_pos_perturbed"] for r in rows.values())),
           "distractor_recombination_feasibility": {"per_form": rec, "not_present_items": len(not_present),
                                                    "not_present_items_with_an_evidence_supported_replacement": supported},
           "manifest_sha256": sha(MANIFEST)}
    (OUT / "checks.json").write_text(json.dumps(chk, indent=1) + "\n")
    print(json.dumps({k: chk[k] for k in ("n_items", "eligibility", "novelty", "gold_position_original", "gold_position_perturbed")}, indent=1))
    print(json.dumps(chk["distractor_recombination_feasibility"], indent=1)); print("manifest", chk["manifest_sha256"])


def perturbed_pairs():
    assert MANIFEST_SHA.read_text().split()[0] == sha(MANIFEST), "manifest changed after freezing"
    man = json.loads(MANIFEST.read_text())["items"]
    _, mcq = base_items()
    out = []
    for it, fr in mcq:
        r = man[it.item_id]; assert r["original_options"] == list(it.answer_space)
        out.append((dataclasses.replace(it, options=list(r["options"]), answer_space=list(r["options"])),
                    dict(fr, options=list(r["options"]), answer_space=list(r["options"]))))
    assert len(out) == len(man) == 199
    return out


def run(model: str, device: str) -> None:
    import v2.paper.rev_eval as RE
    name, mode, adapter, tag, _ = MODELS[model]
    P = perturbed_pairs()
    cfg_p = OUT / f"config_{model}.json"
    if not cfg_p.exists():
        cfg_p.write_text(json.dumps({"model": name, "checkpoint": rel(adapter), "adapter_sha256": sha(adapter / "adapter_model.safetensors"),
                                     "mode": f"rev_eval --mode {mode} (unchanged)", "tag": tag, "manifest_sha256": sha(MANIFEST),
                                     "n_items": len(P), "decoding": "greedy", "runs": 1, "device": device}, indent=1) + "\n")
    RE.frozen_split = lambda _: (P, [])
    RE.OUT = OUT
    sys.argv = ["rev_eval", "--mode", mode, "--tag", tag, "--adapter", str(adapter), "--split", "test_public", "--device", device]
    RE.main()


def report() -> None:
    from v2.eval.canonical import score_canonical
    from v2.eval.frontier_baseline import OUT as BASE
    from v2.paper.rev_stats import compare, holm
    P = perturbed_pairs(); man = json.loads(MANIFEST.read_text())["items"]
    IT = {it.item_id: it for it, _ in P}; ids = sorted(IT); subj = {i: IT[i].subject_id for i in ids}
    forms = sorted({man[i]["form"] for i in ids})
    C = {}
    for m, (name, _, _, tag, orig_tag) in MODELS.items():
        pp = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{tag}_test_public_predictions.jsonl").open()}
        po = {json.loads(l)["item_id"]: json.loads(l) for l in (BASE / f"{orig_tag}_test_public_predictions.jsonl").open()}
        assert set(ids) <= set(pp) and set(ids) <= set(po), m
        C[(m, "perturbed")] = {i: {"correct": bool(score_canonical(pp[i].get("final_answer"), IT[i].gold_answer, IT[i].answer_space)),
                                   "no_final": pp[i].get("final_answer") is None} for i in ids}
        C[(m, "original")] = {i: {"correct": bool(score_canonical(po[i].get("final_answer"), IT[i].gold_answer, man[i]["original_options"]))} for i in ids}
    groups = {"All (199)": ids, **{f: [i for i in ids if man[i]["form"] == f] for f in forms},
              **{f"  {q}": [i for i in ids if man[i]["question"] == q] for q in sorted({man[i]["question"] for i in ids})}}
    res = {"experiment": "option-order perturbation (supplementary); position-only", "manifest_sha256": sha(MANIFEST), "n": len(ids),
           "no_final": {m: sum(C[(m, "perturbed")][i]["no_final"] for i in ids) for m in MODELS}, "groups": {}}
    for g, mem in groups.items():
        acc = {f"{MODELS[m][0]} {v}": round(100 * sum(C[(m, v)][i]["correct"] for i in mem) / len(mem), 1) for m in MODELS for v in ("original", "perturbed")}
        d = {"n": len(mem), "acc": acc}
        cs = {"EVA − Static (perturbed)": compare(g, mem, C[("eva", "perturbed")], C[("static", "perturbed")], subj),
              "EVA perturbed − original": compare(g, mem, C[("eva", "perturbed")], C[("eva", "original")], subj),
              "Static perturbed − original": compare(g, mem, C[("static", "perturbed")], C[("static", "original")], subj)}
        hp = holm([c["subject_signflip_p"] for c in cs.values()])
        d["paired"] = {k: {"delta_pp": c["delta_pp"], "ci95": c["subject_boot_ci95"], "signflip_p": c["subject_signflip_p"], "mcnemar_p": c["item_mcnemar_p_exact"],
                           "holm_p_3": p, "discordant": [c["discordant_A_only"], c["discordant_B_only"]]} for (k, c), p in zip(cs.items(), hp)}
        res["groups"][g] = d
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    md = ["| Group | n | EVA orig | EVA perturbed | Static orig | Static perturbed | EVA − Static (perturbed) [95% CI], p | EVA Δ (pert − orig) | Static Δ (pert − orig) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for g, d in res["groups"].items():
        a, p = d["acc"], d["paired"]
        f = lambda k: f"{p[k]['delta_pp']:+.1f} {p[k]['ci95']}, p={p[k]['signflip_p']:.3g}"
        md.append(f"| {g} | {d['n']} | {a['EVA-Reason original']} | {a['EVA-Reason perturbed']} | {a['Static Relevant-Evidence original']} | {a['Static Relevant-Evidence perturbed']} | {f('EVA − Static (perturbed)')} | {f('EVA perturbed − original')} | {f('Static perturbed − original')} |")
    md.append(f"\np = subject-cluster sign-flip; McNemar and Holm (3 contrasts) in results.json. Manifest sha256 {res['manifest_sha256'][:16]}…; no-final: {res['no_final']}.")
    (OUT / "results.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "run", "report"])
    ap.add_argument("--model", choices=sorted(MODELS)); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    {"build": build, "run": lambda: run(a.model, a.device), "report": report}[a.cmd]()
