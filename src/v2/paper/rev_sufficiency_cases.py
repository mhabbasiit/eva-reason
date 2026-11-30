#!/usr/bin/env python
"""Qualitative dossier."""
from __future__ import annotations

import collections
import datetime as dt
import json
import random

from v2.data.items import read_jsonl
from v2.data.sufficiency import analyse, concept_credit, keys_named, laterality_requirement
from v2.eval.frontier_baseline import OUT, frozen_split
from v2.paper.rev_common import OUT_RES, sha, template_of
from v2.paths import ITEMS, rel
from v2.util.logging import RunLogger

FAMS = ("Anatomy", "Reasoning", "Presence")
PLAN = {"qwen_abl_raw": {"Anatomy": 4, "Reasoning": 3, "Presence": 3},
        "claude_sonnet5": {"Anatomy": 3, "Reasoning": 3, "Presence": 2}}
NAME = {"qwen_abl_raw": "EVA-Reason", "claude_sonnet5": "Claude Sonnet 5"}


def load(p):
    return {json.loads(l)["item_id"]: json.loads(l) for l in p.open()}


def main() -> None:
    with RunLogger("rev_sufficiency_cases") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        pairs, bad = frozen_split("test_public"); assert not bad
        frz = {it.item_id: fr for it, fr in pairs}
        l3 = sorted(it.item_id for it, fr in pairs if it.answer_space and fr["depth"]["level"].startswith("L3"))

        tr_pairs, bad2 = frozen_split("train"); assert not bad2
        maj = collections.defaultdict(collections.Counter)
        gold_seen = collections.Counter()
        for it, fr in tr_pairs:
            maj[template_of(fr)][str(fr["gold_answer"])] += 1
            gold_seen[str(fr["gold_answer"]).strip().lower()] += 1
        for it, fr in pairs:                      # options that are never gold anywhere
            gold_seen[str(fr["gold_answer"]).strip().lower()] += 1

        out = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
               "definition": "C(s_final) is v2.data.sufficiency.analyse(...)['S'], unchanged; 'insufficient' means S < 1.0",
               "method": __doc__.strip(), "population": {}, "cases": []}

        pops = {}
        for tag in PLAN:
            P = load(OUT / f"{tag}_test_public_predictions.canon.jsonl")
            T = load(OUT / f"{tag}_test_public_trajectories.jsonl")
            pop = []
            cnt = collections.Counter()
            for i in l3:
                tr = T.get(i)
                if not tr or not tr.get("turns"):
                    continue
                an = analyse(items[i], tr)
                if not an["scorable"]:
                    cnt["not_scorable"] += 1; continue
                cnt["scorable"] += 1
                if an["S"] < 1.0:
                    cnt["S<1"] += 1
                    if P[i]["correct"]:
                        cnt["S<1_and_correct"] += 1; pop.append(i)
                    else:
                        cnt["S<1_and_wrong"] += 1
                elif P[i]["correct"]:
                    cnt["S=1_and_correct"] += 1
            pops[tag] = (P, T, pop)
            out["population"][NAME[tag]] = {**cnt, "by_family": dict(collections.Counter(items[i].category for i in pop)),
                                            "artifact_sha256": {rel(OUT / f"{tag}_test_public_predictions.canon.jsonl"): sha(OUT / f"{tag}_test_public_predictions.canon.jsonl"),
                                                                rel(OUT / f"{tag}_test_public_trajectories.jsonl"): sha(OUT / f"{tag}_test_public_trajectories.jsonl")}}

        for tag, plan in PLAN.items():
            P, T, pop = pops[tag]
            rng = random.Random(0)
            for fam, k in plan.items():
                cand = sorted(i for i in pop if items[i].category == fam)
                pick = sorted(rng.sample(cand, min(k, len(cand))))
                for i in pick:
                    it, tr, fr = items[i], T[i], frz[i]
                    an = analyse(it, tr)
                    seen, seen_norm = set(), set()
                    calls = []
                    for t in tr["turns"]:
                        if t["kind"] != "TOOL_CALL":
                            calls.append({"turn": t["index"], "kind": t["kind"], "thought": t.get("thought"),
                                          "answer": t.get("answer")})
                            continue
                        ok = t.get("outcome") == "ok"
                        if ok:
                            nk = keys_named(t.get("call") or ""); seen |= nk
                            if "normative_zscore" in (t.get("call") or "").lower():
                                seen_norm |= nk
                        calls.append({"turn": t["index"], "kind": "TOOL_CALL", "call": t.get("call"),
                                      "outcome": t.get("outcome"), "thought": t.get("thought"),
                                      "observation": t.get("observation")})
                    credit = {c: round(concept_credit(c, it, seen, seen_norm), 3) for c in an["R"]}
                    short = {c: {"credit": credit[c], "laterality_required": an["laterality"][c]} for c in an["R"] if credit[c] < 1.0}
                    tmpl = template_of(fr)
                    m = maj[tmpl].most_common(3)
                    opts = list(it.answer_space or [])
                    out["cases"].append({
                        "model": NAME[tag], "item_id": i, "family": fam, "question_type": fr["question_type"],
                        "cohort": fr["cohort"], "subject_hash": fr["subject_hash"],
                        "question": fr["question"], "options": opts, "gold": fr["gold_answer"],
                        "prediction": P[i]["final_answer"], "canonical_prediction": P[i].get("canonical_final_answer"),
                        "S_final": round(an["S"], 3), "required_concepts": an["R"], "per_concept_credit": credit,
                        "short_concepts": short, "evidence_role": an["role"],
                        "n_tool_calls": P[i].get("n_tool_calls"), "stop_reason": P[i].get("stop_reason"),
                        "trajectory": calls,
                        "options_never_gold_anywhere": [o for o in opts if gold_seen[str(o).strip().lower()] == 0],
                        "train_template_n": sum(maj[tmpl].values()), "train_template_majority": m,
                        "gold_equals_train_majority": bool(m) and str(fr["gold_answer"]) == m[0][0],
                        "train_majority_share": round(m[0][1] / sum(maj[tmpl].values()), 3) if m else None})

        (OUT_RES / "sufficiency_cases_dossier.json").write_text(json.dumps(out, indent=1) + "\n")
        log.info("population: " + json.dumps(out["population"], indent=1))
        log.info(f"{len(out['cases'])} cases -> {rel(OUT_RES / 'sufficiency_cases_dossier.json')}")
        md = []
        for c in out["cases"]:
            md += ["=" * 100, f"[{c['model']}] {c['item_id']}  {c['family']}/{c['question_type']}  {c['cohort']}  S={c['S_final']}",
                   f"Q: {c['question']}", f"Options: {c['options']}", f"Gold: {c['gold']}   Pred: {c['prediction']}",
                   f"R={c['required_concepts']}  credit={c['per_concept_credit']}  short={json.dumps(c['short_concepts'])}  role={c['evidence_role']}",
                   f"options never gold anywhere in the corpus: {c['options_never_gold_anywhere']}",
                   f"TRAIN template n={c['train_template_n']} majority={c['train_template_majority']} gold==majority: {c['gold_equals_train_majority']} share={c['train_majority_share']}",
                   "Trajectory:"]
            for t in c["trajectory"]:
                if t["kind"] == "TOOL_CALL":
                    md.append("  %d %-70s -> %s [%s]" % (t["turn"], t["call"], json.dumps(t["observation"], default=str)[:160], t["outcome"]))
                    md.append("      thought: %s" % (t["thought"] or "")[:300])
                else:
                    md.append("  %d FINAL answer=%r" % (t["turn"], t.get("answer")))
                    md.append("      thought: %s" % (t["thought"] or "")[:500])
            md.append("")
        (OUT_RES / "sufficiency_cases_dossier.txt").write_text("\n".join(md) + "\n")
        print("\n".join(md[:0]) or f"wrote {len(out['cases'])} cases")


if __name__ == "__main__":
    main()
