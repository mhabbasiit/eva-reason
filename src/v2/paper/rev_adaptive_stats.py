#!/usr/bin/env python
"""Matched statistical inference, EVA-Reason vs Static Relevant-Evidence, frozen L3 items."""
from __future__ import annotations

import collections
import csv
import datetime as dt
import json
import re

from v2.data.items import read_jsonl
from v2.data.sufficiency import concept_satisfied, keys_named, requirement
from v2.eval.frontier_baseline import OUT, frozen_split
from v2.paper.rev_common import OUT_RES, sha, template_of
from v2.paper.rev_required import planned_calls
from v2.tools.executor import execute
from v2.paper.rev_stats import compare
from v2.paths import ITEMS, rel
from v2.util.logging import RunLogger

CALL = re.compile(r"^\s*([A-Za-z_]\w*)\s*\((.*)\)\s*$", re.S)
ARG = re.compile(r"(\w+)\s*=\s*'([^']*)'|(\w+)\s*=\s*\"([^\"]*)\"")


def canon(text: str) -> str:
    """'tool(b=2,a=1)' -> 'tool(a=1,b=2)'."""
    m = CALL.match(text or "")
    if not m:
        return (text or "").strip()
    args = {}
    for a, b, c, d in ARG.findall(m.group(2)):
        args[a or c] = b if a else d
    return "%s(%s)" % (m.group(1), ",".join(f"{k}={args[k]}" for k in sorted(args)))


def canon_plan(calls) -> set:
    return {canon("%s(%s)" % (t, ",".join(f"{k}='{v}'" for k, v in sorted(a.items())))) for t, a in calls}


def satisfied(item, R, call_texts) -> set:
    seen, seen_norm = set(), set()
    for k in call_texts:
        named = keys_named(k); seen |= named
        if "normative_zscore" in k.lower():
            seen_norm |= named
    return {c for c in R if concept_satisfied(c, item, seen, seen_norm)}


def main() -> None:
    OUT_RES.mkdir(parents=True, exist_ok=True)
    with RunLogger("rev_adaptive_stats") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        pairs, bad = frozen_split("test_public"); assert not bad
        prim = sorted(it.item_id for it, _ in pairs if it.answer_space); frz = {it.item_id: fr for it, fr in pairs}
        subj = {i: frz[i]["subject_hash"] for i in prim}
        l3 = [i for i in prim if frz[i]["depth"]["level"].startswith("L3")]
        load = lambda p: {json.loads(l)["item_id"]: json.loads(l) for l in p.open()}
        pE, pET = OUT / "qwen_abl_raw_test_public_predictions.canon.jsonl", OUT / "qwen_abl_raw_test_public_trajectories.jsonl"
        pR, pRT = OUT / "qwen_rev_required_test_public_predictions.jsonl", OUT / "qwen_rev_required_test_public_trajectories.jsonl"
        E, ET, R_, RT = load(pE), load(pET), load(pR), load(pRT)

        out = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
               "scope": "frozen test_public L3, closed items", "n_L3": len(l3),
               "note": "Descriptive audit. No causal claim: the two systems differ in more than the acquisition policy is selected by, and item counts are small.",
               "method": __doc__.strip(),
               "artifacts": {rel(p): sha(p) for p in (pE, pET, pR, pRT)}}

        ids = [i for i in l3 if i in E and i in R_]
        out["inference"] = {"EVA-Reason vs Static Relevant-Evidence (L3)": compare("static", ids, E, R_, subj)}
        allids = [i for i in prim if i in E and i in R_]
        out["inference"]["EVA-Reason vs Static Relevant-Evidence (Overall)"] = compare("static", allids, E, R_, subj)

        rows = []
        cells = collections.Counter()
        for i in l3:
            calls, Rq = planned_calls(items[i])
            plan = canon_plan(calls)
            retrieved = RT[i]["evidence_stats"]["retrieved"]
            ok_plan = [canon("%s(%s)" % (t, ",".join(f"{k}='{v}'" for k, v in sorted(a.items()))))
                       for t, a in calls if execute(items[i], t, a).ok]
            assert len(ok_plan) == retrieved, (i, len(ok_plan), retrieved)
            sup = satisfied(items[i], Rq, ok_plan)
            status = "empty" if retrieved == 0 else ("complete" if Rq and sup >= set(Rq) else "incomplete")
            eva_ok = [t.get("call") or "" for t in ET[i]["turns"] if t["kind"] == "TOOL_CALL" and t.get("outcome") == "ok"]
            inplan = [c for c in eva_ok if canon(c) in plan]
            outplan = [c for c in eva_ok if canon(c) not in plan]
            s_all, s_in = satisfied(items[i], Rq, eva_ok), satisfied(items[i], Rq, inplan)
            e, s = bool(E[i]["correct"]), bool(R_[i]["correct"])
            cell = "both_correct" if (e and s) else "eva_only" if e else "static_only" if s else "both_wrong"
            cells[cell] += 1
            fam, form = template_of(frz[i])[:2]
            rows.append({"item_id": i, "cell": cell, "family": fam, "form": form, "cohort": frz[i]["cohort"],
                         "subject_hash": subj[i], "static_status": status, "n_required_concepts": len(Rq),
                         "static_planned_calls": len(plan), "static_retrieved": retrieved,
                         "static_concepts_satisfied": len(sup), "eva_calls_ok": len(eva_ok),
                         "eva_calls_outside_plan": len(outplan),
                         "eva_extra_is_rule_relevant": bool(s_all - s_in),
                         "eva_concepts_satisfied_all": len(s_all), "eva_concepts_satisfied_inplan": len(s_in),
                         "gold": frz[i]["gold_answer"], "eva_pred": E[i]["final_answer"], "static_pred": R_[i]["final_answer"],
                         "eva_outside_plan_calls": " ; ".join(sorted(set(outplan)))})
        by = {r["item_id"]: r for r in rows}
        disc = [r for r in rows if r["cell"] in ("eva_only", "static_only")]
        out["discordant"] = {
            "counts": dict(cells),
            "n_discordant": len(disc),
            "by_family": {k: dict(collections.Counter(r["cell"] for r in disc if r["family"] == k))
                          for k in sorted({r["family"] for r in rows})},
            "by_static_status": {k: dict(collections.Counter(r["cell"] for r in disc if r["static_status"] == k))
                                 for k in ("empty", "incomplete", "complete")},
            "all_L3_by_static_status": {k: {"n": sum(1 for r in rows if r["static_status"] == k),
                                            "eva_correct": sum(1 for r in rows if r["static_status"] == k and r["cell"] in ("both_correct", "eva_only")),
                                            "static_correct": sum(1 for r in rows if r["static_status"] == k and r["cell"] in ("both_correct", "static_only"))}
                                        for k in ("empty", "incomplete", "complete")}}
        eo = [r for r in rows if r["cell"] == "eva_only"]
        out["eva_only_acquisition"] = {
            "n": len(eo),
            "any_call_outside_static_plan": sum(1 for r in eo if r["eva_calls_outside_plan"] > 0),
            "outside_call_relevant_under_frozen_rule": sum(1 for r in eo if r["eva_extra_is_rule_relevant"]),
            "static_mapping_empty": sum(1 for r in eo if r["static_status"] == "empty"),
            "static_mapping_incomplete": sum(1 for r in eo if r["static_status"] == "incomplete"),
            "static_mapping_complete": sum(1 for r in eo if r["static_status"] == "complete"),
            "comparison_note": "EVA's calls and the static plan are put in the same canonical form before they are compared."}
        so = [r for r in rows if r["cell"] == "static_only"]
        out["static_only_acquisition"] = {
            "n": len(so),
            "eva_missed_a_required_concept": sum(1 for r in so if r["eva_concepts_satisfied_all"] < r["n_required_concepts"]),
            "eva_satisfied_everything_but_answered_wrong": sum(1 for r in so if r["n_required_concepts"] and r["eva_concepts_satisfied_all"] >= r["n_required_concepts"]),
            "static_mapping_empty": sum(1 for r in so if r["static_status"] == "empty")}

        with (OUT_RES / "adaptive_stats.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(sorted(rows, key=lambda r: (r["cell"], r["item_id"])))
        (OUT_RES / "adaptive_stats.json").write_text(json.dumps(out, indent=1) + "\n")

        f = lambda p: ("%.2e" % p) if p < 1e-3 else ("%.4f" % p)
        r3 = out["inference"]["EVA-Reason vs Static Relevant-Evidence (L3)"]
        ro = out["inference"]["EVA-Reason vs Static Relevant-Evidence (Overall)"]
        md = ["# EVA-Reason vs Static Relevant-Evidence — matched inference on the frozen L3 items", "",
              "Descriptive audit; no causal claim. Same tests, implementations and seeds as the paper's primary statistics.", "",
              "| Cell | n items | n subjects | EVA | Static | Δ (pp) | item 95% CI | McNemar p (item, exact) | subject-cluster 95% CI | sign-flip p (subject) |",
              "|---|---:|---:|---:|---:|---:|---|---:|---|---:|"]
        for nm, r in (("L3", r3), ("Overall", ro)):
            md.append("| %s | %d | %d | %.1f | %.1f | %+.1f | [%+.1f, %+.1f] | %s | [%+.1f, %+.1f] | %s |" %
                      (nm, r["n_items"], r["n_subjects"], r["acc_A"], r["acc_B"], r["delta_pp"], *r["item_boot_ci95"],
                       f(r["item_mcnemar_p_exact"]), *r["subject_boot_ci95"], f(r["subject_signflip_p"])))
        md += ["", "Discordant L3 items: **%d EVA-only / %d Static-only** (both correct %d, both wrong %d); "
               "%d subjects contribute a non-zero paired difference." %
               (cells["eva_only"], cells["static_only"], cells["both_correct"], cells["both_wrong"], r3["n_subjects_with_nonzero_diff"]), "",
               "## The %d discordant L3 items by family" % out["discordant"]["n_discordant"], "", "| Family | EVA-only | Static-only |", "|---|---:|---:|"]
        for k, v in out["discordant"]["by_family"].items():
            md.append("| %s | %d | %d |" % (k, v.get("eva_only", 0), v.get("static_only", 0)))
        md += ["", "## By status of the static relevance mapping", "",
               "`empty` = the mapping retrieves nothing; `incomplete` = what it supplies does not satisfy every required "
               "concept of the frozen sufficiency rule; `complete` = it does.", "",
               "| Static mapping | L3 items | EVA correct | Static correct | EVA-only | Static-only |", "|---|---:|---:|---:|---:|---:|"]
        for k in ("empty", "incomplete", "complete"):
            a = out["discordant"]["all_L3_by_static_status"][k]; d = out["discordant"]["by_static_status"][k]
            md.append("| %s | %d | %d | %d | %d | %d |" % (k, a["n"], a["eva_correct"], a["static_correct"], d.get("eva_only", 0), d.get("static_only", 0)))
        e = out["eva_only_acquisition"]; s = out["static_only_acquisition"]
        md += ["", "## What the %d EVA-only items acquired" % e["n"], "",
               "| | n |", "|---|---:|",
               "| acquired at least one measurement outside the static plan | %d |" % e["any_call_outside_static_plan"],
               "| …and that extra measurement satisfies a required concept the in-plan calls do not (relevant under the frozen rule) | %d |" % e["outside_call_relevant_under_frozen_rule"],
               "| static mapping was empty | %d |" % e["static_mapping_empty"],
               "| static mapping was incomplete | %d |" % e["static_mapping_incomplete"],
               "| static mapping was complete | %d |" % e["static_mapping_complete"], "",
               e["comparison_note"], "",
               "## What the %d Static-only items show" % s["n"], "",
               "| | n |", "|---|---:|",
               "| EVA never satisfied every required concept (acquisition/stopping) | %d |" % s["eva_missed_a_required_concept"],
               "| EVA satisfied every required concept but answered wrongly | %d |" % s["eva_satisfied_everything_but_answered_wrong"], "",
               "Artifacts (sha256): " + ", ".join(f"`{k}` {v[:12]}" for k, v in out["artifacts"].items()), ""]
        (OUT_RES / "adaptive_stats.md").write_text("\n".join(md) + "\n"); log.info("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
