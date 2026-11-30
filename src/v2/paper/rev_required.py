#!/usr/bin/env python
"""Required-evidence one-shot control: same student, no adaptive/sequential acquisition.

    PYTHONPATH=src python -m v2.paper.rev_required build        # data (no model calls)
    PYTHONPATH=src python -m v2.paper.rev_required plan --split test_public   # audit of the plan

The acquisition plan is DETERMINISTIC and derived only from the question text and the
answer options, through the frozen evidence audit (v2.data.sufficiency): `requirement()`
gives the required concepts R (from `required_concepts` + `candidates_from_options`,
intersected with what the cohort can reach), `laterality_requirement()` says whether a
concept needs both sides / one side / an aggregate, and `evidence_role()` decides whether
the family is normative (then a key with a calibrated table is requested as a z-score) or
descriptive (raw measurement). The gold answer, the benchmark rule and every test-only
signal are never consulted -- exactly the mapping already used for reach-sufficiency.

Each planned call is executed by the FROZEN tool executor; calls that return a structured
error (no value for this subject, no table) are dropped and counted. The surviving
observations are rendered into ONE prompt; the target is the gold FINAL only. No TOOL_CALL
targets, no turns, no router.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics as st

from v2.data.grounding import CONCEPTS
from v2.data.items import read_jsonl
from v2.data.sufficiency import evidence_role, laterality_requirement, normative_keys, requirement
from v2.episode.env import Episode
from v2.eval.tool_off import direct_user
from v2.paper.rev_common import FROZEN, OUT_DATA, gold_final_target, sha
from v2.paper.tables import NO
from v2.paths import ITEMS, rel
from v2.tools.executor import execute
from v2.util.logging import RunLogger

SYSTEM_REQUIRED = """You are an expert neuroimaging analyst answering one question about one subject's brain MRI.

You are given the MRI panel(s), the question, and the quantitative evidence required to answer it, already retrieved. No tools are available in this setting; all evidence is provided at once.

Respond with a single valid JSON object and nothing else:
  {"thought": "<how the evidence supports this conclusion>", "action": "FINAL", "answer": "<your answer>"}

Guidance:
- A measurement is a measured quantity, never a judgement. Interpretation is yours.
- For a question with answer options, "answer" must be exactly one of the listed options, verbatim.
- Do not write any text outside the JSON object."""


def planned_calls(it):
    """The deterministic upfront acquisition plan for one item -> (calls, R)."""
    R, scorable = requirement(it)
    if not scorable:
        return [], R
    nk = normative_keys(it); role = evidence_role(it); calls = []
    for c in sorted(R):
        keys = CONCEPTS.get(c, ([], False))[0]
        left = [k for k in keys if k.startswith("left_")]; right = [k for k in keys if k.startswith("right_")]
        glob = [k for k in keys if not k.startswith(("left_", "right_"))]
        mode = laterality_requirement(it, c)
        want = left[:1] + right[:1] if mode == "both" else (left or right)[:1] if mode == "one" else (glob[:1] if glob else left[:1] + right[:1])
        for k in want:
            if role == "normative" and k in nk:
                calls.append(("normative_zscore", {"measurement": k})); continue
            p = k.split("_")
            if k.endswith("_volume") and len(p) >= 3 and p[0] in ("left", "right"):
                calls.append(("subcortical_volume", {"structure": "_".join(p[1:-1]), "hemisphere": p[0]}))
            elif k.endswith("_thickness") and p[0] in ("left", "right"):
                calls.append(("cortical_thickness", {"region": "_".join(p[1:-1]), "hemisphere": p[0]}))
            else:
                calls.append(("global_measure", {"measure": k}))
    return calls, R


def render(it):
    """-> (evidence block, stats). Frozen executor; errored calls dropped and counted."""
    calls, R = planned_calls(it)
    lines, n_ok, n_err, n_val = [], 0, 0, 0
    for tool, args in calls:
        r = execute(it, tool, args)
        if not r.ok:
            n_err += 1; continue
        n_ok += 1; v = r.value
        if tool == "normative_zscore":
            lines.append(f"  normative z-score, {args['measurement']}: {v:+.2f}  (deviation from an age/sex/site-conditioned normative model)"); n_val += 1
        elif tool == "subcortical_volume":
            lines.append(f"  {args['hemisphere']} {args['structure']} volume: {v:g} mm^3"); n_val += 1
        elif tool == "cortical_thickness":
            lines.append(f"  {args['hemisphere']} {args['region']} thickness: {v:g} mm"); n_val += 1
        else:
            lines.append(f"  {args['measure']}: {v:g} mm^3"); n_val += 1
    block = ("Quantitative evidence required for this question (retrieved in advance):\n" + "\n".join(lines)) if lines else\
            "Quantitative evidence required for this question (retrieved in advance):\n  none is available for this subject through the evidence interface"
    return block, {"planned": len(calls), "retrieved": n_ok, "unavailable": n_err, "values": n_val, "concepts": sorted(R)}


def user_text(it, block):
    base = direct_user(Episode(it).state.model_facing())
    head, _, tail = base.rpartition("\n\n")
    assert tail.startswith("Give your final answer")
    return head + "\n\n" + block + "\n\nGive your final answer from the MRI panel(s) and the evidence above. Return the single JSON object now."


def build(log):
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    frozen = {r["item_id"]: r for r in json.loads(FROZEN.read_text())["items"]}
    train = sorted(i for i, fr in frozen.items() if fr["split"] == "train"); assert len(train) == 9437
    rows, stats = [], []
    for iid in train:
        it, fr = items[iid], frozen[iid]
        block, s = render(it); u = user_text(it, block)
        assert "REFERENCE (supervisor" not in u and "Available tools" not in u
        rows.append({"item_id": iid, "split": "train", "level": fr["depth"]["level"], "category": fr["category"],
                     "none_gold": bool(NO.search(str(it.gold_answer))), "target": gold_final_target(it), "target_kind": "FINAL",
                     "panels": list(fr["panels"]), "closed": bool(it.answer_space), "source": "required_gold", "prompt": u, "evidence_stats": s})
        stats.append(s)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    p = OUT_DATA / "required_train.jsonl"
    with p.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    h = sha(p); (OUT_DATA / "required_train.sha256").write_text(h + "\n")
    man = json.loads((OUT_DATA / "manifest.json").read_text())
    man["files"]["required_train"] = {"path": rel(p), "n": len(rows), "sha256": h}
    man["required_control"] = {"system_prompt": SYSTEM_REQUIRED, "plan": "deterministic: v2.data.sufficiency.requirement/laterality_requirement/evidence_role on question+options only; frozen executor; errored calls dropped",
                               "train_stats": {k: round(st.mean(s[k] for s in stats), 3) for k in ("planned", "retrieved", "unavailable", "values")},
                               "train_items_with_no_evidence": sum(1 for s in stats if s["retrieved"] == 0)}
    (OUT_DATA / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    log.info(f"wrote {rel(p)} {h[:16]} | {json.dumps(man['required_control']['train_stats'])} | no-evidence items {man['required_control']['train_items_with_no_evidence']}")


def plan(split, log):
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    frozen = {r["item_id"]: r for r in json.loads(FROZEN.read_text())["items"] if r["split"] == split}
    ids = [i for i, fr in frozen.items() if fr["answer_space"]]
    per = collections.defaultdict(list); noev = []
    for i in ids:
        _, s = render(items[i]); lv = frozen[i]["depth"]["level"][:2]
        per["all"].append(s); per[lv].append(s)
        if s["retrieved"] == 0:
            noev.append({"item_id": i, "level": lv, "category": frozen[i]["category"], "cohort": frozen[i]["cohort"], "concepts": s["concepts"], "question": frozen[i]["question"][:120]})
    out = {"split": split, "n_closed": len(ids),
           "per_level": {k: {"n": len(v), "planned_mean": round(st.mean(x["planned"] for x in v), 2), "retrieved_mean": round(st.mean(x["retrieved"] for x in v), 2),
                             "retrieved_median": st.median(x["retrieved"] for x in v), "unavailable_mean": round(st.mean(x["unavailable"] for x in v), 2),
                             "items_with_no_evidence": sum(1 for x in v if x["retrieved"] == 0)} for k, v in per.items()},
           "no_evidence_examples": noev[:20], "n_no_evidence": len(noev),
           "no_evidence_by_reason": dict(collections.Counter("empty requirement set (no measurable concept in question/options)" if not x["concepts"] else "requirement set present but no measurement available for this subject/cohort" for x in
                                                             [s for i in ids for s in [render(items[i])[1]] if s["retrieved"] == 0]))}
    p = OUT_DATA / f"required_plan_{split}.json"; p.write_text(json.dumps(out, indent=1) + "\n")
    log.info(json.dumps({k: v for k, v in out.items() if k != "no_evidence_examples"}, indent=1)[:1500])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["build", "plan"]); ap.add_argument("--split", default="test_public")
    a = ap.parse_args()
    with RunLogger(f"rev_required_{a.cmd}") as log:
        build(log) if a.cmd == "build" else plan(a.split, log)


if __name__ == "__main__":
    main()
