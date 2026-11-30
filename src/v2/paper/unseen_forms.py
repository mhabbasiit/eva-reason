#!/usr/bin/env python
"""L3 questions in forms that never appear in TRAIN (supplementary evaluation of EVA-Reason).

    PYTHONPATH=src python -m v2.paper.unseen_forms build  --split test_public|val
    PYTHONPATH=src python -m v2.paper.unseen_forms run    --split test_public|val --device cuda:0
    PYTHONPATH=src python -m v2.paper.unseen_forms report

Forms
  U1  Which of these structures has a volume closest to the expected value for the subject's age and
      sex, i.e. the smallest absolute normative z?  Options Hippocampus / Lateral ventricles / Amygdala.
      (Not built for ABCD, which has no calibrated amygdala reference.)
  U2  How many of four measurements (left/right hippocampus, left/right lateral ventricle) are
      outside the expected range for the subject's age and sex (normative |z| > 1.96)?
      Options 0 / 1 / 2 / 3 or more.
  U3  Which deviates more from the expected volume for the subject's age and sex: the hippocampi
      or the lateral ventricles?  Options Hippocampi / Lateral ventricles.

Construction (no model output is read)
  * Subjects: the closed-set subjects of one frozen split; one item per subject per form.
  * Every item is answerable with the existing `normative_zscore` tool (4-6 calls).
  * Gold comes only from the calibrated age- and sex-adjusted normative z; a structure's z is the
    mean of its left and right z.
  * Margins keep items away from the decision boundary:
      U1, U3  the winning |z| differs from the runner-up by >= 0.5, and the answer is the same
              whether a structure is scored by its mean z or by its more deviant side;
      U2      no z lies within 0.3 of the cut 1.96.
  * Exactly one option is correct (asserted). Neither the question text nor any form phrase occurs
    in TRAIN (asserted).
  * At most 30 items per gold answer, taken in sha256(form|subject) order; options are ordered by
    sha256(form|subject|option).

Model: EVA-Reason (`eva-reason-abl-raw`, Tool-ON router), unchanged; greedy, one run per item,
cached and resumable. Scoring: `score_canonical` against the gold.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

from v2.data.semantic_eligibility import PRIMARY_Z
from v2.paths import ROOT
from v2.tools import normative as NORM

OUT = ROOT / "results/v2/paper/rev/unseen_forms_final"
REV = ROOT / "results/v2/paper/rev"
CAP, GAP, BAND = 30, 0.5, 0.3
FORMS = ("U1", "U2", "U3")

QUESTION = {
    "U1": ("Relative to what is expected for this subject's age and sex, which of these structures has a volume closest "
           "to the expected value, that is, the smallest absolute normative z-score?"),
    "U2": ("How many of these four measurements are outside the expected range for this subject's age and sex "
           "(normative |z| above 1.96): left hippocampus, right hippocampus, left lateral ventricle, right lateral ventricle?"),
    "U3": ("Relative to what is expected for this subject's age and sex, which deviates more from the expected volume: "
           "the hippocampi or the lateral ventricles?"),
}
OPTIONS = {"U1": ["Hippocampus", "Lateral ventricles", "Amygdala"], "U2": ["0", "1", "2", "3 or more"],
           "U3": ["Hippocampi", "Lateral ventricles"]}
STRUCTURE = {"Hippocampus": "Hippocampus", "Hippocampi": "Hippocampus", "Lateral ventricles": "LatVentricle", "Amygdala": "Amygdala"}
FORM_PHRASES = ["closest to the expected value", "smallest absolute normative", "how many of these",
                "outside the expected range for this subject", "which deviates more"]

SPLITS = {
    "test_public": {"prefix": "unseen", "forms": {
        "U1": (REV / "unseen_forms/items.json", OUT / "runs_test_public_u1", "qwen_abl_raw_u1", "test_public"),
        "U2": (REV / "unseen_forms/items.json", REV / "unseen_forms/runs", "qwen_abl_raw_unseen", "test_public"),
        "U3": (REV / "unseen_forms/items.json", REV / "unseen_forms/runs", "qwen_abl_raw_unseen", "test_public")}},
    "val": {"prefix": "unseen2", "forms": {
        "U1": (OUT / "u1_val/items.json", OUT / "u1_val", "qwen_abl_raw_u1", "val"),
        "U2": (REV / "unseen_forms_v2/items.json", REV / "unseen_forms_v2/runs", "qwen_abl_raw_unseen2", "val"),
        "U3": (REV / "unseen_forms_v2/items.json", REV / "unseen_forms_v2/runs", "qwen_abl_raw_unseen2", "val")}},
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def items_path(split):
    return OUT / f"items_{split}.json"


def bilateral_z(it, structure):
    """-> (left z, right z), or None if either is unavailable."""
    out = []
    for side in ("left", "right"):
        z, _ = NORM.zscore(it.cohort, it.subject_id, f"{side}_{structure}_volume")
        if z is None:
            return None
        out.append(z)
    return tuple(out)


def by_rank(it, opts, smallest):
    """Gold for a |z| comparison over the structures the options name, or None if a margin fails."""
    zs = {o: bilateral_z(it, STRUCTURE[o]) for o in opts}
    if any(z is None for z in zs.values()):
        return None
    answers = []
    for score in (lambda p: abs((p[0] + p[1]) / 2), lambda p: max(abs(p[0]), abs(p[1]))):
        ranked = sorted(opts, key=lambda o: score(zs[o]), reverse=not smallest)
        if abs(score(zs[ranked[0]]) - score(zs[ranked[1]])) < GAP:
            return None
        answers.append(ranked[0])
    return answers[0] if answers[0] == answers[1] else None


def gold_u1(it):
    return None if it.cohort == "ABCD" else by_rank(it, OPTIONS["U1"], smallest=True)


def gold_u2(it):
    zs = [bilateral_z(it, "Hippocampus"), bilateral_z(it, "LatVentricle")]
    if any(z is None for z in zs):
        return None
    flat = [z for pair in zs for z in pair]
    if any(abs(abs(z) - PRIMARY_Z) < BAND for z in flat):
        return None
    n = sum(abs(z) > PRIMARY_Z for z in flat)
    return str(n) if n < 3 else "3 or more"


def gold_u3(it):
    return by_rank(it, OPTIONS["U3"], smallest=False)


GOLD = {"U1": gold_u1, "U2": gold_u2, "U3": gold_u3}


def assert_unseen(train_questions):
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"\d+(\.\d+)?", "#", s.lower())).strip()
    seen = {norm(q) for q in train_questions}
    for form, q in QUESTION.items():
        assert norm(q) not in seen, form
    for p in FORM_PHRASES:
        assert not any(p in t for t in seen), p
    return len(seen)


def build(split):
    from v2.eval.frontier_baseline import frozen_split
    from v2.paper.oneshot import closed_items
    train, _ = frozen_split("train")
    n_forms = assert_unseen([it.question for it, _ in train])
    pairs_ = closed_items(split)
    if split == "val":
        assert not ({it.subject_id for it, _ in pairs_} & {it.subject_id for it, _ in closed_items("test_public")}), "VAL and test share subjects"
    subjects = {}
    for it, _ in sorted(pairs_, key=lambda p: p[0].item_id):
        subjects.setdefault(it.subject_id, it)
    out = {"split": split, "code_sha256": sha(Path(__file__)), "n_train_question_forms_checked": n_forms, "forms": {}}
    for form in FORMS:
        pool = {}
        for s, it in subjects.items():
            g = GOLD[form](it)
            if g is not None:
                pool.setdefault(g, []).append((h(f"{form}|{s}"), s, it))
        rows = {}
        for g, cands in sorted(pool.items()):
            for _, s, it in sorted(cands, key=lambda x: x[:2])[:CAP]:
                opts = sorted(OPTIONS[form], key=lambda o: h(f"{form}|{s}|{o}"))
                assert sum(o == g for o in opts) == 1
                iid = f"{SPLITS[split]['prefix']}_{form}_{hashlib.sha256(s.encode()).hexdigest()[:12]}"
                rows[iid] = {"form": form, "base_item_id": it.item_id, "cohort": it.cohort, "question": QUESTION[form], "options": opts, "gold": g}
        stored = json.loads(SPLITS[split]["forms"][form][0].read_text())
        stored = stored["forms"][form]["items"] if "forms" in stored else stored["items"]
        key = lambda r: (r["base_item_id"], tuple(r["options"]), r["gold"])
        assert {i: key(r) for i, r in rows.items()} == {i: key(r) for i, r in stored.items()}, f"{split} {form}: items differ from the stored run"
        out["forms"][form] = {"eligible_by_gold": {g: len(c) for g, c in sorted(pool.items())},
                              "used_by_gold": dict(Counter(r["gold"] for r in rows.values())),
                              "by_cohort": dict(Counter(r["cohort"] for r in rows.values())), "items": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    items_path(split).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for form, f in out["forms"].items():
        print(split, form, "eligible", f["eligible_by_gold"], "used", f["used_by_gold"])
    print(split, "items", sum(len(f["items"]) for f in out["forms"].values()), "sha", sha(items_path(split)))


def pairs(split):
    """-> [(Item, frozen record)] for this split's items."""
    from v2.paper.oneshot import closed_items
    base = {it.item_id: (it, fr) for it, fr in closed_items(split)}
    out = []
    for form, f in json.loads(items_path(split).read_text())["forms"].items():
        for iid, row in sorted(f["items"].items()):
            it, fr = base[row["base_item_id"]]
            item = dataclasses.replace(it, item_id=iid, question=row["question"], gold_answer=row["gold"],
                                       options=list(row["options"]), answer_space=list(row["options"]))
            out.append((item, dict(fr, item_id=iid, category=f"Unseen-{form}", depth={**fr["depth"], "level": "L3_UNSEEN_FORM"})))
    return out


def run(split, device):
    import v2.paper.rev_eval as re_
    from v2.paper.rev_common import EVA_ADAPTER
    by_run = defaultdict(list)
    for it, fr in pairs(split):
        _, d, tag, label = SPLITS[split]["forms"][fr["category"][-2:]]
        by_run[(d, tag, label)].append((it, fr))
    for (d, tag, label), P in by_run.items():
        d.mkdir(parents=True, exist_ok=True)
        re_.frozen_split = lambda _, P=P: (P, [])
        re_.OUT = d
        sys.argv = ["rev_eval", "--mode", "toolon", "--tag", tag, "--adapter", str(EVA_ADAPTER), "--split", label, "--device", device]
        re_.main()


def report():
    from v2.eval.canonical import score_canonical
    from v2.paper.oneshot import frozen_hashes
    before = frozen_hashes()
    res = {"status": "supplementary", "model": "EVA-Reason", "items_sha256": {s: sha(items_path(s)) for s in SPLITS}, "splits": {}}
    md = ["# EVA-Reason on L3 questions in unseen forms", "",
          "| form | test n | test acc | VAL n | VAL acc | majority test / VAL |", "|---|---|---|---|---|---|"]
    rows = defaultdict(dict)
    for split in SPLITS:
        cache, out = {}, {}
        groups = defaultdict(list)
        for it, fr in pairs(split):
            form = fr["category"][-2:]; _, d, tag, label = SPLITS[split]["forms"][form]
            if (d, tag) not in cache:
                cache[(d, tag)] = tuple({json.loads(l)["item_id"]: json.loads(l) for l in (d / f"{tag}_{label}_{k}.jsonl").open()} for k in ("predictions", "trajectories"))
            pred, traj = cache[(d, tag)]
            groups[form].append((it, bool(score_canonical(pred[it.item_id].get("final_answer"), it.gold_answer, it.answer_space)),
                                 pred[it.item_id]["n_tool_calls"], traj[it.item_id]["telemetry"]["latency_s"]))
        for form in FORMS:
            g = groups[form]; top = Counter(it.gold_answer for it, *_ in g).most_common(1)[0]
            out[form] = {"n": len(g), "correct": sum(c for _, c, *_ in g), "majority_baseline": {"answer": top[0], "correct": top[1]},
                         "tool_calls": round(st.mean(t for *_, t, _ in g), 2), "latency_s": round(st.mean(l for *_, l in g), 2)}
            rows[form][split] = out[form]
        allg = [x for f in FORMS for x in groups[f]]
        out["All"] = {"n": len(allg), "correct": sum(c for _, c, *_ in allg)}
        out["macro_pct"] = round(st.mean(100 * out[f]["correct"] / out[f]["n"] for f in FORMS), 1)
        rows["All"][split] = out["All"]
        res["splits"][split] = out
    pct = lambda d: f"{100 * d['correct'] / d['n']:.1f}"
    for f in (*FORMS, "All"):
        t, v = rows[f]["test_public"], rows[f]["val"]
        maj = "" if f == "All" else f"{100 * t['majority_baseline']['correct'] / t['n']:.1f} / {100 * v['majority_baseline']['correct'] / v['n']:.1f}"
        md.append(f"| {f} | {t['n']} | {pct(t)} | {v['n']} | {pct(v)} | {maj} |")
    md.append(f"| macro | | {res['splits']['test_public']['macro_pct']} | | {res['splits']['val']['macro_pct']} | |")
    res["frozen_unchanged"] = before == frozen_hashes()
    (OUT / "report.json").write_text(json.dumps(res, indent=1) + "\n")
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)); print("frozen unchanged", res["frozen_unchanged"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "run", "report"])
    ap.add_argument("--split", choices=list(SPLITS), default="test_public")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    {"build": lambda: build(a.split), "run": lambda: run(a.split, a.device), "report": report}[a.cmd]()
