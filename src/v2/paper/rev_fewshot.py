#!/usr/bin/env python
"""3-shot in-context sensitivity for the frontier Tool-ON comparators, frozen L3 cell only.

    PYTHONPATH=src python -m v2.paper.rev_fewshot --select
    PYTHONPATH=src python -m v2.paper.rev_fewshot --run claude_sonnet5
    PYTHONPATH=src python -m v2.paper.rev_fewshot --report
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics as st
import time
from concurrent.futures import ThreadPoolExecutor

from v2.data.items import read_jsonl
from v2.data.sufficiency import analyse
from v2.episode.env import DEFAULT_MAX_TURNS
from v2.eval.frontier_baseline import MODELS, OUT, _panel_path, frozen_split, score
from v2.paper.rev_common import EVA_TAG, OUT_DATA, OUT_RES, sha
from v2.paper.rev_report import load
from v2.paper.frontier_test import canonicalise
from v2.paper.rev_stats import compare
from v2.paths import ITEMS, rel
from v2.teacher.agent1 import run_episode
from v2.util.llm import VertexImageBackend
from v2.util.logging import RunLogger

TRAJ = "data/v2/trajectories/teacher_train_full.jsonl"
DEMOS = OUT_DATA / "fewshot3_demos.json"
ARMS = {"claude_sonnet5": "Claude Sonnet 5", "gemini": "Gemini 2.5 Pro", "gpt55": "GPT-5.5"}
FAMS = ("Anatomy", "Reasoning", "Presence")


def header(prompt: str) -> str:
    """the question / options / subject-context block, without the tool schema."""
    return prompt.split("Available tools:")[0].rstrip()


def render(d: dict, k: int) -> str:
    lines = [f"--- Demonstration {k} (a DIFFERENT subject; for illustration of the procedure only) ---",
             header(d["prompt"])]
    for t in d["turns"]:
        lines.append("Your turn %d: %s" % (t["index"], t["raw_output"].strip()))
        if t.get("observation") is not None:
            lines.append("Observation: " + json.dumps(t["observation"], default=str))
    return "\n".join(lines)


def system_with_demos(base: str, demos: list) -> str:
    blocks = "\n\n".join(render(d, i + 1) for i, d in enumerate(demos))
    return (base + "\n\nBefore the question below, here are three complete worked examples from other "
            "subjects. They show the expected procedure and output format; the measurements in them belong "
            "to those subjects and say nothing about the subject you are asked about.\n\n" + blocks +
            "\n--- End of demonstrations. The question that follows is about a new subject. ---")


def select(log) -> dict:
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    tr_pairs, bad = frozen_split("train"); assert not bad
    te_pairs, bad2 = frozen_split("test_public"); assert not bad2
    train_ids = {it.item_id for it, _ in tr_pairs}
    train_subj = {fr["subject_hash"] for _, fr in tr_pairs}
    test_subj = {fr["subject_hash"] for _, fr in te_pairs}
    overlap = sorted(train_subj & test_subj)
    assert not overlap, f"TRAIN/test_public subject overlap: {len(overlap)}"
    frz = {it.item_id: fr for it, fr in tr_pairs}
    elig = {f: [] for f in FAMS}
    for l in open(TRAJ):
        d = json.loads(l)
        i = d["item_id"]
        if i not in train_ids or d.get("backend_failed") or not d.get("correct"):
            continue
        if not frz[i]["depth"]["level"].startswith("L3") or d.get("stop_reason") != "final_answer":
            continue
        fam = items[i].category
        if fam not in elig:
            continue
        ok_calls = [t for t in d["turns"] if t["kind"] == "TOOL_CALL" and t.get("outcome") == "ok"]
        if not ok_calls:
            continue
        an = analyse(items[i], d)
        if not an["scorable"] or an["sufficiency_turn"] is None:
            continue
        elig[fam].append({"item_id": i, "trajectory_id": d["trajectory_id"], "n_turns": len(d["turns"]),
                          "subject_hash": frz[i]["subject_hash"], "cohort": frz[i]["cohort"],
                          "gold": d["gold_answer"], "final": d["final_answer"], "prompt": d["prompts"][0],
                          "turns": [{"index": t["index"], "raw_output": t["raw_output"], "observation": t.get("observation")}
                                    for t in d["turns"]]})
    chosen, meta = [], {}
    for fam in FAMS:
        c = elig[fam]
        assert c, f"no eligible TRAIN demonstration for {fam}"
        med = st.median(x["n_turns"] for x in c)
        best = sorted(c, key=lambda x: (abs(x["n_turns"] - med), x["item_id"], x["trajectory_id"]))[0]
        chosen.append(best)
        meta[fam] = {"n_eligible": len(c), "median_turns": med, "chosen_item_id": best["item_id"],
                     "chosen_trajectory_id": best["trajectory_id"], "chosen_n_turns": best["n_turns"],
                     "chosen_subject_hash": best["subject_hash"], "chosen_cohort": best["cohort"]}
        log.info(f"{fam}: {len(c)} eligible, median {med} turns -> {best['item_id']} ({best['n_turns']} turns)")
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "rule": __doc__.strip(),
           "source": {"path": TRAJ, "sha256": sha(OUT_DATA.parent.parent.parent / TRAJ if False else __import__("pathlib").Path(TRAJ))},
           "train_test_subject_overlap": len(overlap), "n_train_subjects": len(train_subj), "n_test_subjects": len(test_subj),
           "per_family": meta, "demos": chosen}
    DEMOS.parent.mkdir(parents=True, exist_ok=True)
    DEMOS.write_text(json.dumps(out, indent=1) + "\n")
    log.info(f"wrote {rel(DEMOS)} sha {sha(DEMOS)[:12]}")
    return out


def run(arm: str, log, workers: int = 4) -> None:
    from v2.router.semantic import RoutedEpisode
    from v2.teacher.agent1 import system_prompt
    demos = json.loads(DEMOS.read_text())["demos"]
    SYS = system_with_demos(system_prompt(), demos)
    model_key = MODELS[arm]; tag = f"{arm}_fs3"
    pairs, bad = frozen_split("test_public"); assert not bad
    todo = [(it, fr) for it, fr in pairs if it.answer_space and fr["depth"]["level"].startswith("L3")]
    tp = OUT / f"{tag}_test_public_trajectories.jsonl"; pp = OUT / f"{tag}_test_public_predictions.jsonl"
    done = {json.loads(l)["item_id"] for l in tp.open() if not json.loads(l).get("backend_failed")} if tp.exists() else set()
    todo = [x for x in todo if x[0].item_id not in done]
    log.info(f"{tag}: {len(todo)} L3 items to run ({len(done)} done) with {model_key}; system prompt {len(SYS)} chars")
    lock = __import__("threading").Lock(); tf, pf = tp.open("a"), pp.open("a"); t0 = [time.time(), 0]

    def one(pair):
        it, fr = pair
        backend = VertexImageBackend(model_key=model_key, panels=tuple(_panel_path(p) for p in fr["panels"]))
        tr = run_episode(backend, it, max_turns=DEFAULT_MAX_TURNS, episode_cls=RoutedEpisode, system=SYS)
        tr["baseline"] = tag; tr["panels"] = [p for p in fr["panels"]]; tr["fewshot"] = 3
        s = tr["summary"]
        return tr, {"item_id": it.item_id, "baseline": tag, "model": model_key, "cohort": it.cohort,
                    "category": it.category, "question_type": it.question_type, "level": fr["depth"]["level"],
                    "final_answer": tr["final_answer"], "gold_answer": it.gold_answer,
                    "correct": score(tr["final_answer"], it.gold_answer, it.answer_space),
                    "scored_objectively": bool(it.answer_space), "n_turns": s["n_turns"], "n_tool_calls": s["n_tool_calls"],
                    "distinct_calls": s["distinct_calls"], "stop_reason": s["stop_reason"],
                    "backend_failed": tr["backend_failed"], "n_backend_errors": len(tr["backend_errors"])}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tr, pred in ex.map(one, todo):
            with lock:
                tf.write(json.dumps(tr, default=str) + "\n"); tf.flush()
                pf.write(json.dumps(pred, default=str) + "\n"); pf.flush()
                t0[1] += 1
                if t0[1] % 25 == 0:
                    el = time.time() - t0[0]
                    log.info(f"{tag} {t0[1]}/{len(todo)} in {el:.0f}s (eta {el/t0[1]*(len(todo)-t0[1]):.0f}s)")
    tf.close(); pf.close(); log.info(f"{tag} done -> {rel(pp)}")


def behaviour_cell(items, P, T, ids):
    from v2.paper.rev_report import behaviour
    return behaviour(items, P, T, ids)


def report(log) -> None:
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    pairs, bad = frozen_split("test_public"); assert not bad
    test = {it.item_id: it for it, _ in pairs}; frz = {it.item_id: fr for it, fr in pairs}
    l3 = sorted(i for i in test if test[i].answer_space and frz[i]["depth"]["level"].startswith("L3"))
    subj = {i: frz[i]["subject_hash"] for i in l3}
    d = json.loads(DEMOS.read_text())
    E = load(OUT / f"{EVA_TAG}_test_public_predictions.canon.jsonl")   # frozen artifact, read-only
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "n_L3": len(l3), "method": __doc__.strip(),
           "demonstrations": {"file": rel(DEMOS), "sha256": sha(DEMOS), "per_family": d["per_family"],
                              "train_test_subject_overlap": d["train_test_subject_overlap"]},
           "models": {}, "artifacts": {}}
    for arm, name in ARMS.items():
        p0 = OUT / f"{arm}_test_public_predictions.canon.jsonl"
        p3 = OUT / f"{arm}_fs3_test_public_predictions.jsonl"
        if not p3.exists():
            log.info(f"[absent] {arm}_fs3"); continue
        Z = load(p0)                                                    # frozen zero-shot canon, read-only
        F, _ = canonicalise(f"{arm}_fs3", test, log)                    # new file for this arm only
        ids = [i for i in l3 if i in Z and i in F]
        if len(ids) < len(l3):
            log.info(f"[partial] {arm}_fs3: {len(ids)}/{len(l3)}")
        TZ = load(OUT / f"{arm}_test_public_trajectories.jsonl"); TF = load(OUT / f"{arm}_fs3_test_public_trajectories.jsonl")
        out["models"][name] = {
            "arm": arm, "n_scored": len(ids), "complete": len(ids) == len(l3),
            "zero_shot_L3": round(100 * sum(int(bool(Z[i]["correct"])) for i in ids) / len(ids), 1),
            "three_shot_L3": round(100 * sum(int(bool(F[i]["correct"])) for i in ids) / len(ids), 1),
            "three_shot_minus_zero_shot": compare(name, ids, F, Z, subj),
            "eva_minus_three_shot": compare(name, ids, E, F, subj),
            "behaviour": {"zero_shot": behaviour_cell(items, Z, TZ, ids), "three_shot": behaviour_cell(items, F, TF, ids)}}
        out["artifacts"][rel(p3)] = sha(p3)
    (OUT_RES / "fewshot_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")
    f = lambda p: ("%.2e" % p) if p < 1e-3 else ("%.4f" % p)
    md = ["# 3-shot in-context sensitivity — frozen L3 cell (%d items), Tool-ON" % len(l3), "",
          "Only the three in-context demonstrations change; interface, router, backend, decoding entry, turn limit (12) and "
          "canonical strict scoring are the frozen zero-shot ones. Demonstrations come from TRAIN only, are the same for all "
          "three models, and were fixed before any few-shot result existed (`%s`, sha %s; TRAIN/test_public subject overlap %d)."
          % (rel(DEMOS), sha(DEMOS)[:12], d["train_test_subject_overlap"]), "",
          "| Model | zero-shot L3 | 3-shot L3 | Δ (pp) | item 95% CI | McNemar p (item) | subject-cluster 95% CI | sign-flip p (subject) | 3-shot only | zero-shot only |",
          "|---|---:|---:|---:|---|---:|---|---:|---:|---:|"]
    for name, m in out["models"].items():
        r = m["three_shot_minus_zero_shot"]
        md.append("| %s | %.1f | %.1f | %+.1f | [%+.1f, %+.1f] | %s | [%+.1f, %+.1f] | %s | %d | %d |" %
                  (name, m["zero_shot_L3"], m["three_shot_L3"], r["delta_pp"], *r["item_boot_ci95"], f(r["item_mcnemar_p_exact"]),
                   *r["subject_boot_ci95"], f(r["subject_signflip_p"]), r["discordant_A_only"], r["discordant_B_only"]))
    md += ["", "## EVA-Reason minus the 3-shot model, same items and same primary statistics", "",
           "| Model | EVA | 3-shot | Δ (pp) | item 95% CI | McNemar p (item) | subject-cluster 95% CI | sign-flip p (subject) |",
           "|---|---:|---:|---:|---|---:|---|---:|"]
    for name, m in out["models"].items():
        r = m["eva_minus_three_shot"]
        md.append("| %s | %.1f | %.1f | %+.1f | [%+.1f, %+.1f] | %s | [%+.1f, %+.1f] | %s |" %
                  (name, r["acc_A"], r["acc_B"], r["delta_pp"], *r["item_boot_ci95"], f(r["item_mcnemar_p_exact"]),
                   *r["subject_boot_ci95"], f(r["subject_signflip_p"])))
    md += ["", "## Behaviour on the same items", "",
           "| Model | condition | answer rate (%) | mean tool calls | reach-sufficiency (%) | mean S |", "|---|---|---:|---:|---:|---:|"]
    for name, m in out["models"].items():
        for c in ("zero_shot", "three_shot"):
            b = m["behaviour"][c]
            md.append("| %s | %s | %s | %s | %s | %s |" % (name, c.replace("_", "-"), b["answer_rate"], b["tool_calls_per_episode"],
                      b["reach_sufficiency"]["rate"], b["mean_S"]))
    md += ["", "## The three demonstrations", "", "| Family | eligible TRAIN trajectories | median turns | chosen item | turns | cohort |", "|---|---:|---:|---|---:|---|"]
    for fam, v in d["per_family"].items():
        md.append("| %s | %d | %s | `%s` | %d | %s |" % (fam, v["n_eligible"], v["median_turns"], v["chosen_item_id"], v["chosen_n_turns"], v["chosen_cohort"]))
    md += ["", "Artifacts (sha256): " + ", ".join(f"`{k}` {v[:12]}" for k, v in out["artifacts"].items()), ""]
    (OUT_RES / "fewshot_sensitivity.md").write_text("\n".join(md) + "\n"); log.info("\n" + "\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--select", action="store_true"); ap.add_argument("--run", default=None, choices=sorted(ARMS))
    ap.add_argument("--report", action="store_true"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with RunLogger(f"rev_fewshot_{a.run or ('select' if a.select else 'report')}") as log:
        if a.select:
            select(log)
        if a.run:
            run(a.run, log, a.workers)
        if a.report:
            report(log)


if __name__ == "__main__":
    main()
