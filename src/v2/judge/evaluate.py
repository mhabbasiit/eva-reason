#!/usr/bin/env python
"""ENTRY POINT -- Stage 3b.

    PYTHONPATH=src python -m v2.judge.evaluate --tag pilot            # DRY RUN
    PYTHONPATH=src python -m v2.judge.evaluate --tag pilot --live --yes
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from v2.data.items import read_jsonl
from v2.judge.client import (JUDGE_VISIBLE_PRIVILEGED, build_user_prompt, judge_one,
                             system_prompt)
from v2.judge.rubric import AXES, Judgement, rubric_hash
from v2.paths import ITEMS, JUDGMENTS, MANIFESTS, RESULTS, SFT_DATA, TRAJECTORIES, ensure_dirs, rel
from v2.sft.select import (KEEP_PER_ITEM, MIN_AXIS, MIN_WEIGHTED, Candidate,
                           select_for_item)
from v2.util.cache import ResponseCache
from v2.util.llm import make_backend
from v2.util.logging import RunLogger
from v2.util.provenance import sha256_obj, write_manifest

JUDGE_MODEL = "gemini-2.5-pro"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--repeats", type=int, default=1,
                    help="independent judgements per candidate, to measure judge "
                         "stability. The repeat index enters the cache key, so repeats "
                         "are genuinely separate calls rather than cache hits.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    ensure_dirs()
    with RunLogger(f"judge_evaluate_{a.tag}") as log:
        traj_path = TRAJECTORIES / f"teacher_{a.tag}.jsonl"
        if not traj_path.exists():
            raise SystemExit(f"{rel(traj_path)} not found -- run v2.teacher.generate first")
        trajs = [json.loads(L) for L in open(traj_path) if L.strip()]
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        log.info(f"candidates to judge   {len(trajs):>6}")
        log.info(f"rubric                {rubric_hash()}")
        log.info(f"judge-visible privileged fields: {list(JUDGE_VISIBLE_PRIVILEGED)}")

        if a.live and not a.yes:
            log.warn("--live without --yes; refusing to spend budget. Re-run with --yes.")
            return

        backend = make_backend("vertex" if a.live else "dry-run",
                               model_key=JUDGE_MODEL, role="judge")
        cache = ResponseCache(f"judge-{rubric_hash()}")
        log.info(f"backend: {backend.name} (live={backend.is_live})")

        from concurrent.futures import ThreadPoolExecutor
        from threading import Lock
        from v2.judge.rubric import parse as parse_judgement

        stats = Counter()
        lock = Lock()

        def one(job):
            t, rep = job
            item = items.get(t["item_id"])
            if item is None:
                with lock:
                    stats["item_missing"] += 1
                return None
            user = build_user_prompt(t, item)
            req = {"model": backend.name, "rubric": rubric_hash(),
                   "system": sha256_obj(system_prompt()), "user": user, "repeat": rep}
            hit = cache.get(req)
            if hit is not None:
                j = parse_judgement(hit["text"])
                raw = hit["text"]
                with lock:
                    stats["cache_hit"] += 1
            else:
                j, resp, _ = judge_one(backend, t, item)
                raw = resp.text if resp.ok else ""
                if resp.ok:
                    cache.put(req, {"text": resp.text})
                with lock:
                    stats["called"] += 1
                    if not resp.ok:
                        stats["backend_error"] += 1
            rec = {"item_id": t["item_id"], "candidate_index": t.get("candidate_index"),
                   "trajectory_id": t.get("trajectory_id"), "repeat": rep,
                   "raw_output": raw}
            if isinstance(j, Judgement):
                rec["judgement"] = j.to_dict()
                with lock:
                    stats["parsed"] += 1
            else:
                rec["parse_error"] = j.reason
                with lock:
                    stats["parse_error"] += 1
            return rec

        jobs = [(t, r) for t in trajs for r in range(a.repeats)]
        log.info(f"judgements to make    {len(jobs):>6}  "
                 f"({len(trajs)} candidates x {a.repeats} repeats)")
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            judged = [r for r in ex.map(one, jobs) if r is not None]

        jpath = JUDGMENTS / f"judged_{a.tag}.jsonl"
        with open(jpath, "w") as fh:
            for r in judged:
                fh.write(json.dumps(r, default=str) + "\n")

        import statistics as _st
        reps: dict[tuple, list] = defaultdict(list)
        for r in judged:
            if "judgement" in r:
                reps[(r["item_id"], r["candidate_index"])].append(r["judgement"])

        by_item: dict[str, list] = defaultdict(list)
        stability = []
        for t in trajs:
            key = (t["item_id"], t.get("candidate_index"))
            rs = reps.get(key, [])
            jj = None
            if rs:
                med = {ax: int(round(_st.median([x["scores"][ax] for x in rs])))
                       for ax in AXES}
                elig = sum(1 for x in rs if x["sft_eligible"]) > len(rs) / 2
                ac = [x["answer_correct"] for x in rs]
                from v2.judge.rubric import weighted_score
                jj = Judgement(scores=med, rationales=rs[0]["rationales"],
                               answer_correct=max(set(ac), key=ac.count) if ac else None,
                               sft_eligible=elig, summary=rs[0]["summary"],
                               weighted=weighted_score(med),
                               rubric_hash=rubric_hash())
                ws = [x["weighted"] for x in rs]
                stability.append({
                    "item_id": t["item_id"], "candidate_index": t.get("candidate_index"),
                    "n_repeats": len(rs), "weighted": ws,
                    "weighted_range": round(max(ws) - min(ws), 4),
                    "weighted_sd": round(_st.pstdev(ws), 4) if len(ws) > 1 else 0.0,
                    "eligible_votes": sum(1 for x in rs if x["sft_eligible"]),
                    "per_axis_range": {ax: max(x["scores"][ax] for x in rs)
                                       - min(x["scores"][ax] for x in rs) for ax in AXES}})
            by_item[t["item_id"]].append(
                Candidate(t, jj, None if jj else "no parsed judgement"))

        accepted, sel_stats, reject_reasons = [], Counter(), Counter()
        for iid, cands in by_item.items():
            res = select_for_item(cands, items[iid])
            sel_stats["items"] += 1
            sel_stats["kept"] += len(res["accepted"])
            if res["accepted"]:
                sel_stats["items_with_a_keeper"] += 1
            for rj in res["rejected"]:
                for reason in rj["reasons"]:
                    reject_reasons[reason.split(":")[0]] += 1
            accepted.extend(c.trajectory | {"judgement": c.judgement.to_dict()}
                            for c in res["accepted"])

        spath = SFT_DATA / f"sft_candidates_{a.tag}.jsonl"
        with open(spath, "w") as fh:
            for t in accepted:
                fh.write(json.dumps(t, default=str) + "\n")

        axis_means = {}
        vals = [r["judgement"] for r in judged if "judgement" in r]
        if vals:
            for ax in AXES:
                axis_means[ax] = round(sum(v["scores"][ax] for v in vals) / len(vals), 3)

        summary = {
            "tag": a.tag, "dry_run": not backend.is_live, "model": backend.name,
            "rubric_hash": rubric_hash(),
            "thresholds": {"min_weighted": MIN_WEIGHTED, "min_axis_exclusive": MIN_AXIS,
                           "keep_per_item": KEEP_PER_ITEM},
            "n_candidates": len(trajs), "judging": dict(stats),
            "cache": cache.stats(),
            "axis_means": axis_means,
            "mean_weighted": round(sum(v["weighted"] for v in vals) / len(vals), 4)
            if vals else None,
            "repeats": a.repeats,
            "judge_stability": {
                "n_candidates_with_repeats": len(stability),
                "mean_weighted_sd": round(sum(s["weighted_sd"] for s in stability)
                                          / max(len(stability), 1), 4),
                "max_weighted_range": max((s["weighted_range"] for s in stability),
                                          default=0.0),
                "unanimous_eligibility": sum(
                    1 for s in stability
                    if s["eligible_votes"] in (0, s["n_repeats"])),
                "per_candidate": stability},
            "selection": dict(sel_stats),
            "acceptance_rate_items": round(
                sel_stats["items_with_a_keeper"] / max(sel_stats["items"], 1), 4),
            "acceptance_rate_candidates": round(
                sel_stats["kept"] / max(len(trajs), 1), 4),
            "rejection_reasons": dict(reject_reasons.most_common()),
            "actual_backend_calls": backend.calls,
        }
        (RESULTS / f"v2_judge_{a.tag}.json").write_text(
            json.dumps(summary, indent=1, default=str) + "\n")
        write_manifest(MANIFESTS / f"v2_judge_{a.tag}.json",
                       produced_by="v2.judge.evaluate",
                       inputs=[traj_path], outputs=[jpath, spath],
                       config=vars(a), summary=summary)
        log.table("judging", [{"k": k, "v": v} for k, v in summary["judging"].items()])
        log.table("selection", [{"k": k, "v": v} for k, v in summary["selection"].items()])
        log.info(f"item acceptance {summary['acceptance_rate_items']} | "
                 f"candidate acceptance {summary['acceptance_rate_candidates']}")
        log.info(f"wrote {rel(jpath)}\n     {rel(spath)}")


if __name__ == "__main__":
    main()
