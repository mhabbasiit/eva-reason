#!/usr/bin/env python
"""ENTRY POINT -- Stage 3a.

    PYTHONPATH=src python -m v2.teacher.generate --n 48 --k 3            # DRY RUN
    PYTHONPATH=src python -m v2.teacher.generate --n 48 --k 3 --live     # spends budget
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from v2.data.items import read_jsonl
from v2.data.splits import ROLES, SEALED_SPLIT
from v2.episode.env import DEFAULT_MAX_TURNS
from v2.paths import ITEMS, MANIFESTS, RESULTS, TRAJECTORIES, ensure_dirs, rel
from v2.teacher.agent1 import run_episode
from v2.teacher.prompts import system_prompt
from v2.teacher.none_repair import system_for as none_repair_system
from v2.teacher.repair import system_for
from v2.util.llm import VertexImageBackend, make_backend
from v2.util.logging import RunLogger
from v2.util.provenance import sha256_obj, write_manifest
from v2.util.sampling import allocation_report, stratified_sample

ITEMS_PATH = ITEMS / "items_v1.jsonl"
TEACHER_MODEL = "claude-sonnet-4-6"
SALT = "eva-reason-v2-teacher-selection-1"
GENERATION_SPLIT = "train"


def load_pool() -> list:
    pool = [i for i in read_jsonl(ITEMS_PATH) if i.benchmark_split == GENERATION_SPLIT]
    assert all(i.benchmark_split != SEALED_SPLIT for i in pool)
    return pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=48, help="items to generate for")
    ap.add_argument("--k", type=int, default=3, help="candidate pathways per item")
    ap.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    ap.add_argument("--live", action="store_true", help="make real API calls")
    ap.add_argument("--yes", action="store_true", help="skip the live confirmation")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrent episodes. Each (item, candidate) is independent.")
    ap.add_argument("--items-file", default=None,
                    help="JSON list of item_ids to generate for, instead of a stratified "
                         "draw. Used for targeted coverage runs; the items are still "
                         "asserted to be TRAIN-only.")
    ap.add_argument("--none-repair-instruction", action="store_true",
                    help="append the generic check-every-candidate instruction to every "
                         "item in this run. No gold, no thresholds, nothing item-specific.")
    ap.add_argument("--repair-instruction", action="store_true",
                    help="add the generic ranking/no-abnormality reasoning instruction "
                         "to the system prompt for items in the repair family. Contains "
                         "no gold, no threshold and nothing item-specific.")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore any existing checkpoint and regenerate from scratch. "
                         "The previous checkpoint is moved aside, never deleted.")
    a = ap.parse_args()

    ensure_dirs()
    with RunLogger(f"teacher_generate_{a.tag}") as log:
        pool = load_pool()
        log.info(f"TRAIN pool                {len(pool):>7}")
        if a.items_file:
            want = set(json.loads(Path(a.items_file).read_text()))
            sel = [i for i in pool if i.item_id in want]
            missing = want - {i.item_id for i in sel}
            if missing:
                raise SystemExit(f"{len(missing)} requested item_ids are not in the TRAIN "
                                 f"pool: {sorted(missing)[:5]}")
            log.info(f"targeted selection from {rel(Path(a.items_file))}")
        else:
            sel = stratified_sample(pool, a.n, SALT)
        rep = allocation_report(sel)
        log.info(f"selected                  {len(sel):>7}  "
                 f"({rep['cells']} cells, {rep['min_per_cell']}-{rep['max_per_cell']} each)")

        assert all(i.benchmark_split == GENERATION_SPLIT for i in sel), \
            "a non-TRAIN item entered supervision generation"

        projected = len(sel) * a.k * (a.max_turns // 2)
        log.info(f"projected API calls       ~{projected:>6}  "
                 f"(={len(sel)} items x {a.k} candidates x ~{a.max_turns // 2} turns)")

        if a.live and not a.yes:
            log.warn("--live requested without --yes; refusing to spend budget "
                     "unattended. Re-run with --yes.")
            return

        backend = make_backend("vertex" if a.live else "dry-run",
                               model_key=TEACHER_MODEL, role="teacher")
        log.info(f"backend: {backend.name} (live={backend.is_live})")

        ckpt = TRAJECTORIES / f"teacher_{a.tag}.partial.jsonl"
        done_keys: set[tuple] = set()
        resumed: list[dict] = []
        if ckpt.exists() and a.fresh:
            moved = ckpt.with_suffix(f".jsonl.superseded-{int(time.time())}")
            ckpt.rename(moved)
            log.warn(f"--fresh: previous checkpoint moved to {rel(moved)}")
        elif ckpt.exists():
            for line in open(ckpt):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    log.warn("checkpoint has a truncated final record; it will be redone")
                    continue
                k = (r["item_id"], r["candidate_index"])
                if k not in done_keys:
                    done_keys.add(k)
                    resumed.append(r)
            log.info(f"resuming: {len(resumed)} candidates already complete in "
                     f"{rel(ckpt)}")

        from concurrent.futures import ThreadPoolExecutor
        from threading import Lock
        stats = Counter()
        lock = Lock()
        done = [0]
        ckpt_fh = open(ckpt, "a", buffering=1)      # line-buffered append

        def one(job):
            item, k = job
            ep_backend = backend
            if backend.is_live:
                from v2.eval.frontier_baseline import _panel_path
                from v2.data.grounding import concepts_in
                from v2.eval.usability import panels_for
                panels = tuple(panels_for(item, concepts_in(item)))
                ep_backend = VertexImageBackend(model_key=TEACHER_MODEL, panels=panels)
            tr = run_episode(ep_backend, item, max_turns=a.max_turns,
                             candidate_index=k,
                             system=(none_repair_system(item)
                                     if a.none_repair_instruction
                                     else system_for(item) if a.repair_instruction
                                     else None))
            with lock:
                ckpt_fh.write(json.dumps(tr, default=str) + "\n")
                ckpt_fh.flush()
                os.fsync(ckpt_fh.fileno())
                stats["candidates"] += 1
                stats[f"stop:{tr['stop_reason']}"] += 1
                if tr["backend_failed"]:
                    stats["backend_failed"] += 1
                done[0] += 1
                if done[0] % 24 == 0:
                    log.info(f"  {done[0]}/{len(jobs)} new candidates")
            return tr

        jobs = [(item, k) for item in sel for k in range(a.k)
                if (item.item_id, k) not in done_keys]
        stats["resumed_from_checkpoint"] = len(resumed)
        log.info(f"candidates to generate    {len(jobs):>7}  "
                 f"(skipping {len(resumed)} already complete)")
        try:
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                fresh_out = list(ex.map(one, jobs))
        finally:
            ckpt_fh.close()
        out = resumed + fresh_out
        out.sort(key=lambda t: (t["item_id"], t["candidate_index"]))

        path = TRAJECTORIES / f"teacher_{a.tag}.jsonl"
        with open(path, "w") as fh:
            for t in out:
                fh.write(json.dumps(t, default=str) + "\n")
        log.info(f"finalised {len(out)} candidates "
                 f"({len(resumed)} resumed + {len(fresh_out)} new)")

        summary = {
            "tag": a.tag, "dry_run": not backend.is_live, "model": backend.name,
            "n_items": len(sel), "k": a.k, "n_candidates": len(out),
            "max_turns": a.max_turns,
            "generation_split": GENERATION_SPLIT,
            "splits_touched": sorted({i.benchmark_split for i in sel}),
            "sealed_split_touched": False,
            "selection_salt": SALT,
            "allocation": rep,
            "system_prompt_sha256": sha256_obj(system_prompt())[:20],
            "outcomes": dict(stats),
            "mean_turns": round(sum(len(t["turns"]) for t in out) / max(len(out), 1), 2),
            "mean_tool_calls": round(sum(t["summary"]["n_tool_calls"] for t in out)
                                     / max(len(out), 1), 2),
            "actual_backend_calls": backend.calls,
            "checkpoint": {"path": rel(ckpt), "resumed": len(resumed),
                           "generated_this_run": len(fresh_out)},
        }
        (RESULTS / f"v2_teacher_{a.tag}.json").write_text(
            json.dumps(summary, indent=1, default=str) + "\n")
        write_manifest(MANIFESTS / f"v2_teacher_{a.tag}.json",
                       produced_by="v2.teacher.generate",
                       inputs=[ITEMS_PATH], outputs=[path], config=vars(a),
                       summary=summary)
        log.table("generation", [{"k": k, "v": v} for k, v in summary["outcomes"].items()])
        log.info(f"mean turns {summary['mean_turns']} | mean tool calls "
                 f"{summary['mean_tool_calls']} | backend calls {backend.calls}")
        log.info(f"wrote {rel(path)}")


if __name__ == "__main__":
    main()
