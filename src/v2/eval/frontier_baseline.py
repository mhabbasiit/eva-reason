#!/usr/bin/env python
"""Tool-ON evaluation of frontier and local models on a frozen split.

    PYTHONPATH=src python -m v2.eval.frontier_baseline --model claude   # LIVE
    PYTHONPATH=src python -m v2.eval.frontier_baseline --model gemini   # LIVE
    PYTHONPATH=src python -m v2.eval.frontier_baseline --report
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from v2.data.items import read_jsonl
from v2.episode.env import DEFAULT_MAX_TURNS
from v2.paths import ITEMS, MANIFESTS, RESULTS, rel
from v2.teacher.agent1 import run_episode
from v2.util.llm import VertexImageBackend
from v2.util.logging import RunLogger

FREEZE = MANIFESTS / "eva_reason_v2_keep_frozen.json"
MODELS = {"claude": "claude-sonnet-4-6", "gemini": "gemini-2.5-pro",
          "gpt55": "gpt-5.5", "gpt4o": "gpt-4o", "claude_opus5": "claude-opus-5", "claude_sonnet5": "claude-sonnet-5",
          "gemini_flash": "gemini-2.5-flash", "llama4_maverick": "llama-4-maverick",
          "medgemma_4b": "google/medgemma-4b-it@290cda5e",          # local, Gemma-3 4B medical VLM
          "qwen": "Qwen/Qwen2.5-VL-3B-Instruct@66285546",
          "qwen_abl_raw": "Qwen/Qwen2.5-VL-3B-Instruct@66285546+eva-reason-abl-raw+router"}   # EVA-Reason
LOCAL = {"qwen", "medgemma_4b", "qwen_abl_raw"}
OUT = RESULTS / "baselines"
SUMMARY = RESULTS / "frontier_baseline_summary.json"
BY_ITEM = RESULTS / "frontier_baseline_by_item.csv"
PRIMARY = ("YN", "MCQ")
LEVELS = ("L1_DIRECT", "L2_COMPOSITIONAL", "L3_ADAPTIVE_REASONING")


_PUNCT = re.compile(r"[\s.,;:!?'\"()\[\]]+")


def canon(s: str) -> str:
    """Canonicalise for exact match."""
    t = str(s or "").strip().lower()
    t = re.sub(r"^\(?[a-d][).:]\s+", "", t)
    t = t.replace("–", "-").replace("—", "-").replace(" ", " ")
    t = _PUNCT.sub(" ", t)
    return " ".join(t.split())


def score(final: str | None, gold: str, answer_space) -> bool | None:
    """-> True/False for a closed answer space, None when there is nothing to score."""
    if not answer_space:
        return None
    if final is None:
        return False
    c = canon(final)
    if c == canon(gold):
        return True
    hits = [o for o in answer_space if canon(o) == c]
    return bool(hits) and canon(hits[0]) == canon(gold)


def frozen_split(split: str):
    """Frozen records for one split, joined to the items carrying the hidden evidence."""
    frozen = {r["item_id"]: r for r in json.loads(FREEZE.read_text())["items"]
              if r["split"] == split}
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    pairs, bad = [], []
    for iid, fr in sorted(frozen.items()):
        it = items.get(iid)
        if it is None:
            bad.append((iid, "absent from the items file"))
            continue
        for field, got, want in (("question", it.asked(), fr["question"]),
                                 ("gold", str(it.gold_answer), str(fr["gold_answer"])),
                                 ("split", it.benchmark_split, fr["split"]),
                                 ("format", it.question_type, fr["question_type"])):
            if got != want:
                bad.append((iid, f"{field}: {got!r} != frozen {want!r}"))
                break
        else:
            pairs.append((it, fr))
    return pairs, bad


def frozen_test_public():
    """Frozen records joined to the items that carry the hidden evidence, with the join verified field by field."""
    frozen = {r["item_id"]: r for r in json.loads(FREEZE.read_text())["items"]
              if r["split"] == "test_public"}
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    pairs, bad = [], []
    for iid, fr in sorted(frozen.items()):
        it = items.get(iid)
        if it is None:
            bad.append((iid, "absent from the items file"))
            continue
        for field, got, want in (("question", it.asked(), fr["question"]),
                                 ("gold", str(it.gold_answer), str(fr["gold_answer"])),
                                 ("split", it.benchmark_split, fr["split"]),
                                 ("format", it.question_type, fr["question_type"])):
            if got != want:
                bad.append((iid, f"{field}: {got!r} != frozen {want!r}"))
                break
        else:
            pairs.append((it, fr))
    return pairs, bad


def run(model_key: str, tag: str, workers: int, log, shard=(0, 1),
        device: str = "cuda:0", split: str = "test_public",
        adapter: str | None = None, items_file: str | None = None, router: bool = False) -> Path:
    if split == "test_private":
        raise SystemExit("test_private is SEALED and is never evaluated")
    pairs, bad = frozen_split(split)
    if bad:
        for b in bad[:5]:
            log.info(f"FROZEN MISMATCH {b}")
        raise SystemExit(f"aborting: {len(bad)} items disagree with the freeze")
    log.info(f"{len(pairs)} frozen {split} items verified against the manifest")
    if items_file:
        keep = set(json.loads(Path(items_file).read_text())["items"])
        pairs = [(it, fr) for it, fr in pairs if it.item_id in keep]
        log.info(f"restricted to {len(pairs)} items listed in {items_file}")

    traj_path = OUT / f"{tag}_{split}_trajectories.jsonl"
    pred_path = OUT / f"{tag}_{split}_predictions.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if traj_path.exists():
        done = {json.loads(l)["item_id"] for l in traj_path.open()
                if not json.loads(l).get("backend_failed")}
    todo = [(it, fr) for it, fr in pairs if it.item_id not in done]
    if shard[1] > 1:
        todo = [x for i, x in enumerate(todo) if i % shard[1] == shard[0]]
        traj_path = traj_path.with_suffix(f".shard{shard[0]}.jsonl")
        pred_path = pred_path.with_suffix(f".shard{shard[0]}.jsonl")
        tf_pf = None
    log.info(f"{tag}: {len(todo)} to run ({len(done)} already done) with {model_key}")

    lock = __import__("threading").Lock()
    tf, pf = traj_path.open("a"), pred_path.open("a")
    t0, n = time.time(), 0

    def one(pair):
        it, fr = pair
        panels = tuple(_panel_path(p) for p in fr["panels"])
        if tag == "medgemma_4b":
            from v2.util.medgemma_backend import MedGemmaBackend
            backend = MedGemmaBackend(panels=panels, device=device)
        elif tag in LOCAL:
            from v2.util.qwen_backend import QwenBackend
            backend = QwenBackend(panels=panels, device=device, adapter=adapter)
        else:
            backend = VertexImageBackend(model_key=model_key, panels=panels)
        if router:
            from v2.router.semantic import RoutedEpisode
            tr = run_episode(backend, it, max_turns=DEFAULT_MAX_TURNS, episode_cls=RoutedEpisode)
        else:
            tr = run_episode(backend, it, max_turns=DEFAULT_MAX_TURNS)
        tr["baseline"] = tag
        tr["panels"] = [p.name for p in panels]
        s = tr["summary"]
        pred = {"item_id": it.item_id, "baseline": tag, "model": model_key,
                "cohort": it.cohort, "category": it.category,
                "question_type": it.question_type, "level": fr["depth"]["level"],
                "final_answer": tr["final_answer"], "gold_answer": it.gold_answer,
                "correct": score(tr["final_answer"], it.gold_answer, it.answer_space),
                "scored_objectively": bool(it.answer_space),
                "n_turns": s["n_turns"], "n_tool_calls": s["n_tool_calls"],
                "distinct_calls": s["distinct_calls"], "stop_reason": s["stop_reason"],
                "backend_failed": tr["backend_failed"],
                "n_backend_errors": len(tr["backend_errors"])}
        return tr, pred

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tr, pred in ex.map(one, todo):
            with lock:
                tf.write(json.dumps(tr, default=str) + "\n"); tf.flush()
                pf.write(json.dumps(pred, default=str) + "\n"); pf.flush()
                n += 1
                if n % 100 == 0:
                    el = time.time() - t0
                    log.info(f"{tag} {n}/{len(todo)} in {el:.0f}s "
                             f"(eta {el/n*(len(todo)-n):.0f}s)")
    tf.close(); pf.close()
    return pred_path


def merge_shards(tag: str, log, split: str = "test_public") -> None:
    """Fold shard files back into the canonical pair, de-duplicating on item_id."""
    for kind in ("predictions", "trajectories"):
        base = OUT / f"{tag}_{split}_{kind}.jsonl"
        rows = {}; shard_ids = set()
        for f in sorted(OUT.glob(f"{tag}_{split}_{kind}.shard*.jsonl")):
            for l in f.open():
                r = json.loads(l)
                if r.get("backend_failed") and r["item_id"] in rows and not json.loads(rows[r["item_id"]]).get("backend_failed"):
                    continue
                rows[r["item_id"]] = l; shard_ids.add(r["item_id"])
        if base.exists():
            for l in base.open():
                r = json.loads(l)
                cur = rows.get(r["item_id"])
                if cur is None or (json.loads(cur).get("backend_failed") and not r.get("backend_failed")) or (not r.get("backend_failed") and not json.loads(cur).get("backend_failed") and r["item_id"] not in shard_ids):
                    rows[r["item_id"]] = l
        base.write_text("".join(rows[k] for k in sorted(rows)))
        log.info(f"merged {len(rows)} rows -> {rel(base)}")


def _panel_path(name: str) -> Path:
    from v2.eval.usability import PANEL_ROOTS
    stem = name.replace("_contactsheet.png", "")
    for root in PANEL_ROOTS:
        p = root / stem / name
        if p.exists():
            return p
    raise FileNotFoundError(name)


def load_preds(tag):
    p = OUT / f"{tag}_test_public_predictions.jsonl"
    d = {}
    if p.exists():
        for l in p.open():
            r = json.loads(l)
            d[r["item_id"]] = r
    return d


def acc(rows):
    r = [x for x in rows if x["scored_objectively"]]
    k = sum(1 for x in r if x["correct"])
    return {"n": len(r), "correct": k, "acc": round(k / len(r), 4) if r else None}


def report(log) -> None:
    frozen = {r["item_id"]: r for r in json.loads(FREEZE.read_text())["items"]
              if r["split"] == "test_public"}
    preds = {t: load_preds(t) for t in MODELS}
    out = {"freeze": "eva-reason-v2-keep-1", "split": "test_public",
           "n_frozen_items": len(frozen),
           "primary_track": "YN + MCQ, canonicalised exact match, no judge",
           "open_track": "run and preserved, NOT scored here",
           "models": {}}
    for tag, model in MODELS.items():
        P = preds[tag]
        if not P:
            continue
        rows = list(P.values())
        prim = [r for r in rows if r["question_type"] in PRIMARY]
        by = lambda f, sub=prim: {k: acc([r for r in sub if r[f] == k])
                                  for k in sorted({r[f] for r in sub})}
        tc = sorted(r["n_tool_calls"] for r in rows)
        tn = sorted(r["n_turns"] for r in rows)
        out["models"][tag] = {
            "model": model, "n_items_run": len(rows),
            "primary_overall": acc(prim),
            "primary_YN": acc([r for r in prim if r["question_type"] == "YN"]),
            "primary_MCQ": acc([r for r in prim if r["question_type"] == "MCQ"]),
            "by_level": by("level"),
            "L2_plus_L3": acc([r for r in prim if r["level"] != LEVELS[0]]),
            "by_category": by("category"), "by_cohort": by("cohort"),
            "open_items_run": sum(1 for r in rows if r["question_type"] == "Open"),
            "tool_use": {
                "mean_tool_calls": round(sum(tc) / len(tc), 2) if tc else None,
                "median_tool_calls": tc[len(tc) // 2] if tc else None,
                "mean_turns": round(sum(tn) / len(tn), 2) if tn else None,
                "no_tool_rate": round(sum(1 for x in tc if x == 0) / len(tc), 4)
                if tc else None,
                "max_turn_rate": round(sum(
                    1 for r in rows if r["stop_reason"] == "max_turns") / len(rows), 4),
                "backend_failure_rate": round(sum(
                    1 for r in rows if r["backend_failed"]) / len(rows), 4),
                "stop_reasons": dict(Counter(r["stop_reason"] for r in rows)),
            },
            "crosstab_category_by_level": {
                c: {lv: acc([r for r in prim if r["category"] == c
                             and r["level"] == lv]) for lv in LEVELS}
                for c in sorted({r["category"] for r in prim})},
            "crosstab_format_by_level": {
                f: {lv: acc([r for r in prim if r["question_type"] == f
                             and r["level"] == lv]) for lv in LEVELS}
                for f in PRIMARY},
        }
    if all(preds[t] for t in MODELS):
        a, b = preds["claude"], preds["gemini"]
        shared = [i for i in a if i in b and a[i]["scored_objectively"]
                  and a[i]["question_type"] in PRIMARY]
        cell = Counter((a[i]["correct"], b[i]["correct"]) for i in shared)
        na = sum(1 for i in shared if a[i]["correct"])
        nb = sum(1 for i in shared if b[i]["correct"])
        out["paired"] = {
            "n_shared_primary_items": len(shared),
            "both_correct": cell[(True, True)],
            "claude_only": cell[(True, False)], "gemini_only": cell[(False, True)],
            "both_wrong": cell[(False, False)],
            "claude_acc": round(na / len(shared), 4) if shared else None,
            "gemini_acc": round(nb / len(shared), 4) if shared else None,
            "paired_difference": round((na - nb) / len(shared), 4) if shared else None,
            "both_wrong_by_level": {
                lv: sum(1 for i in shared if not a[i]["correct"]
                        and not b[i]["correct"]
                        and frozen[i]["depth"]["level"] == lv) for lv in LEVELS},
            "both_wrong_by_category": {
                c: sum(1 for i in shared if not a[i]["correct"]
                       and not b[i]["correct"] and frozen[i]["category"] == c)
                for c in sorted({frozen[i]["category"] for i in shared})},
            "L3_only": {
                "n": sum(1 for i in shared
                         if frozen[i]["depth"]["level"] == LEVELS[2]),
                "claude": acc([a[i] for i in shared
                               if frozen[i]["depth"]["level"] == LEVELS[2]]),
                "gemini": acc([b[i] for i in shared
                               if frozen[i]["depth"]["level"] == LEVELS[2]]),
                "claude_wrong": sum(1 for i in shared if not a[i]["correct"]
                                    and frozen[i]["depth"]["level"] == LEVELS[2]),
                "gemini_wrong": sum(1 for i in shared if not b[i]["correct"]
                                    and frozen[i]["depth"]["level"] == LEVELS[2]),
                "both_wrong": sum(1 for i in shared if not a[i]["correct"]
                                  and not b[i]["correct"]
                                  and frozen[i]["depth"]["level"] == LEVELS[2])},
        }
    SUMMARY.write_text(json.dumps(out, indent=1, default=str) + "\n")

    fields = ["item_id", "cohort", "category", "question_type", "level", "gold_answer"]
    with BY_ITEM.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields + [
            f"{t}_{k}" for t in MODELS
            for k in ("final_answer", "correct", "n_tool_calls", "n_turns",
                      "stop_reason")])
        w.writeheader()
        for iid, fr in sorted(frozen.items()):
            row = {"item_id": iid, "cohort": fr["cohort"], "category": fr["category"],
                   "question_type": fr["question_type"],
                   "level": fr["depth"]["level"], "gold_answer": fr["gold_answer"]}
            for t in MODELS:
                r = preds[t].get(iid, {})
                for k in ("final_answer", "correct", "n_tool_calls", "n_turns",
                          "stop_reason"):
                    row[f"{t}_{k}"] = r.get(k, "")
            w.writerow(row)
    for tag, m in out["models"].items():
        log.info(f"{tag}: primary {m['primary_overall']} | YN {m['primary_YN']['acc']} "
                 f"| MCQ {m['primary_MCQ']['acc']}")
    if "paired" in out:
        log.info(f"paired: {out['paired']}")
    log.info(f"wrote {rel(SUMMARY)} and {rel(BY_ITEM)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--shard", default="0/1", help="i/n split for multi-GPU runs")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--split", default="test_public",
                    help="frozen split to evaluate (val or test_public)")
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter directory (an EVA-Reason checkpoint)")
    ap.add_argument("--merge", action="store_true",
                    help="merge shard files back into one prediction/trajectory file")
    ap.add_argument("--items", default=None,
                    help="JSON manifest with an 'items' list: evaluate only that subset of the split")
    ap.add_argument("--router", action="store_true",
                    help="execute tool calls through the semantic router / action mask (v2.router)")
    a = ap.parse_args()
    with RunLogger("frontier_baseline") as log:
        if a.merge and a.model:
            merge_shards(a.model, log, a.split)
        elif a.model:
            i, n = (int(x) for x in a.shard.split("/"))
            w = 1 if a.model in LOCAL else a.workers
            run(MODELS[a.model], a.model, w, log, shard=(i, n), device=a.device,
                split=a.split, adapter=a.adapter, items_file=a.items, router=a.router)
        if a.report or not a.model:
            report(log)


if __name__ == "__main__":
    main()
