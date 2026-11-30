#!/usr/bin/env python
"""Controlled 279-subject task.

    PYTHONPATH=src python -m v2.paper.rev_probe_evidence --model qwen      --cond evidence --device cuda:1
    PYTHONPATH=src python -m v2.paper.rev_probe_evidence --model claude_sonnet5 --cond mri
    PYTHONPATH=src python -m v2.paper.rev_probe_evidence --report
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import time

from v2.data import cohorts as C
from v2.eval.frontier_baseline import MODELS
from v2.paper.rev_common import OUT_RES
from v2.paper.visual_probe import CLASSES, IDX, Q_GEN, SYSTEM_GEN, subjects
from v2.paths import ROOT, rel
from v2.util.logging import RunLogger

OUT = ROOT / "results/v2/paper/rev/probe_evidence"
KEYS = [("left_LatVentricle_volume", "left lateral ventricle volume"), ("right_LatVentricle_volume", "right lateral ventricle volume"),
        ("total_ventricular_volume", "total ventricular volume"), ("intracranial_volume", "estimated total intracranial volume"),
        ("whole_brain_volume", "whole-brain volume")]
LOCAL = {"qwen"}
ZKEYS = [("left_LatVentricle_volume", "left lateral ventricle volume"), ("right_LatVentricle_volume", "right lateral ventricle volume")]


def raw_values(subject: str) -> dict:
    h = hashlib.sha256(f"HCP-YA|{subject}".encode()).hexdigest()[:16]
    pos = C.resolve_row("HCP-YA", h, None)
    assert pos is not None, subject
    v = C.measurement_values("HCP-YA", pos)
    return {k: v[k] for k, _ in KEYS}


def evidence_block(subject: str) -> str:
    v = raw_values(subject)
    lines = [f"  {label}: {v[k]:,.0f} mm^3" for k, label in KEYS]
    return ("Quantitative measurements for this subject (FreeSurfer volumes, provided in advance):\n" + "\n".join(lines))


def zscore_block(subject: str) -> str:
    from v2.tools import normative as NORM
    lines = []
    for k, label in ZKEYS:
        z, why = NORM.zscore("HCP-YA", str(subject), k)
        lines.append(f"  normative_zscore({k}) -> {{\"value\": {z:+.4f}, \"unit\": \"z\"}}" if z is not None else f"  normative_zscore({k}) -> {{\"error\": \"{why}\"}}")
    return ("Normative deviation for this subject, as returned by the measurement interface\n"
            "(deviation from the PCNtoolkit braincharts lifespan_57K_82sites normative model, covariates age, sex, site; distributional, not clinical):\n" + "\n".join(lines))


def prompt_for(r, cond: str) -> str:
    q = Q_GEN.format(age=r["age"], sex=r["sex"])
    if cond == "mri":
        return q
    head, _, tail = q.rpartition("\n\n")
    block = evidence_block(r["subject"]) if cond == "evidence" else zscore_block(r["subject"])
    return head + "\n\n" + block + "\n\n" + tail


def backend_for(tag, panels, device):
    if tag in LOCAL:
        from v2.util.qwen_backend import QwenBackend
        return QwenBackend(panels=panels, device=device, max_new_tokens=16)
    from v2.util.llm import VertexImageBackend
    return VertexImageBackend(model_key=MODELS[tag], panels=panels)


def run(tag, cond, device, workers, log, shard=(0, 1)):
    from concurrent.futures import ThreadPoolExecutor
    rows = subjects(); OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{tag}_{cond}.jsonl"
    done = {json.loads(l)["subject"] for l in p.open()} if p.exists() else set()
    todo = [r for r in rows if r["subject"] not in done]
    if shard[1] > 1:
        todo = [x for i, x in enumerate(todo) if i % shard[1] == shard[0]]
        p = p.with_suffix(f".shard{shard[0]}.jsonl")
    log.info(f"{tag} [{cond}]: {len(rows)} subjects, {len(todo)} to run")
    fh = p.open("a"); lock = __import__("threading").Lock(); t0 = time.time(); n = 0

    def one(r):
        b = backend_for(tag, tuple(r["tiles"]), device)
        usr = prompt_for(r, cond)
        resp = b.complete(SYSTEM_GEN, usr)
        txt = resp.text if resp.ok else ""
        m = re.search(r"\b(LOW|NORMAL|HIGH)\b", txt.upper())
        return {"subject": r["subject"], "cond": cond, "model": MODELS.get(tag, tag), "gold": r["label"],
                "pred": m.group(1) if m else None, "raw": txt[:300], "ok": bool(resp.ok), "prompt_sha256": hashlib.sha256(usr.encode()).hexdigest()[:16]}

    with ThreadPoolExecutor(max_workers=1 if tag in LOCAL else workers) as ex:
        for rec in ex.map(one, todo):
            with lock:
                fh.write(json.dumps(rec) + "\n"); fh.flush(); n += 1
                if n % 50 == 0:
                    log.info(f"{tag} {cond} {n}/{len(todo)} ({time.time()-t0:.0f}s)")
    fh.close()


def bal_acc(gold, pred):
    out = []
    for c in CLASSES:
        ids = [i for i, g in enumerate(gold) if g == c]
        if ids:
            out.append(sum(1 for i in ids if pred[i] == c) / len(ids))
    return sum(out) / len(out)


def report(log):
    import numpy as np
    rows = subjects(); gold = {r["subject"]: r["label"] for r in rows}
    per_class = collections.Counter(r["label"] for r in rows)
    vals = {c: [] for c in CLASSES}
    for r in rows:
        vals[r["label"]].append(raw_values(r["subject"]))
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "n_subjects": len(rows), "per_class": dict(per_class),
           "task": "3-way bilateral-concordant lateral-ventricle normative band (LOW/NORMAL/HIGH), identical subjects/labels/images to the frozen visual probe",
           "evidence_fields": [k for k, _ in KEYS], "leakage_policy": "normative z-scores (the band variable) are never shown; raw volumes only, no thresholds/percentiles/bands",
           "raw_value_ranges_by_class": {c: {k: {"min": round(min(v[k] for v in vals[c])), "median": round(float(np.median([v[k] for v in vals[c]]))), "max": round(max(v[k] for v in vals[c]))} for k, _ in KEYS} for c in CLASSES},
           "results": {}}
    for f in sorted(OUT.glob("*.jsonl")):
        tag, cond = f.stem.rsplit("_", 1)
        R = {json.loads(l)["subject"]: json.loads(l) for l in f.open()}
        have = [r["subject"] for r in rows if r["subject"] in R]
        g = [gold[s] for s in have]; p = [R[s]["pred"] for s in have]
        out["results"].setdefault(tag, {})[cond] = {
            "n": len(have), "balanced_accuracy": round(bal_acc(g, p), 4), "accuracy": round(sum(1 for a, b in zip(g, p) if a == b) / len(have), 4),
            "prediction_distribution": dict(collections.Counter(p)), "per_class_recall": {c: round(sum(1 for a, b in zip(g, p) if a == c and b == c) / max(1, sum(1 for a in g if a == c)), 3) for c in CLASSES},
            "parse_rate": round(sum(1 for x in p if x) / len(have), 3), "file": rel(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    gp = ROOT / "results/v2/paper/visual_probe/gen_qwen.jsonl"
    if gp.exists():
        G = {json.loads(l)["subject"]: json.loads(l) for l in gp.open() if json.loads(l)["form"] == "tiles12"}
        have = [r["subject"] for r in rows if r["subject"] in G]; g = [gold[s] for s in have]; p = [G[s]["pred"] for s in have]
        out["results"].setdefault("qwen", {})["mri (frozen visual_probe run)"] = {"n": len(have), "balanced_accuracy": round(bal_acc(g, p), 4),
                                                                                  "prediction_distribution": dict(collections.Counter(p)), "file": rel(gp)}
    OUT_RES.mkdir(parents=True, exist_ok=True)
    (OUT_RES / "probe_evidence.json").write_text(json.dumps(out, indent=1) + "\n")
    md = [f"# Controlled 279-subject task: MRI-only vs MRI + quantitative evidence", "",
          f"{out['n_subjects']} HCP-YA subjects ({out['per_class']}); same labels, images and 3-way question as the frozen visual probe. No training, no tools, one call per subject. Chance = 0.333.", "",
          "Evidence block (raw FreeSurfer volumes only; normative z-scores, thresholds, percentiles and bands are never shown): " + ", ".join(l for _, l in KEYS), "",
          "| Model | condition | n | balanced acc | per-class recall (LOW/NORMAL/HIGH) | prediction distribution |", "|---|---|---:|---:|---|---|"]
    for tag, conds in out["results"].items():
        for cond, r in conds.items():
            rc = r.get("per_class_recall", {})
            md.append("| %s | %s | %d | **%.3f** | %s | %s |" % (tag, cond, r["n"], r["balanced_accuracy"],
                      "/".join(f"{rc.get(c, float('nan')):.2f}" for c in CLASSES) if rc else "—", json.dumps(r["prediction_distribution"])))
    md += ["", "Raw-value ranges by class (for judging separability of the evidence):", "", "| class | total ventricular volume min / median / max |", "|---|---|"]
    for c in CLASSES:
        v = out["raw_value_ranges_by_class"][c]["total_ventricular_volume"]; md.append("| %s | %s / %s / %s |" % (c, f"{v['min']:,}", f"{v['median']:,}", f"{v['max']:,}"))
    md.append("")
    (OUT_RES / "probe_evidence.md").write_text("\n".join(md) + "\n"); log.info("\n" + "\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model"); ap.add_argument("--cond", choices=["mri", "evidence", "zscore"]); ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--report", action="store_true"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    with RunLogger(f"rev_probe_evidence_{a.model or 'report'}_{a.cond or ''}") as log:
        if a.model and a.merge:
            base = OUT / f"{a.model}_{a.cond}.jsonl"; rows = {}
            for f in [base] + sorted(OUT.glob(f"{a.model}_{a.cond}.shard*.jsonl")):
                if f.exists():
                    for l in f.open():
                        r = json.loads(l); rows[r["subject"]] = l
            base.write_text("".join(rows[k] for k in sorted(rows))); log.info(f"merged {len(rows)} -> {rel(base)}")
        elif a.model:
            run(a.model, a.cond, a.device, a.workers, log, tuple(int(x) for x in a.shard.split("/")))
        if a.report or not a.model:
            report(log)


if __name__ == "__main__":
    main()
