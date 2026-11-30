#!/usr/bin/env python
"""Rebuild the paper tables from the released evaluation outputs.

    python scripts/reproduce_tables.py --data scores_aggregate/               # released counts, standard library
    python scripts/reproduce_tables.py --data <evaluation-output directory>
    python scripts/reproduce_tables.py --data <dir> --check     # only list missing inputs

With scores_aggregate/ (counts per subset and model pair), the count-based statistics are recomputed
by scripts/aggregate_tables.py and compared with scripts/expected/scores/.

The evaluation-output directory has the same layout as the repository
(data/, manifests/, results/). Files are linked into the repository, the
report scripts are run, and every regenerated table is compared line by line
with scripts/expected/. The script ends with one PASS/FAIL/MISSING line per table.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / "scripts" / "expected"

ADAPTERS = {
    "eva-reason-abl-raw": "eva_reason",
    "eva-rev-direct-sft": "direct_sft",
    "eva-rev-required-sft": "static_relevant_evidence",
    "eva-rev-exhaustive-sft": "full_evidence",
    "eva-rev-oneshot-sp-sft": "oneshot_selector",
    "eva-rev-recipe1-teacher": "teacher_only",
    "eva-q3-direct-sft": "qwen3vl4b_direct_sft",
    "eva-q3-required-sft": "qwen3vl4b_static_relevant_evidence",
    "eva-q3-eva-reason": "qwen3vl4b_eva_reason",
}

# (module, arguments, table written, paper item)
STEPS = [
    ("v2.paper.frontier_test", [], "results/v2/paper/frontier_test_public.md", "Table 1 (Tool-ON comparison)"),
    ("v2.paper.rev_report", [], "results/v2/paper/rev/ablations.md", "Matched controls, visual-input checks, cohort holdout"),
    ("v2.paper.rev_stats", [], "results/v2/paper/rev/cluster_stats.md", "Subject-cluster CIs, sign-flip, Holm"),
    ("v2.paper.rev_noimg", ["--report"], "results/v2/paper/rev/noimage_sensitivity.md", "Visual-input sensitivity"),
    ("v2.paper.rev_direct_analysis", [], "results/v2/paper/rev/rev_direct_sft_matched_analysis.md", "Direct-SFT analysis"),
    ("v2.paper.rev_teacher_only", [], "results/v2/paper/rev/eva_teacher_only/results.md", "Teacher-only training data"),
    ("v2.paper.oneshot", ["report"], "results/v2/paper/rev/oneshot_final/report.md", "One-Shot Selector"),
    ("v2.paper.rev_openloop", ["--report"], "results/v2/paper/rev/openloop.md", "Open-loop acquisition (D.6)"),
    ("v2.paper.rev_qwen3", ["report"], "results/v2/paper/rev/qwen3_backbone/results.md", "Qwen3-VL-4B backbone"),
    ("v2.paper.unseen_forms", ["report"], "results/v2/paper/rev/unseen_forms_final/report.md", "Unseen question forms (EVA-Reason)"),
    ("v2.paper.unseen_forms_direct", ["report"], "results/v2/paper/rev/unseen_forms_direct_sft/results.md", "Unseen question forms (Direct-SFT)"),
    ("v2.paper.rev_fewshot_prefix", [], "results/v2/paper/rev/fewshot_prefix/results.md", "Three-shot frontier models, option-prefix scoring"),
    ("v2.paper.rev_fewshot_families", [], "results/v2/paper/rev/fewshot_families.md", "Few-shot results by question family"),
    ("v2.paper.option_order", ["report"], "results/v2/paper/rev/option_composition/results.md", "Option-order perturbation"),
    ("v2.paper.local_timing", ["report"], "results/v2/paper/rev/local_timing/results.md", "Local wall-clock timing"),
    ("v2.paper.rev_inference_cost", [], "results/v2/paper/rev/inference_cost.md", "Inference efficiency"),
    ("v2.paper.rev_adaptive_stats", [], "results/v2/paper/rev/adaptive_stats.md", "Adaptive acquisition statistics"),
    ("v2.paper.rev_probe_ft_paired", [], "results/v2/paper/rev/probe_finetune_paired.md", "Fine-tuned visual probe (paired)"),
]

SKIP = ("sha", "checkpoint `", "log:", "generated", "Generated", "Code ", "code ")


def norm(path: Path) -> list[str]:
    """Table lines with run-specific provenance (paths, hashes, timestamps) removed."""
    out = []
    for line in path.read_text().splitlines():
        if "`" in line or any(s in line for s in SKIP):
            continue
        out.append(line.rstrip())
    return out


def link_inputs(data: Path) -> None:
    for src in sorted(p for p in data.rglob("*") if p.is_file() and p.name != "MANIFEST.tsv"):
        dst = ROOT / src.relative_to(data)
        if dst.exists() or dst.is_symlink():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src.resolve(), dst)
    for ck, name in ADAPTERS.items():
        d = ROOT / "data/v2/checkpoints" / ck / "best"
        a = ROOT / "adapters" / name
        if not a.is_dir():
            continue
        d.mkdir(parents=True, exist_ok=True)
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            if not (d / f).exists():
                os.symlink((a / f).resolve(), d / f)


def check_inputs(data: Path | None) -> list[str]:
    missing = []
    man = (data / "MANIFEST.tsv") if data else None
    if man and man.exists():
        for line in man.read_text().splitlines()[1:]:
            path, _, digest, _ = line.split("\t")
            p = ROOT / path
            if not p.exists():
                missing.append(path)
            elif hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                missing.append(path + " (sha256 mismatch)")
    for ck, name in ADAPTERS.items():
        if not any((d / "adapter_model.safetensors").exists()
                   for d in (ROOT / "adapters" / name, ROOT / "data/v2/checkpoints" / ck / "best")):
            missing.append(f"data/v2/checkpoints/{ck}/best/adapter_model.safetensors")
    return missing


def check_python() -> list[str]:
    need = ["torch", "transformers", "peft", "numpy", "scipy", "sklearn", "PIL", "nibabel", "yaml", "requests"]
    bad = []
    for m in need:
        try:
            __import__(m)
        except Exception as e:
            bad.append(f"{m}: {e.__class__.__name__}")
    return bad


NOT_FROM_SCORES = [
    ("Table 1: None-gold / No-abnormality L3 cells, answer rate, reach-sufficiency, tool calls, tokens, latency", "gold-derived cell membership; trajectories"),
    ("Matched controls: answer rate, reach-sufficiency, tool calls, evidence values per item", "trajectories"),
    ("Visual-input sensitivity: None-gold cell, no-image behaviour", "gold-derived cell membership; trajectories"),
    ("Direct-SFT analysis: question-type and template breakdowns, template-majority baseline, option-prior audit", "question templates and gold answers"),
    ("Teacher-only, One-Shot, Qwen3: behaviour and evidence statistics, training cost", "trajectories; training logs"),
    ("Unseen forms: majority baselines, tool calls, latency, Direct-SFT answer distribution", "gold answers; trajectories"),
    ("Local wall-clock timing; inference efficiency", "timing logs"),
    ("Adaptive acquisition statistics", "trajectories"),
    ("Fine-tuned visual probe", "probe labels (derived MRI measurements)"),
]


def scores_mode(data: Path) -> int:
    """Recompute the correctness-based results from scores/ only and compare with scripts/expected/scores/."""
    import json
    import re
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import score_tables as T
    out_dir = ROOT / "results" / "scores"; out_dir.mkdir(parents=True, exist_ok=True)
    cache, status = {}, []
    for _, what, fn, csvf in T.REPORTS:
        slug = re.sub(r"[^a-z0-9]+", "_", what.lower()).strip("_")
        if not (data / csvf).exists():
            status.append(("MISSING", what, csvf)); continue
        if csvf not in cache:
            cache[csvf] = T.Scores(data / csvf)
        comp = fn(cache[csvf])
        (out_dir / f"{slug}.json").write_text(json.dumps(comp, indent=1, ensure_ascii=False) + "\n")
        n, bad = T.check(comp, json.loads((EXPECTED / "scores" / f"{slug}.json").read_text()))
        status.append(("PASS" if not bad else "FAIL", what, f"{n} values" + ("" if not bad else f", {len(bad)} differ, e.g. {bad[0][0]}")))
    print()
    for s, what, info in status:
        print(f"{s:8s} {what:60s} {info}")
    n = sum(s == "PASS" for s, _, _ in status)
    print(f"\n{n}/{len(status)} correctness-based reports match (recomputed values in results/scores/)")
    print("\nNot recomputable from correctness scores:")
    for what, why in NOT_FROM_SCORES:
        print(f"  - {what}  [needs: {why}]")
    return int(n != len(status))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None, help="directory with the released evaluation outputs (data/, manifests/, results/)")
    ap.add_argument("--check", action="store_true", help="only report missing packages and inputs")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    if a.data and (a.data / "counts.csv").exists():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import aggregate_tables
        return aggregate_tables.check(a.data)
    if a.data and (a.data / "test_public_closed.csv").exists():
        return scores_mode(a.data)

    bad = check_python()
    for b in bad:
        print("MISSING-PACKAGE", b)
    if a.data:
        link_inputs(a.data)
    missing = check_inputs(a.data)
    for m in missing:
        print("MISSING-INPUT", m)
    if a.check:
        if not a.data:
            print("no --data given: only packages and adapters were checked")
        print(f"{len(bad)} missing packages, {len(missing)} missing inputs")
        return int(bool(bad or missing))

    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    status = []
    for mod, args, table, what in STEPS:
        r = subprocess.run([a.python, "-m", mod, *args], cwd=ROOT, env=env, capture_output=True, text=True)
        out, ref = ROOT / table, EXPECTED / table
        if r.returncode != 0:
            tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or [""]
            status.append(("FAIL", what, f"{mod} exited {r.returncode}: {tail[0][:160]}"))
        elif not out.exists():
            status.append(("FAIL", what, f"{table} not written"))
        elif not ref.exists():
            status.append(("NO-REFERENCE", what, table))
        else:
            A, B = norm(out), norm(ref)
            diff = sum(x != y for x, y in zip(A, B)) + abs(len(A) - len(B))
            status.append(("PASS" if diff == 0 else "FAIL", what, table if diff == 0 else f"{table}: {diff} lines differ from scripts/expected"))
    print()
    for s, what, info in status:
        print(f"{s:13s} {what:55s} {info}")
    n = sum(s == "PASS" for s, _, _ in status)
    print(f"\n{n}/{len(status)} tables match")
    return int(n != len(status))


if __name__ == "__main__":
    sys.exit(main())
