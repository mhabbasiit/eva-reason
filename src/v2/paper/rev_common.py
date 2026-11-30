#!/usr/bin/env python
"""Shared definitions for the matched controls and evidence interventions."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from v2.eval.tool_off import SYSTEM_DIRECT, direct_user
from v2.paths import ROOT
from v2.tools.executor import call_key, execute
from v2.tools.registry import available_tools, cohort_choices

OUT_DATA = ROOT / "data/v2/ablation/rev"
OUT_RES = ROOT / "results/v2/paper/rev"
CKPT = ROOT / "data/v2/checkpoints"
FROZEN = ROOT / "manifests/v2/eva_reason_v2_keep_frozen.json"
EVA_ADAPTER = CKPT / "eva-reason-abl-raw/best"            # the final reported EVA-Reason model
EVA_TAG = "qwen_abl_raw"
SEED = 20260919
BLANK_PANEL = OUT_DATA / "blank_contactsheet_768x256.png"

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def template_of(fr: dict) -> tuple:
    """(category, question_type, question with numbers masked) -- the benchmark template."""
    return (fr["category"], fr["question_type"], re.sub(r"\d+(\.\d+)?", "#", fr["question"]))


# The seven L3 MCQ question forms of the option-order and few-shot family analyses, as
# {"reasoning_mcq": [[category, "MCQ", question], ...], "anatomy_mcq": [...], "presence_mcq": [...]}.
# The wording belongs to NeuroQA and is not part of this repository; put the file next to your items.
_FAMILY_FILE = ROOT / "data" / "v2" / "items" / "family_clusters.json"
FAMILY_CLUSTERS = ({k: [tuple(x) for x in v] for k, v in json.loads(_FAMILY_FILE.read_text()).items()}
                   if _FAMILY_FILE.exists() else {})

HOLDOUT_COHORT = "ABCD"


SYSTEM_EXHAUSTIVE = """You are an expert neuroimaging analyst answering one question about one subject's brain MRI.

You are given the MRI panel(s), the question, and a block of quantitative evidence listing every measurement available for this subject. No further tools are available in this setting; all evidence is provided at once.

Respond with a single valid JSON object and nothing else:
  {"thought": "<how the evidence supports this conclusion>", "action": "FINAL", "answer": "<your answer>"}

Guidance:
- A measurement is a measured quantity, never a judgement. Interpretation is yours.
- For a question with answer options, "answer" must be exactly one of the listed options, verbatim.
- Do not write any text outside the JSON object."""


def exhaustive_evidence(item) -> tuple[str, dict]:
    """The one-shot evidence block."""
    live = set(available_tools(item)); ch = cohort_choices(item)
    calls = []
    if "subcortical_volume" in live:
        for s in ch["subcortical_volume"]["structure"]:
            for h in ("left", "right"):
                calls.append(("subcortical_volume", {"structure": s, "hemisphere": h}))
    if "cortical_thickness" in live:
        for r in ch["cortical_thickness"]["region"]:
            for h in ("left", "right"):
                calls.append(("cortical_thickness", {"region": r, "hemisphere": h}))
    if "cortical_volume" in live:
        for r in ch["cortical_volume"]["region"]:
            for h in ("left", "right"):
                calls.append(("cortical_volume", {"region": r, "hemisphere": h}))
    if "global_measure" in live:
        for g in ch["global_measure"]["measure"]:
            calls.append(("global_measure", {"measure": g}))
    if "normative_zscore" in live:
        for k in ch["normative_zscore"]["measurement"]:
            calls.append(("normative_zscore", {"measurement": k}))
    if "laterality" in live:
        for s in ch["laterality"]["structure"]:
            calls.append(("laterality", {"structure": s}))
    if "normalized_volume" in live and "intracranial_volume" in ch["global_measure"]["measure"]:
        for g in ch["global_measure"]["measure"]:
            if g != "intracranial_volume":
                calls.append(("normalized_volume", {"measure": g, "denominator": "intracranial_volume"}))
        if "whole_brain_volume" in ch["global_measure"]["measure"] and "total_ventricular_volume" in ch["global_measure"]["measure"]:
            calls.append(("normalized_volume", {"measure": "total_ventricular_volume", "denominator": "whole_brain_volume"}))
    if "subject_context" in live:
        for f in ("age", "sex", "site"):
            calls.append(("subject_context", {"field": f}))
    groups: dict[str, list[str]] = {}
    n_ok = n_err = n_values = 0
    num = lambda x: (f"{x:.4f}" if abs(x) < 10 else f"{x:.1f}").rstrip("0").rstrip(".")   # plain decimal, never scientific
    unit_of: dict[str, str] = {}
    for tool, args in calls:
        r = execute(item, tool, args)
        if not r.ok:
            n_err += 1; continue
        n_ok += 1
        v = r.value
        if tool == "subcortical_volume":
            lab = f"{args['hemisphere']} {args['structure']}"; val = num(v); n_values += 1
        elif tool == "cortical_thickness":
            lab = f"{args['hemisphere']} {args['region']}"; val = num(v); n_values += 1
        elif tool == "cortical_volume":
            lab = f"{args['hemisphere']} {args['region']}"; val = num(v); n_values += 1
        elif tool == "global_measure":
            lab = args["measure"]; val = num(v); n_values += 1
        elif tool == "normative_zscore":
            lab = args["measurement"]; val = f"{v:+.2f}"; n_values += 1
        elif tool == "laterality":
            lab = args["structure"]; val = f"left {num(v['left'])}, right {num(v['right'])}, smaller={v['smaller_side']}, asymmetry_index={v['asymmetry_index']:+.4f}"; n_values += 4
        elif tool == "normalized_volume":
            lab = f"{args['measure']} / {args['denominator']}"; val = f"{v['percent']:.3f}%"; n_values += 1
        else:  # subject_context
            lab = args["field"]; val = (f"{v['age']} ({v['age_type']})" if isinstance(v, dict) else str(v)); n_values += 1
        if r.unit and tool not in unit_of:
            unit_of[tool] = r.unit
        groups.setdefault(tool, []).append(f"{lab}: {val}")
    lines = ["Quantitative evidence (every measurement available for this subject through the evidence interface; values are measured quantities, not judgements):"]
    order = ["subject_context", "global_measure", "subcortical_volume", "cortical_thickness", "cortical_volume", "normative_zscore", "laterality", "normalized_volume"]
    for tool in order:
        if tool not in groups:
            continue
        unit = f" [{unit_of[tool]}]" if tool in unit_of and tool not in ("laterality", "normalized_volume", "subject_context") else ""
        note = {"normative_zscore": " (deviation from an age/sex/site-conditioned normative model)",
                "laterality": " (asymmetry_index = (left - right) / mean; positive = left larger)",
                "normalized_volume": " (numerator as a percentage of the denominator)"}.get(tool, "")
        lines.append(f"  {tool}{unit}{note}:")
        for s in groups[tool]:
            lines.append(f"    - {s}")
    return "\n".join(lines), {"n_calls": len(calls), "n_ok": n_ok, "n_unavailable": n_err, "n_values": n_values}


def exhaustive_user(state: dict, block: str) -> str:
    """The Tool-OFF user turn with the one-shot evidence block inserted before the closing instruction."""
    base = direct_user(state)
    head, _, tail = base.rpartition("\n\n")
    assert tail.startswith("Give your final answer")
    return head + "\n\n" + block + "\n\nGive your final answer from the MRI panel(s) and the quantitative evidence above. Return the single JSON object now."


def gold_final_target(item) -> str:
    """Target of the direct / exhaustive SFT."""
    return json.dumps({"action": "FINAL", "answer": str(item.gold_answer)})


def blank_panel() -> Path:
    """A constant black 768x256 RGB PNG, the exact size/mode of every frozen contact sheet."""
    if not BLANK_PANEL.exists():
        from PIL import Image
        BLANK_PANEL.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (768, 256), (0, 0, 0)).save(BLANK_PANEL)
    return BLANK_PANEL


__all__ = ["OUT_DATA", "OUT_RES", "CKPT", "FROZEN", "EVA_ADAPTER", "EVA_TAG", "SEED", "sha", "template_of",
           "FAMILY_CLUSTERS", "HOLDOUT_COHORT",
           "SYSTEM_DIRECT", "SYSTEM_EXHAUSTIVE", "direct_user", "exhaustive_user", "exhaustive_evidence",
           "gold_final_target", "blank_panel", "call_key"]
