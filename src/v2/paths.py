#!/usr/bin/env python
"""Canonical paths for EVA-Reason v2."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data" / "raw"
COHORT_METADATA = RAW / "cohort_metadata"
NEUROQA_TEMPLATES = RAW / "neuroqa_templates" / "neuroqa_205_templates_edited.json"
NEUROQA_MANIFEST = RAW / "splits" / "neuroqa_manifest.json"
SPLIT_MANIFEST = RAW / "splits" / "split_manifest.json"
EXTERNAL = ROOT / "data" / "external"          # PCNtoolkit braincharts model

V2_DATA = ROOT / "data" / "v2"
ITEMS = V2_DATA / "items"
TRAJECTORIES = V2_DATA / "trajectories"
JUDGMENTS = V2_DATA / "judgments"
SFT_DATA = V2_DATA / "sft"
CACHE = V2_DATA / "cache"
PANELS = V2_DATA / "panels"

CONFIGS = ROOT / "configs" / "v2"
MANIFESTS = ROOT / "manifests" / "v2"
RESULTS = ROOT / "results" / "v2"
DOCS = ROOT / "docs" / "v2"
LOGS = ROOT / "logs" / "v2"

WRITABLE = (V2_DATA, ITEMS, TRAJECTORIES, JUDGMENTS, SFT_DATA, CACHE, PANELS,
            MANIFESTS, RESULTS, DOCS, LOGS)

V1_ROOT = ROOT.parent / "reason"


def assert_v2_tree() -> None:
    """Refuse to run inside the v1 project."""
    if ROOT.resolve() == V1_ROOT.resolve():
        raise RuntimeError(
            f"v2 code is running with ROOT={ROOT}, which is the v1 project. "
            "v2 must never modify the original tree.")


def ensure_dirs() -> None:
    """Create the writable v2 directories."""
    assert_v2_tree()
    for d in WRITABLE:
        d.mkdir(parents=True, exist_ok=True)


def rel(p: Path) -> str:
    """Path relative to ROOT, for logs and manifests."""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)
