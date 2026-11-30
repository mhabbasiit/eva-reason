#!/usr/bin/env python
"""Render the MRI panels of the frozen items (no model or API calls).

    PYTHONPATH=src python scripts/render_panels.py [--split test_public] [--workers 8]

Run after scripts/prepare_inputs.py and v2.data.build_items, before v2.data.freeze_keep. Panels are
drawn from the T1 file named in each cohort table (T1w_image_path) and written to data/v2/panels/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2.data.items import read_jsonl  # noqa: E402
from v2.eval.usability import render_missing  # noqa: E402
from v2.paths import ITEMS  # noqa: E402
from v2.util.logging import RunLogger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="", help="only this split (default: all frozen items)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    keep = json.loads((ITEMS / "manifests" / "keep_proposed.json").read_text())["item_ids"]
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    sel = [items[k] for k in keep if k in items and (not a.split or items[k].benchmark_split == a.split)]
    with RunLogger("render_panels") as log:
        log.info(f"{len(sel)} items")
        render_missing(sel, log, workers=a.workers)


if __name__ == "__main__":
    main()
