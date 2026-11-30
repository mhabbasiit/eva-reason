#!/usr/bin/env python
"""Write the item list read by render_panels.py and v2.data.freeze_keep, without the API audit.

    PYTHONPATH=src python scripts/select_items.py --all

Keeps every built item of train, val and test_public. The paper's item list came from the audit
in REPRODUCE.md section 6 (Gemini judge, v2.data.final_pass), which writes the same file.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2.data.items import read_jsonl  # noqa: E402
from v2.paths import ITEMS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", required=True)
    ap.parse_args()
    items = [i for i in read_jsonl(ITEMS / "items_v1.jsonl") if i.benchmark_split != "test_private"]
    out = ITEMS / "manifests" / "keep_proposed.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"item_ids": sorted(i.item_id for i in items)}) + "\n")
    print(dict(Counter(i.benchmark_split for i in items)), f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
