#!/usr/bin/env python
"""Generic reasoning instruction for the ranking / no-abnormality question family."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from v2.episode.protocol import SYSTEM
from v2.paths import ITEMS

FAMILY_IDS = ITEMS / "repair_family_ids.json"

INSTRUCTION = """

ADDITIONAL REASONING INSTRUCTION FOR COMPARATIVE / RANKING QUESTIONS

When comparing candidate structures, do not assume that one of them must be abnormal.
A "None" or "all within expected range" answer is a valid outcome.
Acquire evidence for all relevant candidates before deciding.
Only select a structure as abnormal when the available evidence supports that conclusion.
If no candidate satisfies the abnormality criterion, explicitly choose the no-abnormality
option."""


@lru_cache(maxsize=1)
def family() -> frozenset:
    if not FAMILY_IDS.exists():
        return frozenset()
    return frozenset(json.loads(Path(FAMILY_IDS).read_text()))


def system_for(item) -> str:
    """The system prompt this item should be generated under."""
    return SYSTEM + INSTRUCTION if item.item_id in family() else SYSTEM
