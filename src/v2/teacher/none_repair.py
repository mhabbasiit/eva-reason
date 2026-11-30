#!/usr/bin/env python
"""Generic instruction for the isolated None/no-abnormality repair."""
from __future__ import annotations

from v2.episode.protocol import SYSTEM

INSTRUCTION = """

ADDITIONAL REASONING INSTRUCTION

Before concluding that no candidate is abnormal, check every candidate that can affect
the conclusion."""


def system_for(_item) -> str:
    return SYSTEM + INSTRUCTION
