#!/usr/bin/env python
"""Agent 1's prompt."""
from __future__ import annotations

from v2.episode.protocol import SYSTEM


def system_prompt() -> str:
    """Identical to the student's system prompt."""
    return SYSTEM


def user_prompt(state) -> str:
    """Identical to the student's user turn."""
    return state.user_text()
