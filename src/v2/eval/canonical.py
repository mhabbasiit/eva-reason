"""Benchmark-level canonicaliser for closed-answer evaluation.

The primary track scores a closed item by canonicalised exact match against the frozen
answer space (v2.eval.frontier_baseline.canon/score). That rule has one systematic blind
spot: several families carry a benchmark-defined no-abnormality option worded
"None (all normal)" / "None (all within expected range)", and a model that answers the
bare word "None" is scored wrong although the item's own answer space makes the intended
option unambiguous.

`canonicalize_closed(final, answer_space)` resolves a model output to an option of the
item's FROZEN answer space using only that answer space -- never the gold:

  1. canonicalised exact match to an option        -> that option
  2. bare "None" and EXACTLY ONE option of the answer space begins with the word "None"
                                                   -> that option
  3. anything else                                 -> unchanged (a near-miss stays a miss)

Rule 2 is the whole extension. It does not map "None" onto options worded differently
("No significant structural abnormality", "Within median range ..."), does not map one
None-wording onto another, and does not fuzzy-match structure names. Because the mapping
depends only on the answer space, it is identical for every model and cannot favour a
prediction on the basis of the gold.
"""
from __future__ import annotations

import re

from v2.eval.frontier_baseline import canon

_NONE_OPTION = re.compile(r"^none\b")


def none_option(answer_space) -> str | None:
    """the single benchmark no-abnormality option of an answer space, or None if there is
    not exactly one option beginning with the word 'None'"""
    hits = [o for o in (answer_space or []) if _NONE_OPTION.match(canon(o))]
    return hits[0] if len(hits) == 1 else None


def canonicalize_closed(final, answer_space) -> tuple[str | None, str]:
    """-> (resolved output, rule) with rule in {'exact', 'bare_none', 'unchanged', 'no_answer'}"""
    if final is None or str(final).strip() == "":
        return None, "no_answer"
    c = canon(final)
    for o in answer_space or []:
        if canon(o) == c:
            return o, "exact"
    if c == "none":
        opt = none_option(answer_space)
        if opt is not None:
            return opt, "bare_none"
    return final, "unchanged"


def score_canonical(final, gold, answer_space) -> bool | None:
    """closed-item correctness after canonicalisation; None when there is nothing to score"""
    if not answer_space:
        return None
    resolved, _ = canonicalize_closed(final, answer_space)
    if resolved is None:
        return False
    return canon(resolved) == canon(gold)
