"""Scoring helpers shared by the evaluation reports.

lenient_ok  uniform option-prefix scoring: an answer that begins with exactly one option
            verbatim is graded on that option (secondary to canonical exact match)
mcnemar     exact two-sided McNemar test on discordant counts
boot        item-level paired bootstrap 95% CI (4,000 resamples, seed 0)
NO          pattern for no-abnormality gold answers
"""
from __future__ import annotations

import math
import random
import re

from v2.eval.frontier_baseline import canon

NO = re.compile(r"\bnone\b|all within expected|all normal|no significant", re.I)


def lenient_ok(final, gold, space):
    if final is None or not space:
        return False
    c = canon(final)
    hits = sorted({canon(o) for o in space if c == canon(o) or c.startswith(canon(o) + " ")}, key=len, reverse=True)
    return bool(hits) and hits[0] == canon(gold)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot(ids, a, r, n=4000):
    rng = random.Random(0); d = [a[i] - r[i] for i in ids]; m = len(d); s = []
    for _ in range(n):
        s.append(sum(d[rng.randrange(m)] for _ in range(m)) / m)
    s.sort(); return 100 * s[int(0.025 * n)], 100 * s[int(0.975 * n)]
