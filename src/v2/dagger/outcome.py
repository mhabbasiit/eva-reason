"""Trajectory outcome score used to rank student rollouts when selecting states for relabelling."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from v2.data.requirements import reachable_required, required_concepts, touched

W_C, W_S, W_V, W_T = 0.40, 0.20, 0.05, 0.20
W_D, W_U, W_NOANSWER = 0.10, 0.05, 0.50
POSITIVE_WITHOUT_C = W_S + W_V + W_T


@dataclass
class Components:
    C: float | None
    S: float
    V: float
    T: float
    D: float
    U: float
    A: int
    total: float
    n_req_all: int
    empty_reachable: bool
    stop_reason: str
    n_calls: int
    n_dup: int
    n_req: int
    coverage_hits: int
    open_item: bool


def _canon(s) -> str:
    t = str(s or "").strip().lower()
    t = re.sub(r"^\(?[a-d][).:]\s+", "", t)
    t = t.replace("–", "-").replace("—", "-")
    t = re.sub(r"[\s.,;:!?'\"()\[\]]+", " ", t)
    return " ".join(t.split())


def score(item, trajectory) -> Components:
    calls = [t for t in trajectory["turns"] if t["kind"] == "TOOL_CALL"]
    keys = [str(t.get("call") or "") for t in calls]
    R_all = required_concepts(item)
    R = reachable_required(item)
    n_req = max(1, len(R))

    G, seen, n_dup = set(), set(), 0
    for k in keys:
        G |= touched(k)
        if k in seen:
            n_dup += 1
        seen.add(k)

    hits = len(G & R)
    empty_reachable = not R
    S = (hits / len(R)) if R else 1.0
    V = hits / len(G) if G else 0.0
    A = 1 if trajectory.get("final_answer") is not None else 0
    T = A * (0.4 + 0.6 * S)
    D = min(1.0, n_dup / n_req)
    U = min(1.0, max(0, len(calls) - 2 * n_req) / n_req)

    space = item.answer_space or []
    open_item = not space
    C = None
    if not open_item and A:
        C = 1.0 if _canon(trajectory["final_answer"]) == _canon(item.gold_answer) else 0.0
    elif not open_item:
        C = 0.0

    if open_item:
        pos = (W_S * S + W_V * V + W_T * T) / POSITIVE_WITHOUT_C * POSITIVE_WITHOUT_C
    else:
        pos = W_C * C + W_S * S + W_V * V + W_T * T
    total = pos - W_D * D - W_U * U - W_NOANSWER * (1 - A)

    return Components(C=C, S=round(S, 4), V=round(V, 4), T=round(T, 4),
                      D=round(D, 4), U=round(U, 4), A=A, total=round(total, 4),
                      n_calls=len(calls), n_dup=n_dup, n_req=len(R),
                      coverage_hits=hits, open_item=open_item, n_req_all=len(R_all),
                      empty_reachable=empty_reachable,
                      stop_reason=trajectory.get("stop_reason", ""))


def as_dict(c: Components) -> dict:
    return asdict(c)
