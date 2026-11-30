#!/usr/bin/env python
"""Question forms deferred at the FORM level, under the v2 evidence policy."""
from __future__ import annotations

import json
from functools import lru_cache

from v2.data.qnorm import normalize
from v2.paths import MANIFESTS

REGISTRY_PATH = MANIFESTS / "v2_deferred_forms.json"
POLICY = "eva-reason-v2-evidence-policy-1"

DEFER_CLASSES = {
    "reference-dependent":
        "needs a benchmark-specific threshold (a generator constant or cohort median) "
        "that v2 will not expose, and no scientifically justified normative model covers "
        "the measure for this cohort",
    "externally-grounded":
        "depends on clinical, cognitive or other non-imaging information the agent is not "
        "permitted to see",
}


@lru_cache(maxsize=1)
def _registry() -> dict[tuple[str, str], dict]:
    if not REGISTRY_PATH.exists():
        return {}
    doc = json.loads(REGISTRY_PATH.read_text())
    return {(f["cohort"], f["form"]): f for f in doc.get("forms", [])}


def deferral(cohort: str, question: str) -> dict | None:
    """The deferral record for this question, or None if it is not deferred."""
    return _registry().get((cohort, normalize(question)))


def is_deferred(cohort: str, question: str) -> bool:
    return deferral(cohort, question) is not None


def summary() -> dict:
    from collections import Counter
    reg = _registry()
    return {"policy": POLICY, "forms": len(reg),
            "by_cohort": dict(Counter(c for c, _ in reg)),
            "by_class": dict(Counter(f["classification"] for f in reg.values())),
            "items_recorded": sum(f.get("items", 0) for f in reg.values())}
