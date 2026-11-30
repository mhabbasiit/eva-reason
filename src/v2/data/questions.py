#!/usr/bin/env python
"""The real NeuroQA question set."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, asdict
from functools import lru_cache

from v2.data.deferred_forms import DEFER_CLASSES, deferral
from v2.data.measurements import FREESURFER_COHORTS, NO_MEASUREMENT_COHORTS
from v2.paths import NEUROQA_MANIFEST, NEUROQA_TEMPLATES

GROUNDABLE_CATEGORIES = ("Presence", "Anatomy", "Location", "Reasoning", "Measurement")

DEFERRED_CATEGORIES = {
    "Longitudinal": "requires paired repeat scans; the cohort export carries one row per "
                    "session but does not pair them into a within-subject trajectory",
    "Modality":     "requires acquisition/sequence metadata rather than morphometry; zero "
                    "items fall on the six FreeSurfer cohorts in any case",
    "Diagnosis":    "answered from the clinical variables (DX, research_group, MMSE, MoCA, "
                    "UPDRS) that v2 marks RESTRICTED; serving them as evidence would hand "
                    "the model the answer",
    "Demographic":  "DEFERRED AFTER THE 42-ITEM CONFIRMATION PILOT. Its questions are "
                    "answerable directly from the subject context the prompt already "
                    "discloses -- age and sex -- so they require no neuroimaging evidence "
                    "acquisition and do not exercise the reasoning the benchmark is for. "
                    "The pilot showed this plainly: Demographic scored 12/12 (100%) on "
                    "closed answers, the highest of any category, and several accepted "
                    "pathways used ZERO tools. Kept out of the primary reasoning "
                    "benchmark; the items are untouched and remain available.",
    "Signal":       "DEFERRED AFTER THE 42-ITEM CONFIRMATION PILOT. Persistently poor "
                    "closed-answer performance (9/18 = 50%) together with unresolved "
                    "reference dependence: the category is driven by "
                    "`white_matter_hypointensity_volume`, which has NO IDP in the "
                    "braincharts reference model and therefore no legitimate normative "
                    "boundary in ANY cohort. The form audit had already removed most of "
                    "it -- Signal fell from 2,081 items to 615 -- and what survived did so "
                    "because the permutation null was underpowered at those sample sizes, "
                    "not because a boundary became obtainable. Archived for secondary "
                    "analysis.",
    "Severity":     "DEFERRED AFTER THE 48-ITEM PILOT. Its gold answers are clinical or "
                    "cognitive outcomes that the permitted MRI/FreeSurfer evidence cannot "
                    "support: PPMI 'motor severity level' comes from UPDRS / Hoehn-Yahr, "
                    "HCP 'expected fluid cognition level' from the NIH Toolbox, ADNI "
                    "'disease severity level' from CDR / MMSE -- all RESTRICTED fields. "
                    "In the pilot 33% of Severity candidates were marked wrong despite "
                    "sound measurement, and one scored a perfect weighted 1.0 and was "
                    "still rejected on answer correctness. Structurally the same problem "
                    "as Diagnosis.",
}

DEFERRED_COHORTS = {
    "PPMI": "DEFERRED AFTER THE FINAL SUITABILITY CHECK. Three findings together: it is "
            "the only retained cohort with ZERO normative coverage (it is absent from the "
            "braincharts 82-site reference, so scoring it would be unadapted); its "
            "closed-answer pilot accuracy was 3/12 = 25%, the worst of any cohort and "
            "unchanged after the Demographic and Signal deferrals that were expected to "
            "help it; and 18.6% of its remaining forms are `ambiguous` because the "
            "permutation null had no power at its sample sizes -- several of those are "
            "plainly threshold questions about hippocampal volume that "
            "no available normative model can ground. Retained as an archived cohort; a "
            "natural role for it is external generalisation, since it sits outside the "
            "reference model entirely.",
}

QUESTION_TYPES = ("YN", "MCQ", "Open")


@dataclass(frozen=True)
class Question:
    """One instantiated NeuroQA question, exactly as the benchmark states it."""
    h: str
    cohort: str
    text: str
    question_type: str
    gold_answer: str
    options: tuple[str, ...] | None
    split: str
    session: str | None
    category: str

    @property
    def answer_space(self) -> tuple[str, ...] | None:
        """The closed answer set where one exists."""
        if self.question_type == "YN":
            return ("Yes", "No")
        if self.question_type == "MCQ":
            return self.options
        return None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["options"] = list(self.options) if self.options else None
        return d


@lru_cache(maxsize=1)
def load_all() -> tuple[Question, ...]:
    """Every manifest record, unfiltered."""
    raw = json.loads(NEUROQA_MANIFEST.read_text())
    return tuple(
        Question(h=r["h"], cohort=r["ds"], text=r["q"], question_type=r["qt"],
                 gold_answer=r["a"],
                 options=tuple(r["opts"]) if r.get("opts") else None,
                 split=r["split"], session=r.get("sd"), category=r["cat"])
        for r in raw)


@lru_cache(maxsize=1)
def load_templates() -> tuple[dict, ...]:
    """The 205-template bank -- vocabulary and reporting only, never a generator."""
    return tuple(json.loads(NEUROQA_TEMPLATES.read_text()))


def groundable_reason(q: Question) -> str | None:
    """None if the question is groundable, else why it is deferred."""
    if q.cohort in NO_MEASUREMENT_COHORTS:
        return f"cohort_no_measurement_table:{q.cohort}"
    if q.cohort not in FREESURFER_COHORTS:
        return f"cohort_unknown:{q.cohort}"
    if q.cohort in DEFERRED_COHORTS:
        return f"cohort_deferred:{q.cohort}"
    if q.category in DEFERRED_CATEGORIES:
        return f"category_deferred:{q.category}"
    if q.category not in GROUNDABLE_CATEGORIES:
        return f"category_unknown:{q.category}"
    d = deferral(q.cohort, q.text)
    if d is not None:
        return f"form_deferred:{d['classification']}"
    return None


def is_groundable(q: Question) -> bool:
    return groundable_reason(q) is None


def groundable() -> tuple[Question, ...]:
    return tuple(q for q in load_all() if is_groundable(q))


def inventory() -> dict:
    """Counts for the data-inventory document."""
    allq = load_all()
    keep = [q for q in allq if is_groundable(q)]
    defer = [q for q in allq if not is_groundable(q)]
    by_cc: dict[str, dict[str, int]] = {}
    for q in keep:
        by_cc.setdefault(q.cohort, {}).update()
        by_cc[q.cohort][q.category] = by_cc[q.cohort].get(q.category, 0) + 1
    return {
        "manifest_items": len(allq),
        "groundable_items": len(keep),
        "deferred_items": len(defer),
        "groundable_subjects": len({q.h for q in keep}),
        "by_cohort_category": by_cc,
        "by_split": dict(Counter(q.split for q in keep)),
        "by_question_type": dict(Counter(q.question_type for q in keep)),
        "by_category": dict(Counter(q.category for q in keep)),
        "deferred_reasons": dict(Counter(groundable_reason(q) for q in defer)),
        "deferred_cohorts": dict(DEFERRED_COHORTS),
        "templates_in_bank": len(load_templates()),
    }
