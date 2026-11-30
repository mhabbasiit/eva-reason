#!/usr/bin/env python
"""ENTRY POINT -- failure-focused validation of the grounded candidate population.

    PYTHONPATH=src python -m v2.data.failure_audit

Scope: every item Claude answered incorrectly in an existing pilot, plus every item the
grounding pass flagged as potentially ambiguous. No API calls -- pilot trajectories are
read from disk. No generator rules, cohort medians or source ordering are consulted; the
only inputs are the evidence EVA-Reason itself can reach at inference:

    MRI panel | FreeSurfer measurements | the tool layer | calibrated normative z |
    permitted subject context (age, sex)

Each case is classified by asking one question of that evidence, NOT of Claude:

  MODEL_ERROR            the evidence yields a unique defensible answer and it is the
                         gold. Claude simply failed to acquire or reason over it.  KEEP
  MISSING_EVIDENCE       no route to an answer exists -- the measurement is absent, or no
                         calibrated normative reference covers the structure asked about.
                         REMOVE
  GOLD_OR_QUESTION_PROBLEM  the evidence yields a unique answer that is NOT the gold, or
                         two or more options are POSITIVELY supported as correct by this
                         subject's own evidence.  REMOVE from the primary evaluation
  UNDETERMINED_NEEDS_IMAGE  uniqueness turns on an option only the MRI can settle
                         (a lesion no table reports). Not a finding -- KEEP provisionally

Claude being wrong is never itself a reason to remove: an item is removed only when the
evidence, examined independently, cannot single out the gold. This is why every case gets
the same treatment whether or not Claude touched it -- accuracy selects what to LOOK at,
never what to drop.

The derivation is `semantic_eligibility.derive`, reused unchanged, with one extension:
"which structure shows the most volume deviation" is ranked over ALL the structures the
options name rather than the hippocampus alone. Ranking needs a calibrated reference for
each candidate structure, so where one is missing (thalamus is in no cohort's normative
panel) the case is MISSING_EVIDENCE -- an evidence fact, not a judgement about the item.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict

from v2.data.grounding import multi_answer_candidate
from v2.data.items import read_jsonl
from v2.data.semantic_eligibility import PRIMARY_Z, derive, zed
from v2.paths import ITEMS, RESULTS, TRAJECTORIES, rel
from v2.tools import normative as NORM
from v2.util.logging import RunLogger

OUT_CSV = RESULTS / "v2_failure_audit_cases.csv"
OUT_JSON = RESULTS / "v2_failure_audit.json"
TRAJ = TRAJECTORIES

_STRUCT = {"hippocamp": "Hippocampus", "caudate": "Caudate", "thalam": "Thalamus",
           "putamen": "Putamen", "pallidum": "Pallidum", "amygdala": "Amygdala",
           "accumbens": "Accumbens", "ventric": "LatVentricle"}

_UNAVAILABLE = ("measurement missing", "no calibrated normative reference",
                "no scientifically determinate route", "cannot rank structures")
_INDECISIVE = ("no unique answer", "do not map uniquely", "exactly equal",
               "matches no single stated range", "several listed findings are present")


def rank_deviation(item, zcut):
    """Rank the structures the options name by |z|. -> (answer, basis, unique)."""
    opts = [str(o) for o in (item.answer_space or [])]
    named = {o: st for o in opts
             for frag, st in _STRUCT.items() if frag in o.lower()}
    if not named:
        return None, "options name no structure to rank", False
    zs, missing = {}, []
    for o, st in named.items():
        keys = [f"{s}_{st}_volume" for s in ("left", "right")]
        keys = [k for k in keys if k in NORM.available_measurements(item.cohort)]
        z = zed(item, keys) if keys else None
        if z is None:
            missing.append(st)
        else:
            zs[o] = z
    if missing:
        return None, ("no calibrated normative reference for "
                      + ", ".join(sorted(set(missing)))), False
    ranked = sorted(zs.items(), key=lambda kv: -abs(kv[1]))
    none_opt = [o for o in opts if "none" in o.lower()]
    if not ranked:
        return None, "no calibrated normative reference for any listed structure", False
    top, ztop = ranked[0]
    if abs(ztop) <= zcut:
        if len(none_opt) == 1:
            return none_opt[0], f"no structure beyond |z|>{zcut}", True
        return None, "nothing deviates and no 'none' option is offered: no unique answer", False
    tied = [o for o, z in ranked if abs(abs(z) - abs(ztop)) < 1e-9]
    if len(tied) > 1:
        return None, f"{len(tied)} structures tie at |z|={abs(ztop):.2f}: no unique answer", False
    return top, f"largest |z|={ztop:+.2f} of {len(ranked)} ranked structures", True


def evidence_answer(item, zcut=PRIMARY_Z):
    q = item.question.lower()
    if "most volume deviation" in q or "most volume reduction" in q:
        return rank_deviation(item, zcut)
    return derive(item, zcut)


_IMAGE_ASSESSABLE = ("tumor", "tumour", "mass", "cyst", "malformation", "hemorrhage",
                     "haemorrhage", "infarct", "calcification", "white matter")

PRESENT, ABSENT = "PRESENT", "ABSENT"
NEEDS_IMAGE = "UNDETERMINED_NEEDS_IMAGE"
NO_REFERENCE = "UNDETERMINED_NO_REFERENCE"


def option_status(item, option, zcut=PRIMARY_Z):
    """Status of one answer option for THIS subject, from actual evidence. -> (status, why)

    The rule that matters here is what the three undetermined-vs-decided boundaries mean:

      * a morphometric option with a calibrated reference is DECIDED -- z inside the
        reference range positively supports absence, beyond it positively supports presence
      * a lesion or white-matter option is image-assessable and NOT decidable from any
        table we hold. No tool reporting a haemorrhage is not evidence of no haemorrhage,
        so it is NEEDS_IMAGE, never ABSENT
      * a morphometric option with no calibrated reference for that structure is
        NO_REFERENCE -- also not absence

    Only PRESENT and ABSENT are positive support. Everything else means "go and look",
    and an item whose uniqueness turns on an undetermined option stays undetermined.
    """
    lo = str(option).lower()
    if any(w in lo for w in _IMAGE_ASSESSABLE):
        return NEEDS_IMAGE, "image-assessable; no tool or table reports it"
    if any(w in lo for w in ("none", "no significant", "within expected", "all normal")):
        return NEEDS_IMAGE, "'none of the above' is decided by every other option"
    struct = next((st for frag, st in _STRUCT.items() if frag in lo), None)
    if struct is None:
        return NO_REFERENCE, "option names nothing the evidence can address"
    keys = [f"{s}_{struct}_volume" for s in ("left", "right")]
    keys = [k for k in keys if k in NORM.available_measurements(item.cohort)]
    z = zed(item, keys) if keys else None
    if z is None:
        return NO_REFERENCE, f"no calibrated reference for {struct} in {item.cohort}"
    enlarge = struct == "LatVentricle"
    dev = (z > zcut) if enlarge else (z < -zcut)
    return (PRESENT if dev else ABSENT), f"{struct} z={z:+.2f} vs |z|>{zcut}"


def uniqueness(item, zcut=PRIMARY_Z):
    """-> (verdict, detail) for a 'which finding is/is NOT present' item.

    NON_UNIQUE requires two or more options POSITIVELY supported as correct answers by
    this subject's evidence. If fewer than two are positively supported but some option
    is still undetermined, the item is UNDETERMINED, not ambiguous -- we have not shown
    it is broken, only that we have not looked at the image yet.
    """
    q = item.question.lower()
    negated = "is not present" in q
    if not ("findings is present" in q or "findings is not present" in q):
        return None, ""
    want = ABSENT if negated else PRESENT
    stat = [(o, *option_status(item, o, zcut)) for o in (item.answer_space or [])]
    hits = [o for o, st, _ in stat if st == want]
    undet = [o for o, st, _ in stat if st in (NEEDS_IMAGE, NO_REFERENCE)]
    detail = "; ".join(f"{o}: {st} ({why})" for o, st, why in stat)
    if len(hits) >= 2:
        return "NON_UNIQUE", f"{len(hits)} options positively support the answer -- {detail}"
    if undet:
        return "UNDETERMINED", (f"{len(undet)} option(s) need the image or lack a "
                                f"reference -- {detail}")
    return "UNIQUE", detail


def classify(item, zcut=PRIMARY_Z):
    uq, why = uniqueness(item, zcut)
    if uq == "NON_UNIQUE":
        return "GOLD_OR_QUESTION_PROBLEM", why, None
    if uq == "UNDETERMINED":
        return "UNDETERMINED_NEEDS_IMAGE", why, None
    ans, basis, unique = evidence_answer(item, zcut)
    if ans is not None and unique:
        gold = str(item.gold_answer).strip().lower()
        if str(ans).strip().lower() == gold:
            return "MODEL_ERROR", basis, ans
        return "GOLD_OR_QUESTION_PROBLEM", f"evidence says {ans!r}; {basis}", ans
    low = basis.lower()
    if any(k in low for k in _INDECISIVE):
        return "GOLD_OR_QUESTION_PROBLEM", basis, None
    if any(k in low for k in _UNAVAILABLE):
        return "MISSING_EVIDENCE", basis, None
    raise AssertionError(f"unclassifiable basis: {basis!r}")


def pilot_failures():
    """item_id -> the wrong final answers Claude gave. Closed-answer items only:
    an Open item has no exact-match notion of wrong."""
    wrong = defaultdict(list)
    seen = set()
    for f in sorted(TRAJ.glob("teacher_*.jsonl")):
        if ".partial." in f.name or "dryrun" in f.name:
            continue
        for line in f.open():
            t = json.loads(line)
            seen.add(t["item_id"])
            if t.get("correct") is False and not t.get("backend_failed"):
                wrong[t["item_id"]].append(t.get("final_answer"))
    return wrong, seen


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    with RunLogger("failure_audit") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        wrong, attempted = pilot_failures()
        wrong = {k: v for k, v in wrong.items() if k in items}
        amb = {i.item_id for i in items.values() if multi_answer_candidate(i)}
        cases = sorted(set(wrong) | amb)
        log.info(f"pool {len(items)} items | pilots touched "
                 f"{len(attempted & set(items))} | wrong {len(wrong)} | "
                 f"flagged ambiguous {len(amb)} | cases {len(cases)}")

        rows = []
        for iid in cases:
            it = items[iid]
            verdict, basis, ans = classify(it)
            alt = {f"z{zc}": classify(it, zc)[0] for zc in (1.0, 1.5, 1.96)}
            rows.append({"item_id": iid, "cohort": it.cohort, "category": it.category,
                         "question_type": it.question_type, "verdict": verdict,
                         "source": ("pilot_wrong+ambiguous" if iid in wrong and iid in amb
                                    else "pilot_wrong" if iid in wrong else "ambiguous"),
                         "evidence_basis": basis,
                         "evidence_answer": ans if ans is not None else "",
                         "gold_answer": it.gold_answer,
                         "claude_answers": " | ".join(str(a) for a in wrong.get(iid, [])),
                         "verdict_z1.0": alt["z1.0"], "verdict_z1.5": alt["z1.5"],
                         "verdict_z1.96": alt["z1.96"],
                         "uniqueness": (uniqueness(it)[0] or ""),
                         "question": it.question,
                         "options": " | ".join(str(o) for o in (it.answer_space or []))})
        with OUT_CSV.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

        V = ("MODEL_ERROR", "MISSING_EVIDENCE", "GOLD_OR_QUESTION_PROBLEM",
             "UNDETERMINED_NEEDS_IMAGE")
        by = lambda f, sel=None: {v: dict(Counter(
            r[f] for r in rows if r["verdict"] == v
            and (sel is None or sel(r)))) for v in V}
        remove = {r["item_id"] for r in rows if r["verdict"] in
                  ("MISSING_EVIDENCE", "GOLD_OR_QUESTION_PROBLEM")}
        amb_nonunique = sum(1 for r in rows if r["item_id"] in amb
                            and r["verdict"] == "GOLD_OR_QUESTION_PROBLEM")
        amb_undet = sum(1 for r in rows if r["item_id"] in amb
                        and r["verdict"] == "UNDETERMINED_NEEDS_IMAGE")
        rep = {
            "inputs": {"pool_items": len(items),
                       "pilot_items_attempted": len(attempted & set(items)),
                       "pilot_items_wrong": len(wrong),
                       "flagged_ambiguous": len(amb),
                       "cases_examined": len(cases)},
            "model_accuracy_used_as_filter": False,
            "generator_rules_used": False,
            "verdicts": {v: sum(1 for r in rows if r["verdict"] == v) for v in V},
            "by_category": by("category"), "by_cohort": by("cohort"),
            "by_format": by("question_type"),
            "pilot_wrong_only": {v: sum(1 for r in rows if r["verdict"] == v
                                        and r["item_id"] in wrong) for v in V},
            "ambiguous_flagged": len(amb),
            "ambiguous_genuinely_non_unique": amb_nonunique,
            "routed_for_uniqueness_check": len(amb),
            "uniqueness_outcome": dict(Counter(
                r["uniqueness"] for r in rows if r["item_id"] in amb)),
            "verdict_sensitivity_to_z": {
                f"z={zc}": dict(Counter(r[f"verdict_z{zc}"] for r in rows))
                for zc in (1.0, 1.5, 1.96)},
            "pilot_wrong_sensitivity_to_z": {
                f"z={zc}": dict(Counter(r[f"verdict_z{zc}"] for r in rows
                                        if r["claude_answers"]))
                for zc in (1.0, 1.5, 1.96)},
            "ambiguous_undetermined_pending_image": amb_undet,
            "ambiguous_resolvable_after_all": len(amb) - amb_nonunique - amb_undet,
            "population_now": len(items),
            "flagged_for_removal_pending_decision": len(remove),
            "population_if_flagged_removed": len(items) - len(remove),
            "held_pending_image_review": sum(
                1 for r in rows if r["verdict"] == "UNDETERMINED_NEEDS_IMAGE"),
            "removed_by_category": dict(Counter(items[i].category for i in remove)),
            "removed_by_cohort": dict(Counter(items[i].cohort for i in remove)),
            "removed_by_format": dict(Counter(items[i].question_type for i in remove)),
            "final_by_category": dict(Counter(
                i.category for i in items.values() if i.item_id not in remove)),
            "final_by_cohort": dict(Counter(
                i.cohort for i in items.values() if i.item_id not in remove)),
            "final_by_format": dict(Counter(
                i.question_type for i in items.values() if i.item_id not in remove)),
            "remove_item_ids": sorted(remove),
        }
        rest = [i for i in items.values() if i.item_id not in set(cases)]
        rc = Counter(classify(i)[0] for i in rest)
        rep["unexamined_population_diagnostic"] = {
            "items": len(rest), "verdicts": dict(rc),
            "note": "not applied as a filter; shown because the failure-focused scope "
                    "examines 1,087 of 18,982 items"}

        OUT_JSON.write_text(json.dumps(rep, indent=1, default=str) + "\n")
        log.table("verdicts", [{"verdict": v, "cases": rep["verdicts"][v],
                                "of which pilot-wrong": rep["pilot_wrong_only"][v]}
                               for v in V])
        log.info(f"routed for uniqueness check {len(amb)} -> non-unique {amb_nonunique}"
                 f" | undetermined pending image {amb_undet}")
        log.info(f"population unchanged at {len(items)}; "
                 f"{len(remove)} flagged pending your decision, "
                 f"{rep['held_pending_image_review']} held for image review")
        log.info(f"wrote {rel(OUT_CSV)}")


if __name__ == "__main__":
    main()
