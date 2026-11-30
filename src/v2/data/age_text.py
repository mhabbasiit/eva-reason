#!/usr/bin/env python
"""ENTRY POINT -- give the age-conflicted items a corrected MODEL-VISIBLE question.

    PYTHONPATH=src python -m v2.data.age_text --apply
"""
from __future__ import annotations

import argparse
import json
import re

from v2.data.integrity import _AGE_RE
from v2.data.items import read_jsonl, write_jsonl
from v2.paths import ITEMS, RESULTS, rel
from v2.util.logging import RunLogger

CORRECTIONS = ITEMS / "corrections_v1.json"
OUT_JSON = RESULTS / "v2_age_text.json"


_BAND = re.compile(r"(?:subject age:\s*)?(\d+)\s*-\s*(\d+)(?=\s*[-\s]?year|\s*\))")


def band_contains(question: str, trusted: float):
    """-> (lo, hi) when the text states a band that CONTAINS the trusted age."""
    m = _BAND.search(question)
    if not m:
        return None
    lo, hi = int(m.group(1)), int(m.group(2))
    return (lo, hi) if lo <= trusted <= hi else None


def corrected_text(question: str, trusted: float) -> tuple[str | None, int | None]:
    """-> (rewritten question, the age that was replaced)."""
    if band_contains(question, trusted):
        return None, None                      # the stated band is already true
    m = _AGE_RE.search(question)
    if not m:
        return None, None
    gi = next(i for i, g in enumerate(m.groups(), start=1) if g)
    a, b = m.span(gi)
    old = int(m.group(gi))
    bm = _BAND.search(question)
    if bm and bm.start(1) == a:
        a, b = bm.span(1)[0], bm.span(2)[1]
        old = int(bm.group(1))
    return question[:a] + str(int(round(trusted))) + question[b:], old


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    with RunLogger("age_text") as log:
        items = list(read_jsonl(ITEMS / "items_v1.jsonl"))
        corr = json.loads(CORRECTIONS.read_text())
        recs = corr["corrections"]
        targets = {i: c["subject_age"] for i, c in recs.items() if "subject_age" in c}
        log.info(f"age-corrected items to give a model-visible text: {len(targets)}")

        done, failed, no_conflict, examples = 0, [], [], []
        for it in items:
            r = targets.get(it.item_id)
            if not r:
                continue
            trusted = float(r["trusted_age_years"])
            band = band_contains(it.question, trusted)
            if band:
                no_conflict.append(it.item_id)
                recs[it.item_id]["subject_age"] = {
                    "resolved": "NO CONFLICT -- the question states an age band "
                                f"{band[0]}-{band[1]} which contains the verified age "
                                f"{trusted:.1f}; the original scan compared the band's "
                                "lower bound as if it were a point age",
                    "original_question_text": it.question,
                    "stated_age_band": f"{band[0]}-{band[1]}",
                    "verified_age_years": trusted,
                    "age_source": it.age_source, "age_type": it.age_type,
                    "question_text_rewritten": False, "gold_changed": False}
                continue
            new, old = corrected_text(it.question, trusted)
            if new is None or new == it.question:
                failed.append(it.item_id)
                continue
            it.question_text_v2 = new
            it.original_embedded_age = old
            it.corrected_exact_age = trusted
            recs[it.item_id]["subject_age"].update({
                "question_text_v2": new,
                "original_question_text": it.question,
                "original_embedded_age": old,
                "corrected_exact_age": trusted,
                "age_source": it.age_source, "age_type": it.age_type,
                "gold_changed": False, "original_question_preserved": True})
            done += 1
            if len(examples) < 3:
                examples.append({"item_id": it.item_id, "was": it.question,
                                 "now": new, "embedded_age": old,
                                 "trusted_age": trusted})

        log.info(f"rewrote {done}; withdrew {len(no_conflict)} non-conflicts "
                 f"(band contains the verified age); unmatched {len(failed)}")
        for e in examples:
            log.info(f"  {e['embedded_age']} -> {int(round(e['trusted_age']))}: "
                     f"{e['now'][:100]}")
        rep = {"targets": len(targets), "rewritten": done,
               "withdrawn_no_conflict": len(no_conflict),
               "withdrawn_ids": sorted(no_conflict), "unmatched": failed,
               "changed_fields": ["question_text_v2", "original_embedded_age",
                                  "corrected_exact_age"],
               "original_question_preserved": True, "gold_labels_modified": 0,
               "item_ids_unchanged": True, "examples": examples}
        if a.apply:
            write_jsonl(items, ITEMS / "items_v1.jsonl")
            CORRECTIONS.write_text(json.dumps(corr, indent=1) + "\n")
            log.info(f"wrote {rel(ITEMS / 'items_v1.jsonl')} and {rel(CORRECTIONS)}")
        OUT_JSON.write_text(json.dumps(rep, indent=1) + "\n")
        log.info(f"wrote {rel(OUT_JSON)}")


if __name__ == "__main__":
    main()
