#!/usr/bin/env python
"""ENTRY POINT -- sanity check on Location items.

    PYTHONPATH=src python -m v2.eval.location_check
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict

from v2.data.items import read_jsonl
from v2.paths import ITEMS, RESULTS, rel
from v2.util.logging import RunLogger

SEED = 20260909
N = 50
OUT_JSON = RESULTS / "v2_location_check.json"

_STRUCTS = {"lateral ventricle": "LatVentricle", "hippocampus": "Hippocampus",
            "amygdala": "Amygdala", "caudate": "Caudate", "putamen": "Putamen",
            "pallidum": "Pallidum", "thalamus": "Thalamus", "accumbens": "Accumbens"}
_WHICH = re.compile(r"which side has (?:a |the )?(smaller|larger|bigger) ([\w\s]+?)"
                    r"\s*(?:volume)?\s*[?.]", re.I)
_ISCMP = re.compile(r"is the (left|right) ([\w\s]+?) (smaller|larger|bigger) than the "
                    r"(left|right)", re.I)
NEGLIGIBLE = 0.01


def structure_of(name: str):
    n = name.strip().lower()
    return next((v for k, v in _STRUCTS.items() if k in n), None)


def check(item) -> dict:
    q = item.question
    m = item.measurements
    w, c = _WHICH.search(q), _ISCMP.search(q)
    if not (w or c):
        return {"ok": False, "why": "question does not parse as a laterality comparison"}
    raw = (w.group(2) if w else c.group(2))
    st = structure_of(raw)
    if st is None:
        return {"ok": False, "why": f"named structure {raw!r} maps to no measurement"}
    L, R = m.get(f"left_{st}_volume"), m.get(f"right_{st}_volume")
    if L is None or R is None:
        return {"ok": False, "why": f"{st}: one or both side measurements are missing"}
    smaller = "smaller" if (w.group(1) if w else c.group(3)) == "smaller" else "larger"
    side = ("left" if L < R else "right") if smaller == "smaller" else \
           ("left" if L > R else "right")
    derived = side.capitalize() if w else \
        ("Yes" if (c.group(1) == side and c.group(1) != c.group(4)) else "No")
    gold = str(item.gold_answer).strip()
    margin = abs(L - R) / ((L + R) / 2) if (L + R) else 0.0
    return {"ok": derived.lower() == gold.lower(), "structure": st,
            "left": L, "right": R, "derived": derived, "gold": gold,
            "margin_frac": round(margin, 4),
            "negligible_margin": margin < NEGLIGIBLE,
            "why": "" if derived.lower() == gold.lower()
                   else f"derived {derived!r} but gold is {gold!r}"}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    with RunLogger("location_check") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        dec = RESULTS / "v2_usability_full_decisions.jsonl"
        if not dec.exists():
            dec = RESULTS / "v2_usability_decisions.jsonl"
        keep = [json.loads(l)["item_id"] for l in dec.open()
                if json.loads(l)["verdict"] == "KEEP"]
        loc = [items[k] for k in keep if k in items and items[k].category == "Location"]
        log.info(f"Location KEEP items available: {len(loc)} (from {rel(dec)})")

        strata = defaultdict(list)
        for i in loc:
            strata[(i.cohort, i.question_type)].append(i)
        keys = sorted(strata)
        pick, r = [], random.Random(SEED)
        per = max(1, N // max(1, len(keys)))
        for k in keys:
            pick += r.sample(strata[k], min(per, len(strata[k])))
        pool = [i for i in loc if i not in pick]
        r.shuffle(pool)
        pick = (pick + pool)[:N]

        rows = [{"item_id": i.item_id, "cohort": i.cohort,
                 "question_type": i.question_type, "question": i.question, **check(i)}
                for i in pick]
        passed = sum(1 for x in rows if x["ok"])

        golds = Counter(str(items[x["item_id"]].gold_answer).strip().lower()
                        for x in rows)
        top, topn = golds.most_common(1)[0]
        rep = {"purpose": "diagnostic only; introduces no filtering policy",
               "checked": len(rows), "passed": passed, "failed": len(rows) - passed,
               "by_cohort": dict(Counter(x["cohort"] for x in rows)),
               "by_format": dict(Counter(x["question_type"] for x in rows)),
               "structures_seen": dict(Counter(x.get("structure") for x in rows)),
               "gold_distribution": dict(golds),
               "gold_degenerate": topn / len(rows) > 0.85,
               "most_common_gold_share": round(topn / len(rows), 3),
               "negligible_margin_items": sum(
                   1 for x in rows if x.get("negligible_margin")),
               "median_margin_frac": sorted(
                   x["margin_frac"] for x in rows if "margin_frac" in x
               )[len([x for x in rows if "margin_frac" in x]) // 2]
               if any("margin_frac" in x for x in rows) else None,
               "failures": [x for x in rows if not x["ok"]][:10],
               "rows": rows}
        OUT_JSON.write_text(json.dumps(rep, indent=1, default=str) + "\n")
        log.info(f"{passed}/{len(rows)} reproduce the gold from the two side "
                 f"measurements")
        log.info(f"gold distribution {dict(golds)} -- degenerate: "
                 f"{rep['gold_degenerate']}")
        log.info(f"negligible margins (<1%): {rep['negligible_margin_items']}; "
                 f"median margin {rep['median_margin_frac']}")
        for f in rep["failures"][:5]:
            log.info(f"  FAIL {f['item_id']}: {f['why']}")
        log.info(f"wrote {rel(OUT_JSON)}")


if __name__ == "__main__":
    main()
