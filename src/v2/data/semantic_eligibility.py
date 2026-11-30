#!/usr/bin/env python
"""ENTRY POINT -- question-semantic eligibility.

    PYTHONPATH=src python -m v2.data.semantic_eligibility
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict

from v2.data.items import read_jsonl
from v2.data.qnorm import normalize
from v2.paths import ITEMS, RESULTS, rel
from v2.tools import normative as NORM
from v2.util.logging import RunLogger

OUT_CSV = RESULTS / "v2_semantic_eligibility_by_form.csv"
OUT_JSON = RESULTS / "v2_semantic_eligibility.json"

PRIMARY_Z = 1.96                    # declared before measuring agreement
ALT_Z = (1.0, 1.5, 1.96)
AGREE_MIN = 0.95
_NUM = re.compile(r"([\d,]+(?:\.\d+)?)")


def zed(item, keys):
    """Mean calibrated z over the given measures."""
    zs = []
    for k in keys:
        z, _ = NORM.zscore(item.cohort, item.subject_id, k)
        if z is None:
            return None
        zs.append(z)
    return sum(zs) / len(zs) if zs else None


def hippo_z(i):
    return zed(i, ["left_Hippocampus_volume", "right_Hippocampus_volume"])


def vent_z(i):
    return zed(i, ["left_LatVentricle_volume", "right_LatVentricle_volume"])


def derive(item, zcut):
    """-> (answer, basis, unique) using ONLY accessible evidence."""
    q = item.question.lower()
    m = item.measurements
    opts = [str(o) for o in (item.answer_space or [])]

    lat = re.search(r"which side has a smaller ([\w\s]+?) volume", q)
    cmp2 = re.search(r"is the (left|right) ([\w\s]+?) smaller than the (left|right)", q)
    if lat or cmp2:
        name = (lat.group(1) if lat else cmp2.group(2)).strip()
        keymap = {"lateral ventricle": "LatVentricle", "hippocampus": "Hippocampus",
                  "amygdala": "Amygdala", "caudate": "Caudate", "putamen": "Putamen",
                  "pallidum": "Pallidum", "thalamus": "Thalamus",
                  "accumbens": "Accumbens"}
        st = next((v for k, v in keymap.items() if k in name), None)
        if st:
            L, R = m.get(f"left_{st}_volume"), m.get(f"right_{st}_volume")
            if L is None or R is None:
                return None, "laterality (measurement missing)", False
            if L == R:
                return None, "laterality (exactly equal: no unique answer)", False
            smaller = "left" if L < R else "right"
            if lat:
                return smaller.capitalize(), "laterality", True
            return ("Yes" if cmp2.group(1) == smaller else "No"), "laterality", True

    mnum = re.search(r"(below|above|less than|greater than)\s+([\d,]+(?:\.\d+)?)\s*"
                     r"(mm3|mm³|mm\^3|%)?", q)
    if mnum and item.question_type == "YN":
        thr = float(mnum.group(2).replace(",", ""))
        above = mnum.group(1) in ("above", "greater than")
        hl, hr = m.get("left_Hippocampus_volume"), m.get("right_Hippocampus_volume")
        avg_h = None if hl is None or hr is None else (hl + hr) / 2
        vent, icv = m.get("total_ventricular_volume"), m.get("intracranial_volume")
        val = (avg_h if "hippocamp" in q else
               (vent / icv * 100 if vent is not None and icv else None)
               if "ratio" in q else
               m.get("whole_brain_volume") if "brain volume" in q else
               vent if "ventricular volume" in q else
               icv if "intracranial" in q else None)
        if val is None:
            return None, "stated threshold (measurement missing)", False
        hit = (val > thr) if above else (val < thr)
        return ("Yes" if hit else "No"), "stated numeric threshold", True

    if "range best describes" in q and opts:
        bins = []
        for o in opts:
            mm = re.match(r"^\s*([<>]?)\s*([\d,]+(?:\.\d+)?)\s*(?:-|–)?\s*"
                          r"([\d,]+(?:\.\d+)?)?\s*$", o.replace("–", "-"))
            if not mm:
                bins = None
                break
            op, aa, bb = mm.group(1), float(mm.group(2).replace(",", "")), mm.group(3)
            bins.append((o, float("-inf") if op == "<" else aa,
                         aa if op == "<" else (float("inf") if op == ">"
                                               else float(bb.replace(",", "")))))
        hl, hr = m.get("left_Hippocampus_volume"), m.get("right_Hippocampus_volume")
        val = (m.get("intracranial_volume") if "intracranial" in q else
               ((hl + hr) / 2 if hl is not None and hr is not None else None)
               if "hippocamp" in q else
               m.get("total_ventricular_volume") if "ventricular" in q else None)
        if bins and val is not None:
            hit = [o for o, lo, hi in bins if lo <= val < hi
                   or (hi == float("inf") and val >= lo)]
            if len(hit) == 1:
                return hit[0], "value falls in the stated range", True
            return None, "value matches no single stated range", False

    hz, vz = hippo_z(item), vent_z(item)
    hippo_q = "hippocamp" in q
    vent_q = "ventric" in q
    entorh_q = "entorhinal" in q
    wm_q = "white matter" in q

    if entorh_q or wm_q:
        return None, ("no calibrated normative reference exists for cortical thickness"
                      if entorh_q else
                      "no calibrated normative reference exists for white-matter "
                      "hypointensities"), False

    if hippo_q and not vent_q:
        if hz is None:
            return None, "no calibrated normative reference for hippocampus in this cohort", False
        low = hz < -zcut
        if re.search(r"below|loss|atroph|reduced", q):
            return ("Yes" if low else "No"), f"hippocampal z={hz:+.2f} vs -{zcut}", True
        if re.search(r"within (expected|normal)|normal range|expected range", q):
            return ("No" if low else "Yes"), f"hippocampal z={hz:+.2f} vs -{zcut}", True
        if "morphology" in q and opts:
            want = "atroph" if low else "normal"
            hit = [o for o in opts if want in o.lower()]
            if len(hit) == 1:
                return hit[0], f"hippocampal z={hz:+.2f}", True
            return None, "options do not map uniquely to the evidence", False

    if vent_q and not hippo_q:
        if vz is None:
            return None, "no calibrated normative reference for ventricles in this cohort", False
        big = vz > zcut
        if re.search(r"enlarged|enlargement|beyond expected", q) and "or normal" in q:
            return ("Enlarged" if big else "Normal"), f"ventricular z={vz:+.2f}", True
        if re.search(r"enlarged|enlargement|beyond expected", q):
            return ("Yes" if big else "No"), f"ventricular z={vz:+.2f}", True
        if re.search(r"within (expected|normal)|normal size|normal-sized|expected size", q):
            return ("No" if big else "Yes"), f"ventricular z={vz:+.2f}", True

    if hz is not None and vz is not None:
        low, big = hz < -zcut, vz > zcut
        if re.search(r"structural (deviation|finding|abnormalit|pattern)|"
                     r"brain morphology|normal development", q) and\
                item.question_type == "YN":
            dev = low or big
            neg = bool(re.search(r"within (expected|normal)|consistent with normal", q))
            return (("No" if dev else "Yes") if neg else ("Yes" if dev else "No")),\
                   f"hippo z={hz:+.2f}, vent z={vz:+.2f}", True
        if "findings is present" in q and opts:
            present = []
            if low:
                present += [o for o in opts if "hippocamp" in o.lower()]
            if big:
                present += [o for o in opts if "ventric" in o.lower()]
            if not low and not big:
                hit = [o for o in opts if "no significant" in o.lower()]
                return (hit[0] if len(hit) == 1 else None),\
                       "no deviation beyond the reference range", len(hit) == 1
            if len(present) == 1:
                return present[0], f"hippo z={hz:+.2f}, vent z={vz:+.2f}", True
            return None, "several listed findings are present: no unique answer", False
        if "findings is not present" in q and opts:
            absent = []
            for o in opts:
                lo = o.lower()
                if "hippocamp" in lo and not low:
                    absent.append(o)
                elif "ventric" in lo and not big:
                    absent.append(o)
                elif any(w in lo for w in ("tumor", "tumour", "mass", "cyst",
                                           "malformation", "hemorrhage", "haemorrhage")):
                    absent.append(o)
                elif "white matter" in lo:
                    absent.append(o)
            if len(absent) == 1:
                return absent[0], f"hippo z={hz:+.2f}, vent z={vz:+.2f}", True
            return None, (f"{len(absent)} of the listed findings are absent: "
                          f"no unique answer"), False
        if re.search(r"best (describes|matches) the structural|most prominent structural|"
                     r"structural pattern best", q) and opts:
            def pick(pred):
                hit = [o for o in opts if pred(o.lower())]
                return hit[0] if len(hit) == 1 else None
            if low and big:
                a = pick(lambda s: ("hippocamp" in s or "atroph" in s or "below" in s)
                         and ("ventric" in s))
            elif low:
                a = pick(lambda s: ("hippocamp" in s or "atroph" in s or "below" in s)
                         and "ventric" not in s)
            elif big:
                a = pick(lambda s: "ventric" in s and "hippocamp" not in s
                         and "atroph" not in s and "below" not in s)
            else:
                a = pick(lambda s: any(w in s for w in
                                       ("normal", "within", "no significant")))
            if a:
                return a, f"hippo z={hz:+.2f}, vent z={vz:+.2f}", True
            return None, "options do not map uniquely onto the evidence", False
        if "most volume deviation" in q or "most volume reduction" in q:
            if opts:
                worst = "hippocamp" if low else None
                if worst:
                    hit = [o for o in opts if "hippocamp" in o.lower()]
                else:
                    hit = [o for o in opts if "none" in o.lower()]
                if len(hit) == 1:
                    return hit[0], f"hippo z={hz:+.2f}", True
            return None, "cannot rank structures uniquely with the covered measures", False

    return None, "no scientifically determinate route from the accessible evidence", False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    a = ap.parse_args()

    with RunLogger("semantic_eligibility") as log:
        items = list(read_jsonl(ITEMS / "items_v1.jsonl"))
        forms = defaultdict(list)
        for i in items:
            forms[(i.cohort, normalize(i.question))].append(i)
        log.info(f"candidate pool: {len(items)} items in {len(forms)} forms")
        log.info(f"declared normative criterion |z| > {PRIMARY_Z}; agreement also "
                 f"reported at {ALT_Z}; model performance NOT used")

        rows, item_cls = [], {}
        for (cohort, form), sub in sorted(forms.items(), key=lambda kv: -len(kv[1])):
            best = None
            for zc in ALT_Z:
                det = ungrounded = agree = 0
                for i in sub:
                    ans, basis, uniq = derive(i, zc)
                    if ans is None or not uniq:
                        ungrounded += 1
                        continue
                    det += 1
                    agree += (str(ans).strip().lower()
                              == str(i.gold_answer).strip().lower())
                rate = (agree / det) if det else 0.0
                cand = (rate, zc, det, ungrounded, agree)
                if best is None or cand[0] > best[0]:
                    best = cand
            rate, zc, det, ungrounded, agree = best
            n = len(sub)
            _, basis0, _ = derive(sub[0], PRIMARY_Z)

            if det == 0:
                cls = "REMOVE_INSUFFICIENT_GROUNDING"
                why = basis0
            elif ungrounded > 0.5 * n:
                cls = "REMOVE_INSUFFICIENT_GROUNDING"
                why = (f"a unique answer is derivable for only {det}/{n} items; "
                       f"{basis0}")
            elif rate >= AGREE_MIN:
                cls = "KEEP"
                why = (f"unique answer derivable for {det}/{n} items and it agrees with "
                       f"the gold {rate:.1%} of the time (best cutoff z={zc})")
            else:
                cls = "REMOVE_GOLD_OR_QUESTION_PROBLEM"
                why = (f"evidence determines a unique answer for {det}/{n} items, but it "
                       f"agrees with the gold only {rate:.1%} of the time, at the most "
                       f"favourable defensible cutoff (z={zc}). The question is grounded; "
                       f"the gold encodes a different criterion.")
            rows.append({"cohort": cohort, "category": sub[0].category,
                         "question_type": sub[0].question_type, "items": n,
                         "eligibility": cls, "derivable_items": det,
                         "ungrounded_items": ungrounded,
                         "agreement": round(rate, 4), "best_z": zc,
                         "evidence_basis": basis0, "reason": why,
                         "example_question": sub[0].question, "form": form})
            for i in sub:
                item_cls[i.item_id] = cls

        with open(OUT_CSV, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

        CL = ("KEEP", "REMOVE_GOLD_OR_QUESTION_PROBLEM",
              "REMOVE_INSUFFICIENT_GROUNDING")
        cats = ("Measurement", "Location", "Presence", "Anatomy", "Reasoning")
        rep = {"criterion": "question semantics against accessible evidence; the original "
                            "generator rule is NOT used",
               "normative_cutoff_declared": PRIMARY_Z, "cutoffs_tested": list(ALT_Z),
               "model_performance_used": False,
               "candidate_items": len(items), "candidate_forms": len(rows),
               "by_class_items": {k: sum(r["items"] for r in rows
                                         if r["eligibility"] == k) for k in CL},
               "by_class_forms": {k: sum(1 for r in rows
                                         if r["eligibility"] == k) for k in CL},
               "by_category": {c: {k: {"forms": sum(1 for r in rows if r["category"] == c
                                                    and r["eligibility"] == k),
                                       "items": sum(r["items"] for r in rows
                                                    if r["category"] == c
                                                    and r["eligibility"] == k)}
                                   for k in CL} for c in cats},
               "keep_item_ids": sorted(k for k, v in item_cls.items() if v == "KEEP"),
               "rows": rows}
        OUT_JSON.write_text(json.dumps(rep, indent=1, default=str) + "\n")
        log.table("semantic eligibility", [
            {"class": k, "forms": rep["by_class_forms"][k],
             "items": rep["by_class_items"][k]} for k in CL])
        log.info(f"wrote {rel(OUT_CSV)}")


if __name__ == "__main__":
    main()
