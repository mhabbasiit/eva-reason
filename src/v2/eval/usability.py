#!/usr/bin/env python
"""ENTRY POINT -- fast stratified usability validation of the candidate population.

    PYTHONPATH=src python -m v2.eval.usability --sample       # deterministic, no calls
    PYTHONPATH=src python -m v2.eval.usability --run          # LIVE: one call per item
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import hashlib
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from v2.data.grounding import CONCEPTS, concepts_in
from v2.data.items import read_jsonl
from v2.legacy import roi_renderer
from v2.data.measurements import available as fs_available
from v2.paths import ITEMS, PANELS, RESULTS, ROOT, rel
from v2.tools import normative as NORM
from v2.tools.registry import cohort_choices
from v2.util.cache import ResponseCache
from v2.util.llm import make_backend
from v2.util.logging import RunLogger

SEED = 20260909
N_SAMPLE = 2000
MODEL = "claude-sonnet-4-6"
PANEL_ROOTS = (ROOT / "data" / "imagefirst" / "natural_panels_std_v1", PANELS)
CORRECTIONS = ITEMS / "corrections_v1.json"
SAMPLE_JSON = RESULTS / "v2_usability_sample.json"
OUT_JSONL = RESULTS / "v2_usability_decisions.jsonl"
OUT_JSON = RESULTS / "v2_usability.json"
OUT_CSV = RESULTS / "v2_usability_by_item.csv"
FULL_JSONL = RESULTS / "v2_usability_full_decisions.jsonl"
FULL_JSON = RESULTS / "v2_usability_full.json"
FULL_CSV = RESULTS / "v2_usability_full_by_item.csv"

VERDICTS = ("KEEP", "FLAG_AMBIGUOUS", "FLAG_MISSING_EVIDENCE", "FLAG_GOLD_PROBLEM")


def grounding_of(item) -> str:
    cs = concepts_in(item)
    numeric = bool(re.search(r"range best describes|approximate|mm3|mm³|mm\^3|"
                             r"greater than [\d,]|less than [\d,]|above [\d,]|below [\d,]",
                             item.question, re.I))
    avail = fs_available(item.cohort)
    fs = any(k in avail and item.measurements.get(k) is not None
             for c in cs for k in CONCEPTS.get(c, ([], False))[0])
    vis = [c for c in cs if CONCEPTS.get(c, ([], False))[1]]
    img = any(not CONCEPTS[c][0] for c in cs if c in CONCEPTS) or (bool(vis) and not numeric)
    return "BOTH" if fs and img else "FREESURFER" if fs else "IMAGE" if img else "NONE"


def draw(items, n=N_SAMPLE, seed=SEED):
    """Proportional stratified sample, exact size, deterministic."""
    strata = defaultdict(list)
    for i in items:
        strata[(i.category, i.cohort, i.question_type, grounding_of(i))].append(i)
    keys = sorted(strata)
    total = len(items)
    quota = {k: n * len(strata[k]) / total for k in keys}
    take = {k: min(len(strata[k]), int(math.floor(quota[k]))) for k in keys}
    while sum(take.values()) < n:
        room = [k for k in keys if take[k] < len(strata[k])]
        if not room:
            break
        room.sort(key=lambda k: (-(quota[k] - take[k]), k))
        take[room[0]] += 1
    out = []
    for k in keys:
        rng = random.Random(f"{seed}|{k}")
        out += rng.sample(strata[k], take[k])
    out.sort(key=lambda i: i.item_id)
    return out, {"|".join(k): {"population": len(strata[k]), "sampled": take[k]}
                 for k in keys}


def panel_stem(roi: str, subject_key: str) -> str:
    """v1's frozen naming rule."""
    return f"{roi}_" + hashlib.sha256(f"{roi}|{subject_key}".encode()).hexdigest()[:16]


def rois_for(cs) -> list[str]:
    want = []
    if any(c in cs for c in ("hippocampus", "entorhinal", "amygdala", "morphology")):
        want.append("R1HB")
    if any(c in cs for c in ("ventricles", "brain volume", "intracranial", "white matter",
                             "tumor", "hemorrhage", "cyst", "malformation", "infarct",
                             "calcification", "morphology")):
        want.append("R1VH")
    return want or ["R1VH"]


def render_missing(items, log, workers=8):
    """Render the panels v1 never covered, with the FROZEN renderer, into data/v2/panels."""
    render_roi_v2 = roi_renderer().render_roi_v2              # frozen, imported unchanged

    todo = {}
    for it in items:
        if not it.images.get("t1"):
            continue
        for roi in rois_for(concepts_in(it)):
            stem = panel_stem(roi, it.subject_key)
            if not any((r / stem / f"{stem}_contactsheet.png").exists()
                       for r in PANEL_ROOTS):
                todo[stem] = (it.images["t1"], roi)
    log.info(f"rendering {len(todo)} missing panels into {rel(PANELS)}")
    if not todo:
        return 0
    errs = []

    def one(kv):
        stem, (src, roi) = kv
        try:
            render_roi_v2(src, PANELS / stem, stem, roi)
        except Exception as e:                                 # noqa: BLE001
            errs.append((stem, repr(e)[:120]))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo.items()))
    log.info(f"rendered {len(todo) - len(errs)} in {time.time()-t0:.0f}s; "
             f"{len(errs)} failed")
    for stem, e in errs[:5]:
        log.info(f"  render failed {stem}: {e}")
    return len(todo) - len(errs)


def panels_for(item, cs):
    """Existing rendered panels for this subject."""
    paths = []
    for w in rois_for(cs):
        stem = panel_stem(w, item.subject_key)
        for root in PANEL_ROOTS:
            p = root / stem / f"{stem}_contactsheet.png"
            if p.exists():
                paths.append(p)
                break
    return paths


def evidence_block(item) -> str:
    avail = fs_available(item.cohort)
    cs = concepts_in(item)
    keys = sorted({k for c in cs for k in CONCEPTS.get(c, ([], False))[0] if k in avail})
    lines = []
    for k in keys:
        v = item.measurements.get(k)
        z, why = NORM.zscore(item.cohort, item.subject_id, k)
        if v is None:
            lines.append(f"  {k}: not measured for this subject")
        elif z is None:
            lines.append(f"  {k}: {v:,.0f}  (no calibrated normative reference: {why})")
        else:
            lines.append(f"  {k}: {v:,.0f}  normative z = {z:+.2f} "
                         f"(age/sex/site-adjusted)")
    other = sorted(set(avail) - set(keys))
    age = (f"{item.age_years} years (exact)" if item.age_type == "exact"
           else f"{item.age_band} (band)" if item.age_band else "not available")
    sex = (item.demographics or {}).get("sex") or "not available"
    return (
        f"COHORT: {item.cohort}\nSUBJECT AGE: {age}\nSUBJECT SEX: {sex}\n"
        f"\nFREESURFER MEASUREMENTS RELEVANT TO THIS QUESTION:\n"
        + ("\n".join(lines) if lines else "  (none of this subject's measurements "
                                          "bear on the question)")
        + f"\n\nOTHER FREESURFER MEASUREMENTS THIS COHORT HAS ({len(other)}): "
        + ", ".join(other[:25]) + (" ..." if len(other) > 25 else "")
        + f"\n\nTOOLS EVA-Reason CAN CALL: {', '.join(sorted(cohort_choices(item)))}"
    )


SYSTEM = """You are a neuroimaging methodologist auditing a benchmark of structural-MRI \
questions. You are an expert in neuroanatomy, structural MRI, morphometry and normative \
modelling.

You are NOT answering the question. You are judging whether the QUESTION IS USABLE as a \
benchmark item, given the evidence a model would actually have.

Verdicts:
  KEEP                   sufficient evidence exists and there is a defensible answer.
  FLAG_AMBIGUOUS         two or more answer options are genuinely defensible from THIS
                         subject's actual evidence.
  FLAG_MISSING_EVIDENCE  the evidence needed is genuinely unavailable in both the image
                         and the measurements/tools shown.
  FLAG_GOLD_PROBLEM      the available evidence strongly supports an answer incompatible
                         with the stated gold.

Rules you must follow:
- A question a model would probably get WRONG is still KEEP if the evidence supports a
  defensible answer. Difficulty is not a defect.
- The absence of a FreeSurfer measurement for a finding is NOT evidence that the finding
  is absent. No tool reports haemorrhage; that says nothing about this subject. Judge
  such options from the image if one is shown.
- If an MRI panel is not attached, that is a limitation of this audit harness, not of the
  benchmark. Do not return FLAG_MISSING_EVIDENCE merely because no panel was attached;
  say so in your reason instead.
- Normative z is age/sex/site-adjusted. |z| > 1.96 is the conventional threshold. A
  borderline z is not by itself a gold problem.
- Judge only what you can see. Do not speculate about how the benchmark was built.

Reply with JSON only:
{"verdict": "...", "reason": "<= 40 words", "confidence": "high"|"medium"|"low"}"""


def age_correction_note(item) -> str:
    """No longer used."""
    return ""


@lru_cache(maxsize=1)
def _corrections() -> dict:
    return json.loads(CORRECTIONS.read_text())["corrections"]


def affected(items: dict, sel: list) -> dict:
    """Sampled items whose prompt changed under the corrections."""
    from v2.data.items import read_jsonl as _rj
    snap = ROOT / "data" / "v2" / "items" / "items_v1.pre_corrections.jsonl"
    corr = _corrections()
    age = [s for s in sel if "subject_age" in corr.get(s, {})]
    wbv = []
    if snap.exists():
        old = {i.item_id: i for i in _rj(snap)}
        wbv = [s for s in sel if s in old
               and user_prompt(old[s], True) != user_prompt(items[s], True)]
    return {"affected": sorted(set(wbv) | set(age)), "wbv": wbv, "age": age,
            "unaffected_not_rerun": len(sel) - len(set(wbv) | set(age))}


def user_prompt(item, has_panels: bool) -> str:
    opts = item.answer_space or []
    return (
        f"QUESTION ({item.category}, {item.question_type}):\n{item.asked()}\n\n"
        + (f"ANSWER OPTIONS:\n" + "\n".join(f"  - {o}" for o in opts) + "\n\n"
           if opts else "This is an open-ended question with no fixed options.\n\n")
        + f"STATED GOLD ANSWER: {item.gold_answer}\n\n"
        + evidence_block(item)
        + ("\n\nMRI: a rendered panel of this subject's T1 is attached."
           if has_panels else
           "\n\nMRI: no panel was rendered for this subject in this audit run. The scan "
           "itself exists and EVA-Reason would see it at inference.")
        + age_correction_note(item)
        + "\n\nIs this question usable? Reply with the JSON object only."
    )


_JSON = re.compile(r"\{.*\}", re.S)


def parse(text: str) -> dict:
    """Strict."""
    m = _JSON.search(text or "")
    if not m:
        return {"verdict": "PARSE_ERROR", "reason": (text or "")[:200],
                "confidence": ""}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"verdict": "PARSE_ERROR", "reason": (text or "")[:200],
                "confidence": ""}
    v = str(d.get("verdict", "")).strip().upper()
    return {"verdict": v if v in VERDICTS else "PARSE_ERROR",
            "reason": str(d.get("reason", ""))[:400],
            "confidence": str(d.get("confidence", ""))[:10]}


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval -- correct near 0 and 1, where the normal approximation is not."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", action="store_true", help="draw and save the sample only")
    ap.add_argument("--render", action="store_true",
                    help="render panels missing from v1 (no API calls)")
    ap.add_argument("--run", action="store_true", help="LIVE: judge the sampled items")
    ap.add_argument("--limit", type=int, default=0, help="judge only the first N (timing)")
    ap.add_argument("--all", action="store_true", dest="run_all",
                    help="LIVE: judge the ENTIRE candidate population, same policy, "
                         "judge and evidence presentation as the validated pilot")
    ap.add_argument("--revalidate", action="store_true",
                    help="LIVE: re-judge ONLY the sampled items whose evidence or age "
                         "presentation changed under the data corrections")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    with RunLogger("usability") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        if a.sample or not SAMPLE_JSON.exists():
            sample, strata = draw(list(items.values()))
            SAMPLE_JSON.write_text(json.dumps(
                {"seed": SEED, "n": len(sample), "population": len(items),
                 "n_strata": len(strata),
                 "selection_inputs": ["category", "cohort", "question_type",
                                      "grounding_type"],
                 "not_used_for_selection": ["previous audit verdicts",
                                            "previous Claude performance"],
                 "strata": strata,
                 "item_ids": [i.item_id for i in sample]}, indent=1) + "\n")
            log.info(f"sampled {len(sample)} of {len(items)} over {len(strata)} strata "
                     f"-> {rel(SAMPLE_JSON)}")
            for f, lab in ((lambda i: i.category, "category"),
                           (lambda i: i.cohort, "cohort"),
                           (lambda i: i.question_type, "format"),
                           (grounding_of, "grounding")):
                pop, smp = Counter(map(f, items.values())), Counter(map(f, sample))
                log.table(lab, [{lab: k, "population": pop[k],
                                 "pop_%": f"{100*pop[k]/len(items):.1f}",
                                 "sampled": smp[k],
                                 "smp_%": f"{100*smp[k]/len(sample):.1f}"}
                                for k in sorted(pop)])
        global OUT_JSONL, OUT_JSON, OUT_CSV
        if a.run_all:
            if not FULL_JSONL.exists() and OUT_JSONL.exists():
                FULL_JSONL.write_text(OUT_JSONL.read_text())
            OUT_JSONL, OUT_JSON, OUT_CSV = FULL_JSONL, FULL_JSON, FULL_CSV
            sel = sorted(items)
        else:
            sel = json.loads(SAMPLE_JSON.read_text())["item_ids"]
        if a.render:
            render_missing([items[s] for s in sel], log)
        if not (a.run or a.revalidate or a.run_all):
            log.info("no --run/--revalidate/--all: no live calls made")
            return
        if a.revalidate:
            aff = affected(items, sel)
            keep_rows = [l for l in OUT_JSONL.open()
                         if json.loads(l)["item_id"] not in set(aff["affected"])]
            OUT_JSONL.write_text("".join(keep_rows))
            (RESULTS / "v2_usability_affected.json").write_text(
                json.dumps(aff, indent=1) + "\n")
            log.info(f"re-validating {len(aff['affected'])} affected of {len(sel)}: "
                     f"{len(aff['wbv'])} whole_brain_volume, {len(aff['age'])} age; "
                     f"{aff['unaffected_not_rerun']} untouched items are NOT re-run")

        if a.limit:
            sel = sel[:a.limit]
        done = {}
        if OUT_JSONL.exists():
            for line in OUT_JSONL.open():
                r = json.loads(line)
                if r["verdict"] != "PARSE_ERROR":
                    done[r["item_id"]] = r
        todo = [s for s in sel if s not in done]
        log.info(f"judging {len(todo)} items ({len(done)} already done) with {MODEL}")

        backend = make_backend("vertex", MODEL, role="auditor")
        cache = ResponseCache("usability-v1")
        itx = None
        fh = OUT_JSONL.open("a")
        t0 = time.time()
        lock = __import__("threading").Lock()

        def judge(iid):
            nonlocal itx
            it = items[iid]
            cs = concepts_in(it)
            paths = panels_for(it, cs)
            up = user_prompt(it, bool(paths))
            req = {"m": MODEL, "s": SYSTEM, "u": up,
                   "p": [p.name for p in paths]}
            hit = cache.get(req)
            if hit is not None:
                text = hit["text"]
            elif paths:
                if itx is None:
                    from v2.legacy import image_transport
                    with lock:
                        itx = itx or image_transport()
                code, text, usage, err, lat = itx.call_with_images(
                    MODEL, SYSTEM, up, [str(p) for p in paths], timeout=300)
                if code != 200 or not text:
                    return {"item_id": iid, "verdict": "PARSE_ERROR",
                            "reason": f"backend {code}: {err}", "confidence": "",
                            "n_panels": len(paths)}
                cache.put(req, {"text": text})
            else:
                r = backend.complete(SYSTEM, up)
                if not r.ok:
                    return {"item_id": iid, "verdict": "PARSE_ERROR",
                            "reason": f"backend: {r.error}", "confidence": "",
                            "n_panels": 0}
                text = r.text
                cache.put(req, {"text": text})
            d = parse(text)
            return {"item_id": iid, "cohort": it.cohort, "category": it.category,
                    "question_type": it.question_type, "grounding": grounding_of(it),
                    "n_panels": len(paths), **d}

        n = 0
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for r in ex.map(judge, todo):
                with lock:
                    fh.write(json.dumps(r) + "\n"); fh.flush()
                    done[r["item_id"]] = r
                    n += 1
                    if n % 100 == 0:
                        el = time.time() - t0
                        log.info(f"{n}/{len(todo)} in {el:.0f}s "
                                 f"(eta {el/n*(len(todo)-n):.0f}s)")
        fh.close()
        report(items, sel, done, log)


def report(items, sel, done, log) -> None:
    rows = [done[s] for s in sel if s in done]
    for r in rows:
        it = items[r["item_id"]]
        r.setdefault("cohort", it.cohort)
    ok = [r for r in rows if r["verdict"] in VERDICTS]
    n = len(ok)
    cnt = Counter(r["verdict"] for r in ok)
    keep = cnt["KEEP"]
    lo, hi = wilson(keep, n)
    pop = len(items)
    by = lambda f: {k: dict(Counter(r["verdict"] for r in ok if r[f] == k))
                    for k in sorted({r[f] for r in ok})}
    reasons = Counter()
    for r in ok:
        if r["verdict"] != "KEEP":
            reasons[f'{r["verdict"]}: {r["reason"][:90]}'] += 1
    rep = {"model": MODEL, "seed": SEED, "sampled": len(sel), "judged": n,
           "parse_errors": sum(1 for r in rows if r["verdict"] == "PARSE_ERROR"),
           "counts": {v: cnt[v] for v in VERDICTS},
           "percent": {v: round(100 * cnt[v] / n, 2) for v in VERDICTS} if n else {},
           "keep_rate": round(keep / n, 4) if n else 0,
           "keep_rate_95ci": [round(lo, 4), round(hi, 4)],
           "estimated_usable_of_population": [int(round(lo * pop)),
                                              int(round(keep / n * pop)) if n else 0,
                                              int(round(hi * pop))],
           "population": pop,
           "by_category": by("category"), "by_cohort": by("cohort"),
           "by_format": by("question_type"), "by_grounding": by("grounding"),
           "keep_rate_by_category": {
               k: round(sum(1 for r in ok if r["category"] == k
                            and r["verdict"] == "KEEP")
                        / max(1, sum(1 for r in ok if r["category"] == k)), 3)
               for k in sorted({r["category"] for r in ok})},
           "panels_attached": sum(1 for r in ok if r.get("n_panels")),
           "top_reasons": reasons.most_common(30)}
    OUT_JSON.write_text(json.dumps(rep, indent=1) + "\n")
    with OUT_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item_id", "cohort", "category",
                                           "question_type", "grounding", "n_panels",
                                           "verdict", "confidence", "reason"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    log.table("verdicts", [{"verdict": v, "n": cnt[v],
                            "%": f"{100*cnt[v]/n:.1f}" if n else "0"} for v in VERDICTS])
    log.info(f"KEEP {keep}/{n} = {100*keep/n:.1f}% "
             f"(95% CI {100*lo:.1f}-{100*hi:.1f}%)" if n else "nothing judged")
    log.info(f"implies {int(round(lo*pop)):,}-{int(round(hi*pop)):,} usable "
             f"of {pop:,}")
    log.info(f"wrote {rel(OUT_CSV)}")


if __name__ == "__main__":
    main()
