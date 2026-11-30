#!/usr/bin/env python
"""Put your cohort tables and the NeuroQA questions where the EVA-Reason code reads them.

    PYTHONPATH=src python scripts/prepare_inputs.py --metadata <folder with the 5 *_neuroqa_merged.csv> \
        --hcpya-restricted <HCP-YA RESTRICTED_*.csv> --abcd-lt01 <ABCD abcd_lt01.txt>

Without --manifest, the NeuroQA questions are generated from your tables with the NeuroQA generators
(--neuroqa: folder with 02_generate_*_qa.py, cleanup_benchmark.py and templates.json; not part of this repository) and every subject is assigned to one split (70/10/10/10 train /
val / test_public / test_private, per cohort, seed --seed). This split is NOT the paper's split.
With --manifest <item manifest>, the paper's items and split are used instead (restricted file).

Writes
    data/raw/cohort_metadata/<cohort>_neuroqa_merged.csv     your tables (copied)
    data/raw/splits/neuroqa_manifest.json                     the NeuroQA questions and their split
    data/raw/neuroqa_templates/neuroqa_205_templates_edited.json
    manifests/v2/v2_normative_gate.json                       from configs/normative_gate.json
    data/restricted/hcpya_age_in_yrs_RESTRICTED.csv           Subject, Age_in_Yrs from the HCP-YA restricted file
    data/derived/abcd_exact_age.csv, abcd_site.csv            interview_age / 12 and site_id_l from abcd_lt01
    data/v2/items/manifests/keep_proposed.json                (with --manifest only) the paper's item ids
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2.data import cohorts as C  # noqa: E402
from v2.paths import COHORT_METADATA, ITEMS, MANIFESTS, NEUROQA_MANIFEST, NEUROQA_TEMPLATES  # noqa: E402

GENERATORS = {"HCP-YA": "hcpya", "HCP-Aging": "hcpaging", "HCP-Development": "hcpdev", "ABCD": "abcd", "ADNI": "adni"}
SPLITS = (("train", 0.7), ("val", 0.1), ("test_public", 0.1), ("test_private", 0.1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--hcpya-restricted", type=Path, required=True)
    ap.add_argument("--abcd-lt01", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None, help="restricted item manifest of the paper (optional)")
    ap.add_argument("--work", type=Path, default=ROOT / "data" / "neuroqa_work", help="folder for the generated questions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--neuroqa", type=Path, default=ROOT / "neuroqa", help="folder with the NeuroQA generators and templates.json")
    a = ap.parse_args()
    if not (a.neuroqa / "templates.json").exists():
        print(f"NeuroQA templates not found in {a.neuroqa}: the NeuroQA generators are not part of this repository; pass --neuroqa")
        return 1

    COHORT_METADATA.mkdir(parents=True, exist_ok=True)
    for cohort in GENERATORS:
        src = a.metadata / C.COHORTS[cohort].filename
        if not src.exists():
            print(f"missing {src}")
            return 1
        shutil.copyfile(src, COHORT_METADATA / src.name)
    NEUROQA_TEMPLATES.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.neuroqa / "templates.json", NEUROQA_TEMPLATES)
    gate = MANIFESTS / "v2_normative_gate.json"                 # (cohort, measure) cells served by the normative tool
    gate.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "configs" / "normative_gate.json", gate)
    exact_ages(a.hcpya_restricted, a.abcd_lt01)

    if a.manifest:
        man = json.loads(a.manifest.read_text())
        records = man["neuroqa"]
        keep = ITEMS / "manifests" / "keep_proposed.json"
        keep.parent.mkdir(parents=True, exist_ok=True)
        keep.write_text(json.dumps({"item_ids": man["keep_item_ids"]}) + "\n")
    else:
        records = split(generate(a.work, a.neuroqa), a.seed)
    NEUROQA_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    NEUROQA_MANIFEST.write_text(json.dumps(records) + "\n")

    ok, bad = Counter(), Counter()
    for r in records:
        hit = C.resolve_row(r["ds"], r["h"], r.get("sd")) is not None
        (ok if hit else bad)[(r["ds"], r["split"])] += 1
    print(f"{'cohort':16s} {'split':12s} matched / questions")
    for k in sorted(set(ok) | set(bad)):
        print(f"{k[0]:16s} {k[1]:12s} {ok[k]:5d} / {ok[k] + bad[k]}")
    n_ok, n = sum(ok.values()), len(records)
    print(f"\n{n_ok}/{n} questions match a row of your tables")
    return int(n_ok != n)


def generate(work: Path, nq: Path) -> list[dict]:
    """Run the five NeuroQA generators and the cleanup on the copied tables."""
    for cohort, short in GENERATORS.items():
        out = work / cohort / "outputs"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(COHORT_METADATA / C.COHORTS[cohort].filename, out / C.COHORTS[cohort].filename)
        script = nq / f"02_generate_{short}_qa.py"
        subprocess.run([sys.executable, str(script), "--input", str(out / C.COHORTS[cohort].filename),
                        "--output", str(out) + "/"], cwd=nq, check=True)
    subprocess.run([sys.executable, str(nq / "cleanup_benchmark.py"), "--base-dir", str(work)], cwd=nq, check=True)
    qa = json.loads((work / "neuroqa_all_qa_v4.json").read_text())
    return [{"h": hashlib.sha256(f"{q['dataset']}|{q['subject_id']}".encode()).hexdigest()[:16],
             "ds": q["dataset"], "sd": q.get("session_date"), "q": q["question"], "qt": q["question_type"],
             "a": q["answer"], "opts": q.get("options"), "cat": q["category"]} for q in qa]


def split(records: list[dict], seed: int) -> list[dict]:
    """Assign each subject (h) of each cohort to one split, 70/10/10/10."""
    where = {}
    for ds in sorted({r["ds"] for r in records}):
        subj = sorted({r["h"] for r in records if r["ds"] == ds})
        random.Random(seed).shuffle(subj)
        i = 0
        for k, (name, frac) in enumerate(SPLITS):
            j = len(subj) if k == len(SPLITS) - 1 else i + round(frac * len(subj))
            for h in subj[i:j]:
                where[(ds, h)] = name
            i = j
    for r in records:
        r["split"] = where[(r["ds"], r["h"])]
    return records


def exact_ages(hcpya: Path, lt01: Path) -> None:
    out = ROOT / "data" / "restricted" / "hcpya_age_in_yrs_RESTRICTED.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with hcpya.open() as f, out.open("w", newline="") as g:
        w = csv.writer(g); w.writerow(["Subject", "Age_in_Yrs"])
        for r in csv.DictReader(f):
            w.writerow([r["Subject"], r["Age_in_Yrs"]])
    sessions = {(r["abcd_subject_id"], r["session_nda"]): bool(r["age"]) for r in csv.DictReader((COHORT_METADATA / C.COHORTS["ABCD"].filename).open())}
    age, site = {}, {}
    with lt01.open() as f:
        rows = csv.reader(f, delimiter="\t"); head = next(rows); next(rows)     # second line holds the column descriptions
        for row in rows:
            d = dict(zip(head, row)); k = ("sub-" + d["subjectkey"].replace("_", ""), d["eventname"])
            if k not in sessions:
                continue
            if d["interview_age"] and sessions[k]:             # exact age only where the cohort table has an age
                age.setdefault(k, int(d["interview_age"]) / 12)
            site.setdefault(k, d["site_id_l"])
    der = ROOT / "data" / "derived"; der.mkdir(parents=True, exist_ok=True)
    for name, col, vals in (("abcd_exact_age.csv", "age_exact", age), ("abcd_site.csv", "site_id_l", site)):
        with (der / name).open("w", newline="") as g:
            w = csv.writer(g); w.writerow(["abcd_subject_id", "session_nda", col])
            for k in sorted(vals):
                w.writerow([*k, vals[k]])


if __name__ == "__main__":
    sys.exit(main())
