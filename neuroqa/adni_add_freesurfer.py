#!/usr/bin/env python3
"""Add the regional FreeSurfer columns to adni_neuroqa_merged.csv (run after 01_build_adni_metadata.py).

    python neuroqa/adni_add_freesurfer.py --merged adni_neuroqa_merged.csv --extracted <LONI study tables>

For each scan: the newest UCSF FreeSurfer table that has the subject (UCSFFSX7, then UCSFFSX6,
UCSFFSX51, UCSFFSX), at the exam date nearest the scan date and within 180 days. Column map in
adni_freesurfer_columns.json. The file is rewritten in place.
"""
import argparse
import glob
import json
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--merged", required=True)
ap.add_argument("--extracted", required=True)
a = ap.parse_args()

columns = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "adni_freesurfer_columns.json")))
m = pd.read_csv(a.merged, low_memory=False)
m["_rid"] = m.adni_subject_id.astype(str).str.split("_S_").str[1].astype(int)
m["_d"] = pd.to_datetime(m.session_date)
m["_i"] = range(len(m))
found = {}
for name in ("UCSFFSX7", "UCSFFSX6", "UCSFFSX51", "UCSFFSX_"):
    t = pd.read_csv(sorted(glob.glob(os.path.join(a.extracted, name + "*.csv")))[0], low_memory=False)
    t["_d"] = pd.to_datetime(t.EXAMDATE, errors="coerce")
    t = t.rename(columns={"RID": "_rid"})
    use = [c for c in set(columns.values()) if c in t]
    j = m[["_i", "_rid", "_d"]].merge(t[["_rid", "_d", *use]], on="_rid", suffixes=("", "_t"))
    j["_gap"] = (j._d - j._d_t).abs().dt.days
    j = j[j._gap <= 180].sort_values(["_i", "_gap"]).drop_duplicates("_i")
    for r in j.to_dict("records"):
        found.setdefault(r["_i"], r)
for c, st in columns.items():
    m[c] = [pd.to_numeric(found.get(i, {}).get(st), errors="coerce") for i in m._i]
m.drop(columns=["_rid", "_d", "_i"]).to_csv(a.merged, index=False)
print(f"{a.merged}: {len(columns)} FreeSurfer columns, {len(found)}/{len(m)} scans matched")
