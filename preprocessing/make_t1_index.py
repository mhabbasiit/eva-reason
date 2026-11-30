#!/usr/bin/env python
"""Write the scan index read by neuroqa/01_build_<cohort>_metadata.py (--t1meta / --input).

    python preprocessing/make_t1_index.py --cohort HCP-YA --registration <out>/registration \
        --provider <HCP-YA unrestricted behavioral CSV> --out <index dir>

Provider files per cohort:
    HCP-YA           the unrestricted behavioral CSV (Subject, Gender, Age)
    HCP-Aging        ndar_subject01.txt
    HCP-Development  ndar_subject01.txt
    ABCD             pdem02.txt (Release 4.0)
    ADNI             the image-collection CSV of your T1 download (Image Data ID, Subject, Group,
                     Sex, Age, Description, Acq Date), MRIQC_*.csv and PTDEMOG_*.csv

One row per scan found under --registration (*mni_zscore*cropped.nii.gz). When an ADNI session has
several T1 scans, the builder keeps the one with the highest overall_qc_score: the mean of the eight
SynthSeg QC scores (mri_synthseg --qc, run on the MNI-registered brain). Put that output as
synthseg_qc.csv next to each scan, or pass the CSVs with --qc. Without it, the first scan is kept.
"""
import argparse
import csv
import os
import re

FILES = {
    "HCP-YA": {"T1w_MPR1": "T1w_MPR1_metadata.csv", "T1w_MPR2": "T1w_MPR2_metadata.csv",
               "T2w_SPC1": "T2w_SPC1_metadata.csv", "T2w_SPC2": "T2w_SPC2_metadata.csv"},
    "HCP-Aging": {"T1w": "HCP-Aging_T1_metadata.csv", "T2w": "HCP-Aging_T2_metadata.csv"},
    "HCP-Development": {"T1w": "HCP-Dev_T1_metadata.csv", "T2w": "HCP-Dev_T2_metadata.csv"},
    "ABCD": {"T1w": "ABCD_T1_metadata.csv", "T2w": "ABCD_T2_metadata.csv"},
    "ADNI": {"T1w": "ADNI_T1_metadata.csv"},
}
ABCD_FOLLOWUP = {"ses-2YearFollowUpYArm1": 2, "ses-4YearFollowUpYArm1": 4}


def find_scans(cohort, root):
    """(subject, session, kind) -> path; a *fixed* file wins over an older one in the same place."""
    out = {}
    for d, _, names in os.walk(root):
        for n in sorted(names):
            if not re.search(r"mni_zscore.*cropped\.nii\.gz$", n):
                continue
            parts = os.path.relpath(os.path.join(d, n), root).split(os.sep)
            key = parse(cohort, parts, n)
            if key and (key not in out or "fixed" in n):
                out[key] = os.path.join(d, n)
    if cohort != "ADNI":                             # panels of these cohorts were drawn from the MNI-registered T1
        out = {k: warped(p, k[-1]) for k, p in out.items()}
    return out


def warped(path, kind):
    d = os.path.dirname(path)
    t = "T2" if kind.startswith("T2") else "T1"
    names = [n for n in sorted(os.listdir(d)) if n.endswith("_mni_warped.nii.gz") and "rigid" not in n
             and (t in n or not re.search(r"T[12]", n))]
    return os.path.join(d, names[0]) if names else path


def parse(cohort, parts, name):
    m = re.search(r"(T[12]w)_mni", name) or re.search(r"(T[12]w)", name)
    kind = m.group(1) if m else "T1w"
    if cohort == "HCP-YA":
        m = re.search(r"(T[12]w)_(MPR|SPC)(\d)_brain", name)
        d = re.search(r"T1w_MPR(\d)", "/".join(parts[:-1]))
        run = m.group(1) + "_" + m.group(2) + m.group(3) if m else d and (
            f"T1w_MPR{d.group(1)}" if kind == "T1w" else f"T2w_SPC{d.group(1)}")
        sid = next((p for p in parts if p.isdigit()), None)
        return (sid, f"{sid}_{run}", run) if run and sid else None
    if cohort in ("HCP-Aging", "HCP-Development"):
        sid = next((p for p in parts if re.match(r"HC[AD]\d+", p)), None)
        if not sid:
            return None
        sid = sid.split("_")[0] + "_V1_MR" if cohort == "HCP-Aging" else sid.split("_")[0]
        return sid, "", kind
    if cohort == "ABCD":
        sid = next((p for p in parts if p.startswith("sub-")), None)
        ses = next((p for p in parts if p.startswith("ses-")), None)
        return (sid, ses, kind) if sid and ses else None
    if cohort == "ADNI":
        if len(parts) < 3 or "T2" in name:
            return None
        return parts[0], parts[-2], parts[-3] if len(parts) > 3 else ""
    raise SystemExit(f"unknown cohort {cohort}")


def read_table(path):
    sep = "\t" if path.endswith(".txt") else ","
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter=sep))
    if path.endswith(".txt"):
        rows = rows[1:]                              # NDA tables: second line holds the descriptions
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, choices=sorted(FILES))
    ap.add_argument("--registration", required=True)
    ap.add_argument("--provider", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qc", nargs="*", default=[], help="ADNI: SynthSeg QC CSVs (mri_synthseg --qc)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scans = find_scans(a.cohort, a.registration)
    fn = globals()["rows_" + a.cohort.replace("-", "_")]
    rows = fn(scans, a.provider, a.qc) if a.cohort == "ADNI" else fn(scans, a.provider)
    kinds = [r.pop("_kind", "T1w") for r in rows]
    for kind, name in FILES[a.cohort].items():
        sel = [r for r, k in zip(rows, kinds) if k == kind]
        if not sel:
            continue
        sel.sort(key=lambda r: (r["subjectId"], r.get("sessionName", ""), r["MNI_Z_Cropped"]))
        with open(os.path.join(a.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sel[0]))
            w.writeheader()
            w.writerows(sel)
        print(f"{name}: {len(sel)} scans")


def rows_HCP_YA(scans, provider):
    demo = {r["Subject"]: r for r in read_table(provider[0])}
    sex = {"M": "1", "F": "2"}
    out = []
    for (sid, ses, run), path in scans.items():
        d = demo.get(sid, {})
        out.append({"_kind": run, "subjectId": sid, "sessionName": ses, "MNI_Z_Cropped": path,
                    "age": d.get("Age", ""), "sex": sex.get(d.get("Gender", ""), "")})
    return out


def rows_HCP_Aging(scans, provider):
    demo = {r["src_subject_id"]: r for r in read_table(provider[0])}
    sex = {"M": "1", "F": "2"}
    out = []
    for (sid, _, kind), path in scans.items():
        d = demo.get(sid.replace("_V1_MR", ""), {})
        age = f"{int(d['interview_age']) / 12:.1f}" if d.get("interview_age") else ""
        out.append({"_kind": kind, "subjectId": sid, "MNI_Z_Cropped": path, "age": age,
                    "sex": sex.get(d.get("sex", ""), "")})
    return out


rows_HCP_Development = rows_HCP_Aging


def rows_ABCD(scans, provider):
    demo = {"sub-" + r["subjectkey"].replace("_", ""): r for r in read_table(provider[0])
            if r.get("eventname") == "baseline_year_1_arm_1"}
    out = []
    for (sid, ses, kind), path in scans.items():
        d = demo.get(sid, {})
        age = d.get("demo_brthdat_v2", "")
        if age:
            age = str(float(age) + ABCD_FOLLOWUP.get(ses, 0))
        out.append({"_kind": kind, "subjectId": sid, "sessionName": ses, "MNI_Z_Cropped": path,
                    "age": age, "sex": d.get("demo_sex_v2", "")})
    return out


def rows_ADNI(scans, provider, qc_files=()):
    images, mriqc, ptdemog = [], [], []
    for p in provider:
        b = os.path.basename(p).upper()
        if b.startswith("MRIQC"):
            mriqc = read_table(p)
        elif b.startswith("PTDEMOG"):
            ptdemog = read_table(p)
        else:
            images += read_table(p)
    by_id, by_seq, by_day = {}, {}, {}
    for r in images:
        day = acq_day(r["Acq Date"])
        by_id.setdefault(r["Image Data ID"].lstrip("I"), r)
        by_seq.setdefault((r["Subject"], day, re.sub(r"[^A-Za-z0-9.\-]", "_", r["Description"])), r)
        by_day.setdefault((r["Subject"], day), r)
    scanner = {r["ParticipantID"]: r["ScannerManufacturer"].upper() for r in mriqc if r.get("ScannerManufacturer")}
    educ = {r["PTID"]: r["PTEDUCAT"] for r in ptdemog if r.get("PTEDUCAT")}
    qc = {}
    for f in qc_files:
        for r in read_table(f):
            m = re.search(r"_T1_(\d+)_", r.get("subject", ""))
            if m:
                qc.setdefault(m.group(1), synthseg_score(r))
    sex = {"M": "1", "F": "2", "X": "0"}
    out = []
    for (sid, acq, seq), path in scans.items():
        day = acq[:10]
        folder = os.path.dirname(path)
        ids = {m.group(1) or m.group(2) for n in os.listdir(folder) for m in [re.search(r"_T1_(\d+)_|^I(\d+)_T1w", n)] if m}
        iid = ids.pop() if len(ids) == 1 else None
        d = (iid and by_id.get(iid)) or by_seq.get((sid, day, seq)) or by_day.get((sid, day)) or {}
        own = os.path.join(folder, "synthseg_qc.csv")
        score = synthseg_score(read_table(own)[0]) if os.path.exists(own) else qc.get(iid, "")
        out.append({"subjectId": sid, "sessionName": day, "MNI_Z_Cropped": path, "age": d.get("Age", ""),
                    "sex": sex.get(d.get("Sex", ""), ""), "research_group": d.get("Group", ""),
                    "scanner_manufacturer": scanner.get(sid, ""), "education": educ.get(sid, ""),
                    "overall_qc_score": score})
    return out


def synthseg_score(r):
    v = [float(r[c]) for c in ("general white matter", "general grey matter", "general csf", "cerebellum",
                               "brainstem", "thalamus", "putamen+pallidum", "hippocampus+amygdala")]
    return f"{sum(v) / len(v):.6f}"


def acq_day(s):
    m, d, y = s.split("/")
    return f"{y}-{int(m):02d}-{int(d):02d}"


if __name__ == "__main__":
    main()
