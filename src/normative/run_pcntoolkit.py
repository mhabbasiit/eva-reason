#!/usr/bin/env python3
"""Apply the PCNtoolkit `lifespan_57K_82sites` normative model to our cohorts."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "cohort_metadata"
MODEL_ZIP = ROOT / "data" / "external" / "lifespan_57K_82sites.zip"
SITE_IDS = ROOT / "data" / "external" / "site_ids_ct_82sites.txt"
MODEL_NAME = "lifespan_57K_82sites"

XMIN, XMAX = -5, 110

IDPS = {
    "FS_Vol_L_Hippocampus": "Left-Hippocampus",
    "FS_Vol_R_Hippocampus": "Right-Hippocampus",
    "FS_Vol_L_LatVentricle": "Left-Lateral-Ventricle",
    "FS_Vol_R_LatVentricle": "Right-Lateral-Ventricle",
}

DISTRACTOR_IDPS = {
    "FS_Vol_L_Amygdala": "Left-Amygdala",
    "FS_Vol_R_Amygdala": "Right-Amygdala",
    "FS_Vol_L_Thalamus": "Left-Thalamus-Proper",
    "FS_Vol_L_Caudate": "Left-Caudate",
    "FS_Vol_R_Caudate": "Right-Caudate",
    "FS_Vol_L_Putamen": "Left-Putamen",
    "FS_Vol_L_Pallidum": "Left-Pallidum",
    "FS_Vol_L_Accumbens": "Left-Accumbens-area",
}
ACQ1_IDPS = {
    "FS_Vol_R_Putamen": "Right-Putamen",
}

ALL_IDPS = {**IDPS, **DISTRACTOR_IDPS}

KNOWN_COLUMNS = {**IDPS, **DISTRACTOR_IDPS, **ACQ1_IDPS}

COHORTS = {
    "ABCD": ("abcd_neuroqa_merged.csv", "abcd_subject_id"),
    "ADNI": ("adni_neuroqa_merged.csv", "adni_subject_id"),
    "HCP-Aging": ("hcpaging_neuroqa_merged.csv", "hcpaging_subject_id"),
    "HCP-Development": ("hcpdev_neuroqa_merged.csv", "hcpdev_subject_id"),
    "HCP-YA": ("hcpya_neuroqa_merged.csv", "hcpya_subject_id"),
    "PPMI": ("ppmi_neuroqa_merged.csv", "ppmi_subject_id"),
}
HEALTHY = {"healthy", "healthy control", "cn", "control", "normal"}

SITE_MAP = {
    "HCP-Aging": {"MGH": "HCP_A_MGH", "UMinn": "HCP_A_UM", "WashU": "HCP_A_WU", "UCLA": "HCP_A_UCLA"},
    "HCP-Development": {"Harvard": "HCP_D_MGH", "UMinn": "HCP_D_UM", "WashU": "HCP_D_WU", "UCLA": "HCP_D_UCLA"},
    "HCP-YA": {"__all__": "hcp_ya"},
}
UNADAPTED = {"ADNI", "PPMI"}   # absent from the 82 training sites

ABCD_SITE_MAP = {f"site{i:02d}": f"ABCD_{i:02d}" for i in range(1, 22)}

EXACT_AGE = {
    "HCP-YA": dict(path=ROOT / "data" / "restricted" / "hcpya_age_in_yrs_RESTRICTED.csv",
                   key=["Subject"], on=["subject"], col="Age_in_Yrs",
                   note="HCP-1200 Restricted release; public release gives 5-year buckets"),
    "ABCD": dict(path=ROOT / "data" / "derived" / "abcd_exact_age.csv",
                 key=["abcd_subject_id", "session_nda"], on=["subject", "session"],
                 col="age_exact",
                 note="NDA abcd_lt01.txt interview_age (months) / 12"),
}


def numeric_age(s: pd.Series) -> pd.Series:
    a = pd.to_numeric(s, errors="coerce")
    if a.notna().mean() > 0.5:
        return a
    return s.map(lambda v: (float(v.split("-")[0]) + float(v.split("-")[1])) / 2
                 if isinstance(v, str) and "-" in v else np.nan)


def load_cohort(name: str, no_site: bool = False) -> pd.DataFrame:
    fn, subj = COHORTS[name]
    d = pd.read_csv(RAW / fn, low_memory=False)
    out = pd.DataFrame({
        "cohort": name,
        "subject": d[subj].astype(str),
        "age": numeric_age(d["age"]),
        "sex_raw": d["sex"].astype(str).str.strip().str.upper().str[0],
        "dx": d["DX"].astype(str).str.strip().str.lower() if "DX" in d.columns else "",
        "session": (d["session_nda"].astype(str) if "session_nda" in d.columns else ""),
    })
    out["sex"] = out["sex_raw"].map({"M": 1, "F": 0})
    for c in KNOWN_COLUMNS:
        out[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
    if name in SITE_MAP:
        m = SITE_MAP[name]
        out["site"] = m["__all__"] if "__all__" in m else d["site"].map(m)
    elif name == "ABCD" and not no_site:
        sm = pd.read_csv(ROOT / "data" / "derived" / "abcd_site.csv")
        sm["k"] = sm["abcd_subject_id"].astype(str) + "|" + sm["session_nda"].astype(str)
        raw_site = (out["subject"].astype(str) + "|" + out["session"].astype(str)).map(
            dict(zip(sm["k"], sm["site_id_l"])))
        out["site"] = raw_site.map(ABCD_SITE_MAP)
        n22 = int((raw_site == "site22").sum())
        nomap = int(raw_site.isna().sum())
        print(f"  ABCD: confirmed site mapping applied to {out['site'].notna().sum()}/{len(out)} rows"
              f"  (excluded: {n22} site22 with no reference counterpart, "
              f"{nomap} with no site label)")
    else:
        out["site"] = None      # un-adapted: all site dummies zero
    out["healthy"] = out["dx"].isin(HEALTHY)
    out["age_source"] = "cohort_release"
    if name in EXACT_AGE:
        cfg = EXACT_AGE[name]
        if cfg["path"].exists():
            ex = pd.read_csv(cfg["path"])
            for k in cfg["key"]:
                ex[k] = ex[k].astype(str)
            ex = ex[cfg["key"] + [cfg["col"]]].drop_duplicates(cfg["key"])
            ex.columns = cfg["on"] + ["_exact"]
            for c in cfg["on"]:
                out[c] = out[c].astype(str)
            out = out.merge(ex, on=cfg["on"], how="left")
            n = int(out["_exact"].notna().sum())
            out.loc[out["_exact"].notna(), "age_source"] = "exact"
            out["age"] = pd.to_numeric(out["_exact"], errors="coerce").where(
                out["_exact"].notna(), out["age"])
            out = out.drop(columns=["_exact"])
            print(f"  {name}: exact age applied to {n}/{len(out)} rows "
                  f"({n/len(out)*100:.1f}%) — {cfg['note']}")
        else:
            print(f"  {name}: WARNING exact-age file not found, keeping the cohort "
                  f"release age — {cfg['path']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="writable scratch dir for model copies")
    ap.add_argument("--sample", type=int, default=0, help="cap rows per cohort (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cohorts", default="", help="comma-separated subset; default all")
    ap.add_argument("--tag", default="", help="suffix for output filenames")
    ap.add_argument("--idps", default="atoms",
                    choices=["atoms", "distractors", "acq1", "all"],
                    help="which IDP set to score (E30 added the distractor set; "
                         "ACQ-1 added the acq1 set)")
    ap.add_argument("--no-site", default="", help="comma-separated cohorts scored without site adaptation "
                    "(the abcd_exact tables used by the tools were made this way)")
    args = ap.parse_args()
    idp_set = {"atoms": IDPS, "distractors": DISTRACTOR_IDPS,
               "acq1": ACQ1_IDPS, "all": ALL_IDPS}[args.idps]
    wanted = [c.strip() for c in args.cohorts.split(",") if c.strip()] or list(COHORTS)

    from pcntoolkit.normative import predict
    from pcntoolkit.util.utils import create_design_matrix

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    model_root = work / MODEL_NAME
    if not model_root.exists():
        with zipfile.ZipFile(MODEL_ZIP) as z:
            z.extractall(work)
    site_ids_tr = SITE_IDS.read_text().splitlines()
    assert len(site_ids_tr) == 82, f"expected 82 training sites, got {len(site_ids_tr)}"

    no_site = {c.strip() for c in args.no_site.split(",") if c.strip()}
    UNADAPTED.update(no_site)
    df = pd.concat([load_cohort(c, c in no_site) for c in wanted], ignore_index=True)
    df = df[df["age"].notna() & df["sex"].notna()]
    if args.sample:
        df = (df.groupby("cohort", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), args.sample), random_state=args.seed)))
    df = df.reset_index(drop=True)
    print(f"rows to score: {len(df):,}\n{df.groupby('cohort').size().to_dict()}\n")

    if "ABCD" in wanted and "ABCD" not in no_site:
        n0 = len(df)
        df = df[~((df.cohort == "ABCD") & df.site.isna())]
        if n0 != len(df):
            print(f"  dropped {n0-len(df):,} ABCD rows without a mappable site "
                  f"(site22 or unjoined) — excluded, not silently averaged")
    for c in df.cohort.unique():
        if c in UNADAPTED:
            continue
        bad = df[(df.cohort == c) & df.site.isna()]
        if len(bad):
            raise SystemExit(
                f"{c}: {len(bad)} rows have no site mapping and {c} is not declared "
                f"un-adapted. Scoring them would silently place them at the "
                f"reference-average site. Add a SITE_MAP entry or add {c} to UNADAPTED.")
    unknown = set(df.site.dropna()) - set(site_ids_tr)
    if unknown:
        raise SystemExit(f"site names absent from the training list: {sorted(unknown)}")

    results = {}
    cwd0 = os.getcwd()
    for col, idp in idp_set.items():
        sub = df[df[col].notna()].copy()
        if sub.empty:
            continue
        idp_src = model_root / idp
        idp_dir = work / "runs" / idp
        if idp_dir.exists():
            shutil.rmtree(idp_dir)
        idp_dir.mkdir(parents=True)
        shutil.copytree(idp_src / "Models", idp_dir / "Models")

        X = create_design_matrix(sub[["age", "sex"]].to_numpy(dtype=float),
                                 site_ids=sub["site"].to_numpy(),
                                 all_sites=site_ids_tr,
                                 basis="bspline", xmin=XMIN, xmax=XMAX)
        cov_f = idp_dir / "cov_bspline_te.txt"
        resp_f = idp_dir / "resp_te.txt"
        np.savetxt(cov_f, X)
        np.savetxt(resp_f, sub[col].to_numpy(dtype=float))

        os.chdir(idp_dir)
        try:
            _, _, Z = predict(str(cov_f), alg="blr", respfile=str(resp_f),
                              model_path=str(idp_dir / "Models"),
                              inputsuffix="estimate")
        finally:
            os.chdir(cwd0)
        sub["z"] = np.squeeze(np.asarray(Z))
        results[idp] = sub[["cohort", "subject", "age", "sex", "site", "healthy", "z"]]
        print(f"{idp:26s} scored {len(sub):6,}")

    print("\n" + "=" * 96)
    print("MEDIAN z OF HEALTHY CONTROLS PER COHORT  —  a calibrated reference should sit near 0")
    print("=" * 96)
    rows = []
    for idp, r in results.items():
        h = r[r.healthy]
        for coh, g in h.groupby("cohort"):
            rows.append(dict(idp=idp, cohort=coh, n=len(g),
                             median_z=float(np.median(g.z)), mean_z=float(np.mean(g.z)),
                             sd_z=float(np.std(g.z)),
                             q25=float(np.percentile(g.z, 25)), q75=float(np.percentile(g.z, 75)),
                             adapted=coh not in UNADAPTED))
    R = pd.DataFrame(rows)
    for idp in results:
        print(f"\n--- {idp}")
        print(f"{'cohort':18s} {'site':>10s} {'n':>7s} {'median z':>9s} {'mean z':>8s} {'SD':>6s} {'IQR':>16s}")
        for _, x in R[R.idp == idp].sort_values("cohort").iterrows():
            tag = "in-ref" if x.adapted else "UNADAPT"
            print(f"{x.cohort:18s} {tag:>10s} {x.n:7,} {x.median_z:9.3f} {x.mean_z:8.3f} "
                  f"{x.sd_z:6.2f} [{x.q25:6.2f},{x.q75:6.2f}]")

    tag = f"_{args.tag}" if args.tag else ""
    outdir = ROOT / "results" / "normative"
    outdir.mkdir(parents=True, exist_ok=True)
    R.to_csv(outdir / f"healthy_control_calibration{tag}.csv", index=False)
    for idp, r in results.items():
        r.to_csv(outdir / f"z_{idp}{tag}.csv", index=False)
    (outdir / f"run_config{tag}.json").write_text(json.dumps({
        "model": MODEL_NAME, "xmin": XMIN, "xmax": XMAX,
        "covariates": ["age", "sex(0=F,1=M)"], "basis": "bspline cubic, 5 knots",
        "python": sys.version.split()[0], "numpy": np.__version__,
        "pcntoolkit": "0.35", "sample_cap": args.sample, "seed": args.seed,
        "unadapted_cohorts": sorted(UNADAPTED), "site_map": SITE_MAP,
        "cohorts_run": wanted, "idp_set": args.idps, "idps": sorted(idp_set.values()),
    }, indent=2))
    print(f"\nwrote {outdir}/healthy_control_calibration{tag}.csv")


if __name__ == "__main__":
    main()
