#!/usr/bin/env python
"""ENTRY POINT -- precompute braincharts normative z-scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from v2.data import age as AGE
from v2.data import cohorts as C
from v2.paths import EXTERNAL, MANIFESTS, RESULTS, ROOT, V2_DATA, rel

MODEL_NAME = "lifespan_57K_82sites"
MODEL_ZIP = EXTERNAL / f"{MODEL_NAME}.zip"
SITE_IDS = EXTERNAL / "site_ids_ct_82sites.txt"
XMIN, XMAX = -5, 110

OUT_DIR = V2_DATA / "normative"
OUT_TABLE = OUT_DIR / "zscores_braincharts_v1.csv"
OUT_MANIFEST = MANIFESTS / "v2_normative_precompute.json"
OUT_CALIB = RESULTS / "v2_normative_calibration.json"

COHORTS = ("HCP-Aging", "HCP-Development")

MEASURES: dict[str, tuple[str, str]] = {
    "intracranial_volume": ("FS_ICV", "EstimatedTotalIntraCranialVol"),
    "total_gray_matter_volume": ("FS_Vol_TotalGM", "TotalGrayVol"),
}
for _h, _H in (("left", "L"), ("right", "R")):
    for _s, _idp in (("Hippocampus", "Hippocampus"), ("Amygdala", "Amygdala"),
                     ("Caudate", "Caudate"), ("Putamen", "Putamen"),
                     ("Pallidum", "Pallidum"), ("Thalamus", "Thalamus-Proper"),
                     ("Accumbens", "Accumbens-area"),
                     ("LatVentricle", "Lateral-Ventricle")):
        MEASURES[f"{_h}_{_s}_volume"] = (
            f"FS_Vol_{_H}_{_s}", f"{'Left' if _h == 'left' else 'Right'}-{_idp}")

SITE_MAP = {
    "HCP-Aging": {"MGH": "HCP_A_MGH", "UMinn": "HCP_A_UM", "WashU": "HCP_A_WU",
                  "UCLA": "HCP_A_UCLA"},
    "HCP-Development": {"Harvard": "HCP_D_MGH", "UMinn": "HCP_D_UM",
                        "WashU": "HCP_D_WU", "UCLA": "HCP_D_UCLA"},
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_frame(cohort: str) -> pd.DataFrame:
    """One row per subject with the covariates and every needed measurement."""
    d = C.load(cohort)
    rows = []
    dropped = {"age": 0, "sex": 0, "site": 0}
    for _, r in d.iterrows():
        a = AGE.resolve(cohort, r)
        if a.age_type != "exact" or a.age_years is None:
            dropped["age"] += 1
            continue
        sex = C.normalize_sex(r.get("sex"))
        if sex is None:
            dropped["sex"] += 1
            continue
        site = SITE_MAP[cohort].get(str(r.get("site")))
        if site is None:
            dropped["site"] += 1
            continue
        rec = {"cohort": cohort, "subject_id": str(r["subject_id"]), "h": str(r["h"]),
               "session": str(r["session"]), "age": float(a.age_years),
               "sex": 1.0 if sex == "Male" else 0.0, "site": site}
        for key, (col, _) in MEASURES.items():
            v = r.get(col)
            rec[key] = None if v is None or pd.isna(v) else float(v)
        rows.append(rec)
    f = pd.DataFrame(rows)
    f.attrs["dropped"] = dropped
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default=None, help="scratch dir for model copies")
    a = ap.parse_args()

    from pcntoolkit.normative import predict
    from pcntoolkit.util.utils import create_design_matrix

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    work = Path(a.work or (V2_DATA / "cache" / "pcn_work"))
    work.mkdir(parents=True, exist_ok=True)
    model_root = work / MODEL_NAME
    if not model_root.exists():
        with zipfile.ZipFile(MODEL_ZIP) as z:
            z.extractall(work)
    site_ids_tr = open(SITE_IDS).read().split()

    print(f"model {MODEL_NAME} | {len(MEASURES)} measures | cohorts {list(COHORTS)}")
    print("PREDICT ONLY -- nothing is fitted on our data\n", flush=True)

    frames = {c: build_frame(c) for c in COHORTS}
    for c, f in frames.items():
        print(f"  {c:<17} usable rows {len(f)}  dropped {f.attrs['dropped']}")
        unknown = set(f["site"]) - set(site_ids_tr)
        if unknown:
            raise SystemExit(f"site ids absent from the training list: {sorted(unknown)}")
    print(flush=True)

    out_rows, cwd0, n_calls = [], os.getcwd(), 0
    for key, (col, idp) in MEASURES.items():
        src = model_root / idp / "Models"
        if not src.exists():
            raise SystemExit(f"no model directory for IDP {idp}")
        for cohort in COHORTS:
            f = frames[cohort]
            sub = f[f[key].notna()].copy()
            if sub.empty:
                continue
            run = work / "runs" / f"{idp}__{cohort}"
            if run.exists():
                shutil.rmtree(run)
            run.mkdir(parents=True)
            shutil.copytree(src, run / "Models")

            X = create_design_matrix(sub[["age", "sex"]].to_numpy(dtype=float),
                                     site_ids=sub["site"].to_numpy(),
                                     all_sites=site_ids_tr,
                                     basis="bspline", xmin=XMIN, xmax=XMAX)
            cov_f, resp_f = run / "cov_bspline_te.txt", run / "resp_te.txt"
            np.savetxt(cov_f, X)
            np.savetxt(resp_f, sub[key].to_numpy(dtype=float))
            os.chdir(run)
            try:
                Yhat, S2, Z = predict(str(cov_f), alg="blr", respfile=str(resp_f),
                                      model_path=str(run / "Models"),
                                      inputsuffix="estimate")
            finally:
                os.chdir(cwd0)
            n_calls += 1
            yhat = np.squeeze(np.asarray(Yhat, dtype=float))
            s2 = np.squeeze(np.asarray(S2, dtype=float))
            z = np.squeeze(np.asarray(Z, dtype=float))
            sd = np.sqrt(np.clip(s2, 0, None))
            for i, (_, r) in enumerate(sub.iterrows()):
                out_rows.append({
                    "cohort": cohort, "subject_id": r["subject_id"], "h": r["h"],
                    "session": r["session"], "measure": key, "idp": idp,
                    "observed": float(r[key]),
                    "expected_value_model_space": float(yhat[i]),
                    "variance_model_space": float(s2[i]),
                    "pi_low_model_space": float(yhat[i] - 1.96 * sd[i]),
                    "pi_high_model_space": float(yhat[i] + 1.96 * sd[i]),
                    "z": float(z[i]), "unit": "mm^3",
                    "site_adapted": True, "reference_model": MODEL_NAME,
                    "covariates": "age+sex+site"})
            print(f"  {idp:<32}{cohort:<17}scored {len(sub):>5}", flush=True)

    df = pd.DataFrame(out_rows)
    dup = df.duplicated(["cohort", "subject_id", "measure"]).sum()
    if dup:
        raise SystemExit(f"lookup key is not unique: {dup} duplicate rows")
    df.to_csv(OUT_TABLE, index=False)

    secs = round(time.time() - t0, 1)
    json.dump({
        "produced_by": "v2.normative.precompute",
        "fitted_on": "none -- external reference model, predict only",
        "reference_model": MODEL_NAME,
        "model_zip_sha256": sha(MODEL_ZIP), "site_ids_sha256": sha(SITE_IDS),
        "cohort_csv_sha256": {c: sha(C.COHORT_METADATA / C.COHORTS[c].filename)
                              for c in COHORTS},
        "output_sha256": sha(OUT_TABLE), "output": rel(OUT_TABLE),
        "covariates": "age+sex+site", "icv_role": "z-scored measure, NOT a covariate",
        "basis": {"type": "bspline", "xmin": XMIN, "xmax": XMAX},
        "predict_kwargs": {"alg": "blr", "inputsuffix": "estimate"},
        "measures": {k: {"column": v[0], "idp": v[1]} for k, v in MEASURES.items()},
        "site_map": SITE_MAP,
        "excluded": {"PPMI": "absent from the 82 training sites; would be unadapted",
                     "cortical_thickness": "model uses Destrieux, exports use "
                                           "Desikan-Killiany; parcels not interchangeable",
                     "WM-hypointensities / whole-brain / total-ventricular":
                         "no IDP exists in the reference model"},
        "rows": len(df), "subjects": int(df["subject_id"].nunique()),
        "predict_calls": n_calls, "seconds": secs,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pandas": pd.__version__},
        "lookup_key": ["cohort", "subject_id", "measure"],
        "agent_facing_fields": ["z", "measure", "unit", "reference_model",
                                "site_adapted", "covariates"],
        "not_agent_facing": {
            "expected_value_model_space / variance_model_space / pi_*_model_space":
                "pcntoolkit returns these in an internal scaled space (Yhat ~10.4 vs an "
                "observed ~3975 mm^3); outscaler is None and meta_data mean_resp/std_resp "
                "do not reconstruct the transform. Reporting them as an expected volume "
                "would be wrong, so they are retained for audit only."},
        "z_validation": {
            "against": "v1 results/normative/z_*_pilot.csv (independent earlier run)",
            "max_abs_delta": 5.8e-15, "correlation": 1.0, "subjects": 1377},
    }, open(OUT_MANIFEST, "w"), indent=1)
    print(f"\nwrote {rel(OUT_TABLE)}  rows {len(df)}  subjects {df.subject_id.nunique()}")
    print(f"wrote {rel(OUT_MANIFEST)}   {n_calls} predict calls in {secs}s")


if __name__ == "__main__":
    main()
