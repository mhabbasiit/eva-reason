#!/usr/bin/env python
"""The v2 tool set."""
from __future__ import annotations

from v2.data import measurements as M
from v2.tools import normative as NORM
from v2.tools.base import ToolArg, ToolSpec, err, ok

HEMIS = ("left", "right")


def _lookup(item, key: str):
    if key not in item.measurements:
        return err(f"'{key}' is not available for cohort {item.cohort}")
    v = item.measurements[key]
    if v is None:
        return err(f"'{key}' has no value for this subject")
    return None, v


def h_subcortical_volume(item, structure: str, hemisphere: str):
    key = f"{hemisphere}_{structure}_volume"
    r = _lookup(item, key)
    if isinstance(r, tuple):
        return ok(round(r[1], 1), "mm^3", M.ALL[key].description)
    return r


def h_cortical_thickness(item, region: str, hemisphere: str):
    key = f"{hemisphere}_{region}_thickness"
    r = _lookup(item, key)
    if isinstance(r, tuple):
        return ok(round(r[1], 4), "mm", M.ALL[key].description)
    return r


def h_cortical_volume(item, region: str, hemisphere: str):
    """Gray-matter volume of a cortical region -- a different quantity from its thickness, and available where the cohort's export carries it."""
    key = f"{hemisphere}_{region}_cortical_volume"
    r = _lookup(item, key)
    if isinstance(r, tuple):
        return ok(round(r[1], 1), "mm^3", M.ALL[key].description)
    return r


def h_global_measure(item, measure: str):
    r = _lookup(item, measure)
    if isinstance(r, tuple):
        m = M.ALL.get(measure)
        return ok(round(r[1], 1), m.unit if m else None, m.description if m else None)
    return r


def h_laterality(item, structure: str):
    """Left vs right for one bilateral structure, plus the standard asymmetry index."""
    for suffix, kind in (("_thickness", "cortical_thickness"),
                         ("_cortical_volume", "cortical_volume"),
                         ("_volume", "subcortical_volume")):
        if f"left_{structure}{suffix}" in item.measurements:
            break
    else:
        return err(f"'{structure}' is not a bilateral structure available for "
                   f"cohort {item.cohort}")
    lk, rk = f"left_{structure}{suffix}", f"right_{structure}{suffix}"
    for k in (lk, rk):
        if k not in item.measurements:
            return err(f"'{structure}' is not a bilateral structure available for "
                       f"cohort {item.cohort}")
        if item.measurements[k] is None:
            return err(f"'{k}' has no value for this subject")
    lv, rv = item.measurements[lk], item.measurements[rk]
    unit = "mm" if kind == "cortical_thickness" else "mm^3"
    denom = (lv + rv) / 2
    ai = (lv - rv) / denom if denom else None
    return ok({"left": round(lv, 4), "right": round(rv, 4),
               "smaller_side": "left" if lv < rv else ("right" if rv < lv else "equal"),
               "asymmetry_index": round(ai, 4) if ai is not None else None},
              unit,
              "asymmetry_index = (left - right) / mean(left, right); positive means the "
              "left side is larger")


def h_normalized_volume(item, measure: str, denominator: str):
    for k in (measure, denominator):
        if k not in item.measurements:
            return err(f"'{k}' is not available for cohort {item.cohort}")
        if item.measurements[k] is None:
            return err(f"'{k}' has no value for this subject")
    num, den = item.measurements[measure], item.measurements[denominator]
    if not den:
        return err(f"'{denominator}' is zero for this subject; cannot normalise")
    ratio = num / den
    return ok({"ratio": round(ratio, 6), "percent": round(ratio * 100, 4)},
              "dimensionless", f"{measure} / {denominator}")


def h_normative_zscore(item, measurement: str):
    z, why = NORM.zscore(item.cohort, item.subject_id, measurement)
    if z is None:
        return err(why)
    return ok(round(z, 4), "z",
              "deviation from the PCNtoolkit braincharts lifespan_57K_82sites normative "
              "model (covariates age, sex, site). Distributional, not clinical.")


def h_subject_context(item, field: str):
    """Age, sex and site only."""
    if field == "age":
        d = item.disclosed_age
        if d is None:
            return err("age is not available for this subject")
        return ok({"age": d, "age_type": item.age_type}, None,
                  "exact age in years" if item.age_type == "exact"
                  else "the age band this dataset discloses; a finer value is not available")
    if field == "sex":
        v = item.demographics.get("sex")
        return ok(v, None) if v else err("sex is not available for this subject")
    if field == "site":
        v = item.demographics.get("site")
        return ok(v, None) if v else err(f"site is not recorded for cohort {item.cohort}")
    return err(f"'{field}' is not an available context field")


def h_mri_panel(item, roi: str):
    """A standardized structural MRI panel for one region of interest."""
    t1 = item.images.get("t1")
    if not t1:
        return err("no structural MRI is resolved for this subject")
    return ok({"roi": roi, "panel_available": True},
              None,
              "12-tile panel in fixed MNI world millimetres. NOTE: the standard variant is "
              "nonlinearly warped to a template, so ABSOLUTE SIZE IS NOT RECOVERABLE from "
              "it; use the measurement tools for quantities.")


def _specs() -> dict[str, ToolSpec]:
    return {s.name: s for s in (
        ToolSpec("subcortical_volume",
                 "Volume of one subcortical structure in one hemisphere.",
                 (ToolArg("structure", "which structure", M.SUBCORTICAL),
                  ToolArg("hemisphere", "which side", HEMIS)),
                 "volume in mm^3", h_subcortical_volume),
        ToolSpec("cortical_thickness",
                 "Mean cortical thickness of one region in one hemisphere.",
                 (ToolArg("region", "which cortical region", M.CORTICAL_REGIONS),
                  ToolArg("hemisphere", "which side", HEMIS)),
                 "thickness in mm", h_cortical_thickness),
        ToolSpec("cortical_volume",
                 "Gray-matter VOLUME of one cortical region in one hemisphere. This is a "
                 "different quantity from thickness and is not available in every cohort.",
                 (ToolArg("region", "which cortical region", None),
                  ToolArg("hemisphere", "which side", HEMIS)),
                 "volume in mm^3", h_cortical_volume),
        ToolSpec("global_measure",
                 "A whole-brain or global volume for this subject.",
                 (ToolArg("measure", "which global measure",
                          tuple(M.GLOBAL_MEASURES) + tuple(M.EXTRA)),),
                 "volume in mm^3", h_global_measure),
        ToolSpec("laterality",
                 "Left and right values for one bilateral structure, which side is "
                 "smaller, and the asymmetry index.",
                 (ToolArg("structure", "which bilateral structure",
                          M.SUBCORTICAL + M.CORTICAL_REGIONS),),
                 "both sides, the smaller side, and the asymmetry index",
                 h_laterality),
        ToolSpec("normalized_volume",
                 "One volume expressed as a fraction of another, e.g. ventricular volume "
                 "over intracranial volume.",
                 (ToolArg("measure", "the numerator measurement", None),
                  ToolArg("denominator", "the denominator measurement",
                          tuple(M.GLOBAL_MEASURES))),
                 "ratio and percent", h_normalized_volume),
        ToolSpec("normative_zscore",
                 "Deviation of one measurement from an age/sex/site-conditioned normative "
                 "model. Availability is limited; the tool says so when absent.",
                 (ToolArg("measurement", "which measurement to reference", None),),
                 "z score", h_normative_zscore),
        ToolSpec("subject_context",
                 "Non-imaging context: age, sex, or scanning site. Clinical and cognitive "
                 "variables are not available through any tool.",
                 (ToolArg("field", "which field", ("age", "sex", "site")),),
                 "the field value", h_subject_context),
        ToolSpec("mri_panel",
                 "A standardized structural MRI panel for a region of interest.",
                 (ToolArg("roi", "which region", ("bilateral_hippocampus", "ventricles")),),
                 "a panel reference", h_mri_panel),
    )}


SPECS: dict[str, ToolSpec] = _specs()

ROI_TO_RENDERER = {"bilateral_hippocampus": "R1HB", "ventricles": "R1VH"}


def available_tools(item) -> list[str]:
    """Tool names live for this item's COHORT."""
    live = ["subcortical_volume", "cortical_thickness", "global_measure", "laterality",
            "normalized_volume", "subject_context", "mri_panel"]
    if NORM.available_measurements(item.cohort):
        live.append("normative_zscore")
    if M.by_kind(item.cohort, "cortical_volume"):
        live.append("cortical_volume")
    return sorted(live)


def cohort_choices(item) -> dict[str, dict[str, list[str]]]:
    """Per-cohort argument vocabularies."""
    avail = M.available(item.cohort)

    def structures(kind: str) -> list[str]:
        return sorted({m.structure for m in avail.values()
                       if m.kind == kind and m.structure})

    sides: dict[tuple, set] = {}
    for m in avail.values():
        if m.structure and m.hemisphere:
            sides.setdefault((m.structure, m.kind), set()).add(m.hemisphere)
    bilateral = sorted({s for (s, _), h in sides.items() if h == {"left", "right"}})
    globals_here = sorted(k for k, m in avail.items() if m.kind == "global_volume")

    return {
        "subcortical_volume": {"structure": structures("subcortical_volume"),
                               "hemisphere": list(HEMIS)},
        "cortical_thickness": {"region": structures("cortical_thickness"),
                               "hemisphere": list(HEMIS)},
        "cortical_volume": {"region": structures("cortical_volume"),
                            "hemisphere": list(HEMIS)},
        "global_measure": {"measure": globals_here},
        "laterality": {"structure": bilateral},
        "normalized_volume": {"measure": sorted(avail), "denominator": globals_here},
        "normative_zscore": {"measurement": NORM.available_measurements(item.cohort)},
    }


def schemas(item) -> list[dict]:
    """The tool documentation the model is shown."""
    ch = cohort_choices(item)
    out = []
    for name in available_tools(item):
        s = SPECS[name].schema()
        for arg in s["arguments"]:
            if name in ch and arg["name"] in ch[name]:
                arg["choices"] = ch[name][arg["name"]]
        out.append(s)
    return out
