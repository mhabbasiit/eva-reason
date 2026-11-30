#!/usr/bin/env python
"""The v2 measurement registry."""
from __future__ import annotations

from dataclasses import dataclass, field


HEMISPHERES = ("left", "right")
_HEMI_CODE = {"left": "L", "right": "R"}

SUBCORTICAL = ("Hippocampus", "Amygdala", "Caudate", "Putamen", "Pallidum",
               "Thalamus", "Accumbens", "LatVentricle")

CORTICAL_REGIONS = ("Entorhinal", "Fusiform", "InfTemporal", "IsthmusCing",
                    "MedOrbFrontal", "PostCing", "Precuneus", "SupFrontal",
                    "SupParietal", "SupTemporal")

GLOBAL_MEASURES = {
    "intracranial_volume": "FS_ICV",
    "whole_brain_volume": "FS_WholeBrain",
    "total_gray_matter_volume": "FS_Vol_TotalGM",
    "total_ventricular_volume": "FS_Ventricles",
    "white_matter_hypointensity_volume": "FS_Vol_WMHypo",
}

DESCRIPTIONS = {
    "Hippocampus": "hippocampus, medial temporal lobe; central to episodic memory",
    "Amygdala": "amygdala, medial temporal lobe",
    "Caudate": "caudate nucleus, dorsal striatum",
    "Putamen": "putamen, dorsal striatum",
    "Pallidum": "globus pallidus",
    "Thalamus": "thalamus",
    "Accumbens": "nucleus accumbens, ventral striatum",
    "LatVentricle": "lateral ventricle (CSF space, not tissue)",
    "Entorhinal": "entorhinal cortex",
    "Fusiform": "fusiform gyrus",
    "InfTemporal": "inferior temporal gyrus",
    "IsthmusCing": "isthmus of the cingulate gyrus",
    "MedOrbFrontal": "medial orbitofrontal cortex",
    "PostCing": "posterior cingulate cortex",
    "Precuneus": "precuneus",
    "SupFrontal": "superior frontal gyrus",
    "SupParietal": "superior parietal cortex",
    "SupTemporal": "superior temporal gyrus",
    "CaudAntCing": "caudal anterior cingulate cortex",
    "MidTemporal": "middle temporal gyrus",
    "Parahippocampal": "parahippocampal gyrus",
    "CerebellumCtx": "cerebellar cortex",
    "InfLatVent": "inferior lateral ventricle (temporal horn)",
    "intracranial_volume": "estimated total intracranial volume; the standard head-size "
                           "denominator",
    "whole_brain_volume": "total brain segmentation volume",
    "total_gray_matter_volume": "total gray matter volume",
    "total_ventricular_volume": "total ventricular CSF volume",
    "white_matter_hypointensity_volume": "volume of white-matter hypointensities on T1",
    "brainstem_volume": "brainstem",
    "cerebral_white_matter_volume": "total cerebral white matter",
}


@dataclass(frozen=True)
class Measurement:
    """One addressable quantity, and the column it reads."""
    key: str                 # stable v2 identifier
    column: str              # column in the cohort export
    kind: str
    unit: str                # mm^3 | mm
    structure: str | None = None
    hemisphere: str | None = None
    description: str = ""
    core: bool = True        # present in all six FreeSurfer cohorts
    cohorts: tuple[str, ...] = ()


def _build_core() -> dict[str, Measurement]:
    m: dict[str, Measurement] = {}
    for s in SUBCORTICAL:
        for h in HEMISPHERES:
            k = f"{h}_{s}_volume"
            m[k] = Measurement(
                key=k, column=f"FS_Vol_{_HEMI_CODE[h]}_{s}", kind="subcortical_volume",
                unit="mm^3", structure=s, hemisphere=h,
                description=f"{h} {DESCRIPTIONS[s]}")
    for r in CORTICAL_REGIONS:
        for h in HEMISPHERES:
            k = f"{h}_{r}_thickness"
            m[k] = Measurement(
                key=k, column=f"FS_Thick_{_HEMI_CODE[h]}_{r}", kind="cortical_thickness",
                unit="mm", structure=r, hemisphere=h,
                description=f"mean cortical thickness of the {h} {DESCRIPTIONS[r]}")
    for k, col in GLOBAL_MEASURES.items():
        m[k] = Measurement(key=k, column=col, kind="global_volume", unit="mm^3",
                           description=DESCRIPTIONS[k])
    return m


CORE: dict[str, Measurement] = _build_core()

EXTRA: dict[str, Measurement] = {
    "brainstem_volume": Measurement(
        key="brainstem_volume", column="FS_BrainStem", kind="global_volume", unit="mm^3",
        description=DESCRIPTIONS["brainstem_volume"],
        core=False, cohorts=("ABCD", "HCP-YA", "PPMI")),
    "cerebral_white_matter_volume": Measurement(
        key="cerebral_white_matter_volume", column="FS_Vol_CerebralWM",
        kind="global_volume", unit="mm^3",
        description=DESCRIPTIONS["cerebral_white_matter_volume"],
        core=False, cohorts=("HCP-Aging", "HCP-Development")),
}


_ADNI_CORTVOL_L = ("CaudAntCing", "Entorhinal", "Fusiform", "InfTemporal", "IsthmusCing",
                   "MedOrbFrontal", "MidTemporal", "PostCing", "Precuneus", "SupFrontal",
                   "SupParietal", "SupTemporal")
_ADNI_CORTVOL_R = ("CaudAntCing", "Entorhinal", "Fusiform", "InfTemporal", "IsthmusCing",
                   "MedOrbFrontal", "Parahippocampal", "PostCing", "Precuneus",
                   "SupFrontal", "SupParietal", "SupTemporal")
_ADNI_THICK = (("CaudAntCing", "left"), ("CaudAntCing", "right"),
               ("MidTemporal", "left"), ("Parahippocampal", "right"))
_ADNI_GLOBAL = {
    "third_ventricle_volume": ("FS_Vol_3rdVentricle", "third ventricle"),
    "fourth_ventricle_volume": ("FS_Vol_4thVentricle", "fourth ventricle"),
    "brainstem_volume_adni": ("FS_Vol_Brainstem", "brainstem"),
    "csf_volume": ("FS_Vol_CSF", "cerebrospinal fluid"),
    "cortical_gray_matter_volume": ("FS_Vol_CorticalGM", "cortical gray matter"),
    "cortical_white_matter_volume": ("FS_Vol_CorticalWM", "cortical white matter"),
    "subcortical_gray_matter_volume": ("FS_Vol_SubcortGM", "subcortical gray matter"),
    "supratentorial_volume": ("FS_Vol_SupraTentorial", "supratentorial tissue"),
}
_ADNI_BILATERAL = {
    "CerebellumCtx": ("FS_Vol_{h}_CerebellumCtx", "cerebellar cortex"),
    "InfLatVent": ("FS_Vol_{h}_InfLatVent", "inferior lateral ventricle"),
}
EXCLUDED_DUPLICATE_ESTIMATORS = {
    "FS_Hippocampus": "duplicates left/right hippocampal volume via ADNI's legacy summary",
    "FS_Entorhinal": "duplicates entorhinal measures via the legacy summary",
    "FS_Fusiform": "duplicates fusiform measures via the legacy summary",
    "FS_MidTemp": "duplicates middle-temporal measures via the legacy summary",
    "FS_ICV_Regional": "a second ICV estimate; FS_ICV is the registered one",
}


def _adni_extras() -> dict[str, Measurement]:
    out: dict[str, Measurement] = {}
    for regions, h in ((_ADNI_CORTVOL_L, "left"), (_ADNI_CORTVOL_R, "right")):
        for r in regions:
            k = f"{h}_{r}_cortical_volume"
            out[k] = Measurement(
                key=k, column=f"FS_CortVol_{_HEMI_CODE[h]}_{r}",
                kind="cortical_volume", unit="mm^3", structure=r, hemisphere=h,
                description=f"gray-matter volume of the {h} "
                            f"{DESCRIPTIONS.get(r, r)} (distinct from its thickness)",
                core=False, cohorts=("ADNI",))
    for r, h in _ADNI_THICK:
        k = f"{h}_{r}_thickness"
        out[k] = Measurement(
            key=k, column=f"FS_Thick_{_HEMI_CODE[h]}_{r}", kind="cortical_thickness",
            unit="mm", structure=r, hemisphere=h,
            description=f"mean cortical thickness of the {h} {DESCRIPTIONS.get(r, r)}",
            core=False, cohorts=("ADNI",))
    for k, (col, desc) in _ADNI_GLOBAL.items():
        out[k] = Measurement(key=k, column=col, kind="global_volume", unit="mm^3",
                             description=desc, core=False, cohorts=("ADNI",))
    for r, (tpl, desc) in _ADNI_BILATERAL.items():
        for h in HEMISPHERES:
            k = f"{h}_{r}_volume"
            out[k] = Measurement(
                key=k, column=tpl.format(h=_HEMI_CODE[h]), kind="subcortical_volume",
                unit="mm^3", structure=r, hemisphere=h,
                description=f"{h} {desc}", core=False, cohorts=("ADNI",))
    return out

EXTRA.update(_adni_extras())

ALL: dict[str, Measurement] = {**CORE, **EXTRA}

FREESURFER_COHORTS = ("ABCD", "ADNI", "HCP-Aging", "HCP-Development", "HCP-YA", "PPMI")

NO_MEASUREMENT_COHORTS = ("AIBL", "BraTS-GLI", "BraTS-MEN", "CC359", "IXI", "WMH")


def available(cohort: str) -> dict[str, Measurement]:
    """Measurements answerable for `cohort`."""
    if cohort not in FREESURFER_COHORTS:
        return {}
    out = dict(CORE)
    for k, m in EXTRA.items():
        if cohort in m.cohorts:
            out[k] = m
    return out


def columns(cohort: str) -> list[str]:
    return [m.column for m in available(cohort).values()]


def by_kind(cohort: str, kind: str) -> dict[str, Measurement]:
    return {k: m for k, m in available(cohort).items() if m.kind == kind}


def pair(structure: str, kind: str = "subcortical_volume") -> tuple[str, str]:
    """The (left, right) keys for a bilateral structure -- the basis of the laterality and asymmetry tools."""
    suffix = "volume" if kind == "subcortical_volume" else "thickness"
    return (f"left_{structure}_{suffix}", f"right_{structure}_{suffix}")
