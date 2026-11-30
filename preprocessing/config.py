"""Settings of the structural MRI preprocessing (skull stripping, MNI registration, z-score, crop).

Set before running any script in this folder:
    SMRI_COHORT       HCP-YA | HCP-Aging | HCP-Development | ABCD | ADNI
    SMRI_INPUT_DIR    folder with the downloaded T1 images (layout below)
    SMRI_OUTPUT_DIR   folder for the outputs
    SYNTHSTRIP_SIF    SynthStrip Singularity/Apptainer image (or set FREESURFER_HOME with mri_synthstrip)
"""
import os

COHORT = os.environ.get("SMRI_COHORT", "")
INPUT_DIR = os.environ.get("SMRI_INPUT_DIR", "")
OUTPUT_DIR = os.environ.get("SMRI_OUTPUT_DIR", "")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# layout of SMRI_INPUT_DIR and name of the T1 image, per cohort
PRESETS = {
    # <subject>_3T_Structural_unproc.zip unpacked: <root>/<subject>/unprocessed/3T/T1w_MPR1/<subject>_3T_T1w_MPR1.nii.gz
    "HCP-YA": ("{root}/{subject}/unprocessed/3T/T1w_MPR1", "*_3T_T1w_MPR1.nii.gz"),
    # NDA fmriresults01, Structural Preprocessed: <root>/<subject>_V1_MR/T1w/T1w_acpc_dc_restore.nii.gz
    "HCP-Aging": ("{root}/{subject}/T1w", "T1w_acpc_dc_restore.nii.gz"),
    "HCP-Development": ("{root}/{subject}/T1w", "T1w_acpc_dc_restore.nii.gz"),
    # ABCD-MPROC-T1 archives unpacked: <root>/sub-<id>/ses-<event>/anat/*_T1w.nii.gz
    "ABCD": ("{root}/{subject}/{session}/anat", "*run-01_T1w.nii.gz"),
    # ADNI DICOM converted with dcm2niix (REPRODUCE.md): <root>/<subject>/<acquisition date-time>/<image id>_T1w.nii.gz
    "ADNI": ("{root}/{subject}/{session}", "*_T1w.nii.gz"),
}
STRUCTURE, SKULLSTRIP_T1_FILE_PATTERN = PRESETS.get(COHORT, ("{root}/{subject}/{session}/anat", "*_T1w.nii.gz"))
SKULLSTRIP_T2_FILE_PATTERN = "*_T2w.nii.gz"
MODALITIES = ["T1w"]
SUBJECTS = None
SESSIONS = None
FORCE_REPROCESSING = False

CPU_CORES = os.cpu_count() or 1
ENABLE_PARALLEL = True
MAX_WORKERS = int(os.environ.get("SMRI_WORKERS", "8"))

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

FREESURFER_HOME = os.environ.get("FREESURFER_HOME", "")
SYNTHSTRIP_BIN = os.path.join(FREESURFER_HOME, "bin", "mri_synthstrip")
SYNTHSTRIP_SIF_PATH = os.environ.get("SYNTHSTRIP_SIF", "")

ENABLE_QC = True
QC_GENERATE_IMAGES = False
QC_SUMMARY_FILE = "qc_summary.csv"
QC_BRAIN_VOLUME_MIN_ML = 800
QC_BRAIN_VOLUME_MAX_ML = 2000

MNI_TEMPLATE_VERSION = "MNI152NLin2009cAsym"
MNI_TEMPLATE_RESOLUTION = 1

POSTPROCESS_APPLY_N4 = True
POSTPROCESS_CROP_MARGIN = 1

STAGE_ROOTS = {
    "skullstrip": os.path.join(OUTPUT_DIR, "skullstrip"),
    "registration": os.path.join(OUTPUT_DIR, "registration"),
    "qc": os.path.join(OUTPUT_DIR, "QC"),
}
FORCE_REPROCESS = FORCE_REPROCESSING
QC_DIR = STAGE_ROOTS["qc"]
SKULLSTRIP_DIR = STAGE_ROOTS["skullstrip"]
REGISTRATION_DIR = STAGE_ROOTS["registration"]
POSTPROCESS_MODALITIES = ["T1"]
POSTPROCESS_SUBJECTS = SUBJECTS
