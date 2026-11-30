#!/usr/bin/env python3
"""
NeuroQA — Step 1: Build HCP-YA Metadata CSV

Merges HCP-YA T1 scan metadata with FreeSurfer volumes/thickness (unrestricted CSV),
NIH Toolbox cognitive scores, MMSE, NEO-FFI personality, and scanner info (md.csv).

ID MAPPING:
  All files use the numeric 6-digit Subject ID.
  T1 metadata: subjectId column. FS/cognitive: Subject column.

SCAN HANDLING:
  Each subject has up to 2 T1 runs (MPR1/MPR2) and 2 T2 runs (SPC1/SPC2).
  We use MPR1 as the primary T1 (1,113 subjects). MPR2/T2 availability is flagged.

PREREQUISITES:
  HCP-YA data access (https://db.humanconnectome.org/).

USAGE:
  python 01_build_hcpya_metadata.py \\
    --t1meta    <path/to/processed/Structural/metadata/> \\
    --metadata  <path/to/HCP-YA/metadata/> \\
    --output    ../outputs/hcpya_neuroqa_merged.csv
"""

import csv
import os
import argparse
from collections import defaultdict, Counter

# ── Argument parsing ──
parser = argparse.ArgumentParser(description='Build HCP-YA NeuroQA metadata CSV')
parser.add_argument('--t1meta', required=True, help='Path to processed Structural metadata dir')
parser.add_argument('--metadata', required=True, help='Path to HCP-YA metadata dir (unrestricted + md.csv)')
parser.add_argument('--output', default='../outputs/hcpya_neuroqa_merged.csv', help='Output CSV path')
args = parser.parse_args()

T1_DIR = args.t1meta
META_DIR = args.metadata
OUTPUT_CSV = args.output

# ── Helpers ──
sex_map = {'1': 'Male', '2': 'Female', 'M': 'Male', 'F': 'Female'}

def safe_float(v):
    if v is None or str(v).strip() == '':
        return None
    try:
        return float(str(v).strip())
    except (ValueError, TypeError):
        return None

# ── FS Column Mapping (unrestricted → standardized names) ──
FS_VOL_MAP = {
    'FS_Vol_L_Hippocampus': 'FS_L_Hippo_Vol',
    'FS_Vol_R_Hippocampus': 'FS_R_Hippo_Vol',
    'FS_Vol_L_Amygdala': 'FS_L_Amygdala_Vol',
    'FS_Vol_R_Amygdala': 'FS_R_Amygdala_Vol',
    'FS_Vol_L_Caudate': 'FS_L_Caudate_Vol',
    'FS_Vol_R_Caudate': 'FS_R_Caudate_Vol',
    'FS_Vol_L_Putamen': 'FS_L_Putamen_Vol',
    'FS_Vol_R_Putamen': 'FS_R_Putamen_Vol',
    'FS_Vol_L_Pallidum': 'FS_L_Pallidum_Vol',
    'FS_Vol_R_Pallidum': 'FS_R_Pallidum_Vol',
    'FS_Vol_L_Thalamus': 'FS_L_ThalamusProper_Vol',
    'FS_Vol_R_Thalamus': 'FS_R_ThalamusProper_Vol',
    'FS_Vol_L_Accumbens': 'FS_L_AccumbensArea_Vol',
    'FS_Vol_R_Accumbens': 'FS_R_AccumbensArea_Vol',
    'FS_Vol_L_LatVentricle': 'FS_L_LatVent_Vol',
    'FS_Vol_R_LatVentricle': 'FS_R_LatVent_Vol',
    'FS_ICV': 'FS_IntraCranial_Vol',
    'FS_WholeBrain': 'FS_BrainSeg_Vol',
    'FS_Vol_TotalGM': 'FS_Total_GM_Vol',
    'FS_Vol_WMHypo': 'FS_WM_Hypointens_Vol',
    'FS_BrainStem': 'FS_BrainStem_Vol',
}

FS_THICK_MAP = {
    'FS_Thick_L_Entorhinal': 'FS_L_Entorhinal_Thck',
    'FS_Thick_R_Entorhinal': 'FS_R_Entorhinal_Thck',
    'FS_Thick_L_Fusiform': 'FS_L_Fusiform_Thck',
    'FS_Thick_R_Fusiform': 'FS_R_Fusiform_Thck',
    'FS_Thick_L_Precuneus': 'FS_L_Precuneus_Thck',
    'FS_Thick_R_Precuneus': 'FS_R_Precuneus_Thck',
    'FS_Thick_L_SupTemporal': 'FS_L_Superiortemporal_Thck',
    'FS_Thick_R_SupTemporal': 'FS_R_Superiortemporal_Thck',
    'FS_Thick_L_InfTemporal': 'FS_L_Inferiortemporal_Thck',
    'FS_Thick_R_InfTemporal': 'FS_R_Inferiortemporal_Thck',
    'FS_Thick_L_PostCing': 'FS_L_Posteriorcingulate_Thck',
    'FS_Thick_R_PostCing': 'FS_R_Posteriorcingulate_Thck',
    'FS_Thick_L_SupFrontal': 'FS_L_Superiorfrontal_Thck',
    'FS_Thick_R_SupFrontal': 'FS_R_Superiorfrontal_Thck',
    'FS_Thick_L_SupParietal': 'FS_L_Superiorparietal_Thck',
    'FS_Thick_R_SupParietal': 'FS_R_Superiorparietal_Thck',
    'FS_Thick_L_IsthmusCing': 'FS_L_Isthmuscingulate_Thck',
    'FS_Thick_R_IsthmusCing': 'FS_R_Isthmuscingulate_Thck',
    'FS_Thick_L_MedOrbFrontal': 'FS_L_Medialorbitofrontal_Thck',
    'FS_Thick_R_MedOrbFrontal': 'FS_R_Medialorbitofrontal_Thck',
}

# NIH Toolbox columns (from md.csv)
NIH_COLS = {
    'NIH_PicSeq': 'PicSeq_Unadj',
    'NIH_CardSort': 'CardSort_Unadj',
    'NIH_Flanker': 'Flanker_Unadj',
    'NIH_ReadEng': 'ReadEng_Unadj',
    'NIH_PicVocab': 'PicVocab_Unadj',
    'NIH_ProcSpeed': 'ProcSpeed_Unadj',
    'NIH_ListSort': 'ListSort_Unadj',
    'NIH_FluidComp': 'CogFluidComp_Unadj',
    'NIH_CrystComp': 'CogCrystalComp_Unadj',
    'NIH_TotalComp': 'CogTotalComp_Unadj',
}

# NEO-FFI columns
NEO_COLS = {
    'NEO_Agreeableness': 'NEOFAC_A',
    'NEO_Openness': 'NEOFAC_O',
    'NEO_Conscientiousness': 'NEOFAC_C',
    'NEO_Neuroticism': 'NEOFAC_N',
    'NEO_Extraversion': 'NEOFAC_E',
}

# ── Load T1 MPR1 scans (primary) ──
print("Loading T1 scans...")
mpr1_path = os.path.join(T1_DIR, 'T1w_MPR1_metadata.csv')
with open(mpr1_path) as f:
    scans = list(csv.DictReader(f))
print(f"  MPR1: {len(scans)} scans")

# Load MPR2 for has_mpr2 flag + path
mpr2_by_subject = {}
mpr2_path = os.path.join(T1_DIR, 'T1w_MPR2_metadata.csv')
if os.path.exists(mpr2_path):
    with open(mpr2_path) as f:
        for r in csv.DictReader(f):
            mpr2_by_subject[r['subjectId']] = r
    print(f"  MPR2: {len(mpr2_by_subject)} subjects")

# Load T2 SPC1/SPC2 for paths
t2_spc1_by_subject = {}
t2_spc2_by_subject = {}
t2_path1 = os.path.join(T1_DIR, 'T2w_SPC1_metadata.csv')
if os.path.exists(t2_path1):
    with open(t2_path1) as f:
        for r in csv.DictReader(f):
            t2_spc1_by_subject[r['subjectId']] = r
    print(f"  T2 SPC1: {len(t2_spc1_by_subject)} subjects")
t2_path2 = os.path.join(T1_DIR, 'T2w_SPC2_metadata.csv')
if os.path.exists(t2_path2):
    with open(t2_path2) as f:
        for r in csv.DictReader(f):
            t2_spc2_by_subject[r['subjectId']] = r
    print(f"  T2 SPC2: {len(t2_spc2_by_subject)} subjects")
t2_set = set(t2_spc1_by_subject.keys()) | set(t2_spc2_by_subject.keys())
print(f"  T2 subjects: {len(t2_set)}")

# ── Load unrestricted CSV (FreeSurfer data) ──
print("\nLoading FreeSurfer data (unrestricted)...")
unrestricted_file = None
for f in os.listdir(META_DIR):
    if f.startswith('unrestricted') and f.endswith('.csv'):
        unrestricted_file = os.path.join(META_DIR, f)
        break
fs_by_subject = {}
if unrestricted_file:
    with open(unrestricted_file) as f:
        for row in csv.DictReader(f):
            fs_by_subject[row['Subject']] = row
    print(f"  Unrestricted: {len(fs_by_subject)} subjects, file: {os.path.basename(unrestricted_file)}")
else:
    print("  WARNING: unrestricted CSV not found!")

# ── Load md.csv (cognitive + scanner) ──
print("Loading cognitive/scanner data (md.csv)...")
md_path = os.path.join(META_DIR, 'md.csv')
md_by_subject = {}
if os.path.exists(md_path):
    with open(md_path) as f:
        for row in csv.DictReader(f):
            md_by_subject[row['Subject']] = row
    print(f"  md.csv: {len(md_by_subject)} subjects")
else:
    print("  WARNING: md.csv not found!")

# ── Output fields ──
output_fields = [
    'neuroqa_id', 'hcpya_subject_id', 'session_name',
    'T1w_image_path', 'T1w_MPR2_image_path',
    'T2w_SPC1_image_path', 'T2w_SPC2_image_path',
    'has_mpr2', 'has_t2',
    # Demographics
    'age', 'sex',
    # Scanner
    'scanner_id', 'magnetic_field_strength',
    # Diagnosis (all healthy — cognitive group for stratification)
    'DX', 'cognitive_group',
    # MMSE
    'MMSE',
    # NIH Toolbox scores
    'NIH_PicSeq', 'NIH_CardSort', 'NIH_Flanker', 'NIH_ReadEng',
    'NIH_PicVocab', 'NIH_ProcSpeed', 'NIH_ListSort',
    'NIH_FluidComp', 'NIH_CrystComp', 'NIH_TotalComp',
    # NEO-FFI personality
    'NEO_Agreeableness', 'NEO_Openness', 'NEO_Conscientiousness',
    'NEO_Neuroticism', 'NEO_Extraversion',
    # FreeSurfer Volumes
    'FS_Vol_L_Hippocampus', 'FS_Vol_R_Hippocampus',
    'FS_Vol_L_Amygdala', 'FS_Vol_R_Amygdala',
    'FS_Vol_L_Caudate', 'FS_Vol_R_Caudate',
    'FS_Vol_L_Putamen', 'FS_Vol_R_Putamen',
    'FS_Vol_L_Pallidum', 'FS_Vol_R_Pallidum',
    'FS_Vol_L_Thalamus', 'FS_Vol_R_Thalamus',
    'FS_Vol_L_Accumbens', 'FS_Vol_R_Accumbens',
    'FS_Vol_L_LatVentricle', 'FS_Vol_R_LatVentricle',
    'FS_Ventricles', 'FS_ICV', 'FS_WholeBrain', 'FS_Vol_TotalGM',
    'FS_Vol_WMHypo', 'FS_BrainStem',
    # FreeSurfer Cortical Thickness
    'FS_Thick_L_Entorhinal', 'FS_Thick_R_Entorhinal',
    'FS_Thick_L_Fusiform', 'FS_Thick_R_Fusiform',
    'FS_Thick_L_Precuneus', 'FS_Thick_R_Precuneus',
    'FS_Thick_L_SupTemporal', 'FS_Thick_R_SupTemporal',
    'FS_Thick_L_InfTemporal', 'FS_Thick_R_InfTemporal',
    'FS_Thick_L_PostCing', 'FS_Thick_R_PostCing',
    'FS_Thick_L_SupFrontal', 'FS_Thick_R_SupFrontal',
    'FS_Thick_L_SupParietal', 'FS_Thick_R_SupParietal',
    'FS_Thick_L_IsthmusCing', 'FS_Thick_R_IsthmusCing',
    'FS_Thick_L_MedOrbFrontal', 'FS_Thick_R_MedOrbFrontal',
]

# ── Build output ──
print("\nBuilding merged dataset...")
rows_out = []
match_stats = Counter()

for i, r in enumerate(scans, 1):
    sid = r['subjectId']

    out = {
        'neuroqa_id': f'HCPYA-{i:05d}',
        'hcpya_subject_id': sid,
        'session_name': r['sessionName'],
        'T1w_image_path': r.get('MNI_Z_Cropped', ''),
        'T1w_MPR2_image_path': mpr2_by_subject[sid].get('MNI_Z_Cropped', '') if sid in mpr2_by_subject else '',
        'T2w_SPC1_image_path': t2_spc1_by_subject[sid].get('MNI_Z_Cropped', '') if sid in t2_spc1_by_subject else '',
        'T2w_SPC2_image_path': t2_spc2_by_subject[sid].get('MNI_Z_Cropped', '') if sid in t2_spc2_by_subject else '',
        'has_mpr2': 'Yes' if sid in mpr2_by_subject else 'No',
        'has_t2': 'Yes' if sid in t2_set else 'No',
        'age': r.get('age', ''),
        'sex': sex_map.get(str(r.get('sex', '')).strip(), r.get('sex', '')),
        'DX': 'Healthy',
    }

    # ── FreeSurfer data (from unrestricted CSV) ──
    fs_rec = fs_by_subject.get(sid)
    if fs_rec:
        match_stats['freesurfer'] += 1
        # Volumes
        for out_col, src_col in FS_VOL_MAP.items():
            val = fs_rec.get(src_col, '')
            if val and val.strip():
                out[out_col] = val.strip()
        # Compute total ventricles
        lv = safe_float(out.get('FS_Vol_L_LatVentricle'))
        rv = safe_float(out.get('FS_Vol_R_LatVentricle'))
        if lv is not None and rv is not None:
            out['FS_Ventricles'] = str(lv + rv)
        # Thickness
        for out_col, src_col in FS_THICK_MAP.items():
            val = fs_rec.get(src_col, '')
            if val and val.strip():
                out[out_col] = val.strip()

    # ── Cognitive / scanner (from md.csv) ──
    md_rec = md_by_subject.get(sid)
    if md_rec:
        match_stats['md_csv'] += 1
        # NIH Toolbox
        for out_col, src_col in NIH_COLS.items():
            val = md_rec.get(src_col, '')
            if val and val.strip():
                out[out_col] = val.strip()
        # MMSE
        mmse = md_rec.get('MMSE_Score', '')
        if mmse and mmse.strip():
            out['MMSE'] = mmse.strip()
        # NEO-FFI
        for out_col, src_col in NEO_COLS.items():
            val = md_rec.get(src_col, '')
            if val and val.strip():
                out[out_col] = val.strip()
        # Scanner
        out['scanner_id'] = md_rec.get('MRsession_Scanner_3T', '')
        out['magnetic_field_strength'] = '3T'

        # Cognitive group from NIH_TotalComp
        # NOTE: HCP-YA subjects are high-performing (mean=121.8, sd=14.6).
        # Standard thresholds (85/115) give 65% Above, 35% Average, 0% Below.
        # We use HCP-YA-adapted thresholds for balanced stratification.
        total_comp = safe_float(out.get('NIH_TotalComp'))
        if total_comp is not None:
            if total_comp >= 130:
                out['cognitive_group'] = 'Above'
            elif total_comp >= 110:
                out['cognitive_group'] = 'Average'
            else:
                out['cognitive_group'] = 'Below'

    # Fill missing with empty
    for f in output_fields:
        if f not in out:
            out[f] = ''
    rows_out.append(out)

# ── Write ──
os.makedirs(os.path.dirname(OUTPUT_CSV) or '.', exist_ok=True)
with open(OUTPUT_CSV, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=output_fields)
    writer.writeheader()
    writer.writerows(rows_out)

# ── Stats ──
unique_subs = set(r['hcpya_subject_id'] for r in rows_out)
print(f"\n{'='*60}")
print(f"HCP-YA NeuroQA Merged CSV")
print(f"{'='*60}")
print(f"Total rows:      {len(rows_out)}")
print(f"Unique subjects: {len(unique_subs)}")
print(f"Columns:         {len(output_fields)}")

print(f"\nCognitive group distribution:")
cg = Counter(r['cognitive_group'] for r in rows_out if r['cognitive_group'])
for g, c in cg.most_common():
    print(f"  {g}: {c} ({100*c/len(rows_out):.1f}%)")

print(f"\nSex distribution:")
sx = Counter(r['sex'] for r in rows_out if r['sex'])
for s, c in sx.most_common():
    print(f"  {s}: {c} ({100*c/len(rows_out):.1f}%)")

print(f"\nAge distribution:")
age_c = Counter(r['age'] for r in rows_out if r['age'])
for a, c in age_c.most_common():
    print(f"  {a}: {c} ({100*c/len(rows_out):.1f}%)")

print(f"\nMatch rates:")
for src, cnt in sorted(match_stats.items(), key=lambda x: -x[1]):
    print(f"  {src}: {cnt}/{len(rows_out)} ({100*cnt/len(rows_out):.1f}%)")

print(f"\nFill rates (columns with <100%):")
for col in output_fields:
    filled = sum(1 for r in rows_out if r.get(col, '').strip())
    pct = 100 * filled / len(rows_out)
    if pct < 100:
        print(f"  {col}: {filled} ({pct:.1f}%)")

print(f"\nSaved: {OUTPUT_CSV}")
