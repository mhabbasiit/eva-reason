# Reproducing EVA-Reason

All commands run from the repository root. There are two ways to check the work:

| Option | What it shows | Needs | Time |
|---|---|---|---|
| [1. Full pipeline](#option-1-full-pipeline) | rebuild the benchmark, training data and models from the raw MRI data | approved access to HCP, ABCD and ADNI; GPU; API access for the teacher and judge | days |
| [2. Statistical verification](#option-2-statistical-verification) | the paper's accuracies and count-based tests, recomputed from released counts | Python 3 only | seconds |

**What is released:** code, configs, the MRI preprocessing scripts and aggregate correctness counts
(`scores_aggregate/`).

**What is not released:** the MRI images and cohort tables, and everything derived from them at the
subject level (our item list and split, MRI panels, measurements, trajectories, training corpora,
predictions, item-level scores), the trained adapters and the NeuroQA questions and answers. The data-use agreements of HCP, ABCD and
ADNI do not allow us to redistribute the data. Users with access can download it from the providers
(step 2).

Each reported model has a recorded configuration (base model, LoRA, optimizer, seed, data hash,
selected step, adapter hash). Step 8 writes the checkpoint to `data/v2/checkpoints/<run>/best`.

| Run | Model in the paper | Config |
|---|---|---|
| `eva-reason-abl-raw` | EVA-Reason (Qwen2.5-VL-3B) | `configs/eva_reason.json` |
| `eva-rev-direct-sft` | Direct-SFT | `configs/direct_sft.json` |
| `eva-rev-required-sft` | Static Relevant-Evidence | `configs/static_relevant_evidence.json` |
| `eva-rev-exhaustive-sft` | Full-Evidence | `configs/full_evidence.json` |
| `eva-rev-oneshot-sp-sft` | One-Shot Selector | `configs/oneshot_selector.json` |
| `eva-rev-recipe1-teacher` | EVA-Reason, teacher-only training data | `configs/teacher_only.json` |
| `eva-q3-eva-reason` | EVA-Reason (Qwen3-VL-4B) | `configs/qwen3vl4b_eva_reason.json` |
| `eva-q3-direct-sft` | Direct-SFT (Qwen3-VL-4B) | `configs/qwen3vl4b_direct_sft.json` |
| `eva-q3-required-sft` | Static Relevant-Evidence (Qwen3-VL-4B) | `configs/qwen3vl4b_static_relevant_evidence.json` |

## Option 1: Full pipeline

If you have access to the datasets, these steps rebuild everything. The question templates, code
and procedure are the same as ours. The subject-level split cannot be shared, so the subjects in
each split, and some of the items, will differ from ours. Numbers from a rebuild are comparable to
the paper, not identical (see [What cannot be repeated exactly](#what-cannot-be-repeated-exactly)).

### 1. Requirements and install

- Linux, Python 3.10, one GPU with 40 GB or more for training (tested on NVIDIA L40S, CUDA 13.0).
- Approved access to ConnectomeDB (HCP-YA open access and HCP Restricted Data), the NIMH Data
  Archive (HCP-Aging, HCP-Development, ABCD) and LONI IDA (ADNI).
- `apptainer` (or `singularity`) and `dcm2niix`.
- For the training data (step 7) and the frontier-model evaluations (step 9) only: API access, set
  up as in [API access](#api-access) below.

#### API access

Use your own accounts. Nothing in the repository holds a key. Calls go through
`src/naturalqa/h1_models.py` (text) and `src/naturalqa/image_transport.py` (text with MRI panels).
There are two routes:

| Route | Models | Used in | What you set |
|---|---|---|---|
| Google Cloud Vertex AI | Claude Sonnet 4.6 (teacher), Gemini 2.5 Pro (judge), Gemini 2.5 Flash, Llama-4 Maverick | step 7 (all API rows), step 9 | `GCP_PROJECT` and a logged-in `gcloud` |
| OpenAI-compatible gateway | Claude Sonnet 5, Claude Opus 5, GPT-5.5, GPT-4o | step 9 only | `LLM_GATEWAY_URL` and the key file below |

Vertex AI:

    gcloud auth login                       # your Google account
    export GCP_PROJECT=<your-project-id>    # Vertex AI enabled; Claude Sonnet 4.6 and Llama-4 enabled in Model Garden

The code gets a token with `gcloud auth print-access-token`. It uses `~/google-cloud-sdk/bin/gcloud`
if that file exists, otherwise `gcloud` on `PATH`. Regions are fixed in `REGISTRY` in `h1_models.py`:
`us-east5` for Claude Sonnet 4.6 and Llama-4, `us-central1` for Gemini.

Gateway (any service with an OpenAI-style `/v1/chat/completions` endpoint and these model names):

    export LLM_GATEWAY_URL=https://<your-gateway>      # without /v1
    mkdir -p ~/.config/llm-gateway
    echo "LLM_GATEWAY_KEY=<your-key>" > ~/.config/llm-gateway/credentials.env
    chmod 600 ~/.config/llm-gateway/credentials.env

The key is read only from `~/.config/llm-gateway/credentials.env`, from the line
`LLM_GATEWAY_KEY=...`, and sent as `Authorization: Bearer <key>`. It is not read from an
environment variable. If your provider uses other model names, change `model_id` in `REGISTRY`.

`v2.teacher.generate`, `v2.judge.evaluate`, `v2.pilot2.pairs`, `v2.dagger.label` and
`v2.dagger.label_gemini` make no network calls without `--live`. Use this to test the setup first.
`v2.eval.usability`, `v2.eval.frontier_baseline` and `v2.eval.tool_off` always call the API.

Commands are for bash. Folders used below (any location works):

    export DATA=$HOME/eva_data      # your downloads
    export WORK=$HOME/eva_work      # preprocessing outputs and cohort tables

Install:

    # main environment
    python3.10 -m venv venv && . venv/bin/activate
    pip install -r requirements.txt            # torch 2.13.0, transformers 4.51.3, peft 0.15.2
    deactivate

    # normative-model environment
    python3.10 -m venv venv-norm && venv-norm/bin/pip install -r requirements-normative.txt

    # MRI preprocessing environment and skull-stripping container
    python3.10 -m venv venv-mri && venv-mri/bin/pip install numpy nibabel SimpleITK templateflow pandas tqdm matplotlib
    apptainer pull $WORK/synthstrip_1.6.sif docker://freesurfer/synthstrip:1.6

    # public normative model (PCNtoolkit braincharts)
    mkdir -p data/external
    curl -L -o data/external/lifespan_57K_82sites.zip https://github.com/predictive-clinical-neuroscience/braincharts/raw/master/models/lifespan_57K_82sites.zip
    curl -L -o data/external/site_ids_ct_82sites.txt https://raw.githubusercontent.com/predictive-clinical-neuroscience/braincharts/master/docs/site_ids_ct_82sites.txt
    sha256sum data/external/*
    # 60457279debb787ea2ce4175191bd2ac16214e84bd260c7dab3d8bf2f1095cc4  lifespan_57K_82sites.zip
    # 854132b6c44adec3cab6d371179c3a9336800fa257e615907c95c49643d6005c  site_ids_ct_82sites.txt

The Qwen3-VL-4B rows use a second main environment with transformers 4.57.6, peft 0.17.1 and
torchvision 0.28.0 (same torch). Base models are downloaded automatically at these revisions:

| Model | Revision |
|---|---|
| Qwen/Qwen2.5-VL-3B-Instruct | 66285546d2b821cf421d4f5eb2576359d3770cd3 |
| Qwen/Qwen3-VL-4B-Instruct | ebb281ec70b05090aa6165b016eac8ec08e71b17 |

Seed 20260914 for all runs; greedy decoding at evaluation.

### 2. Download the data

Put each cohort in its own folder as shown. File and package names are the ones on the provider
sites; the versions are the ones we used.

#### HCP-YA (Human Connectome Project, Young Adult, S1200 release) — ConnectomeDB

1. Images: for every subject with 3T structural scans (1,113 used), the package
   **3T Structural Unprocessed** (`<subject>_3T_Structural_unproc.zip`). Unzip all into
   `$DATA/HCP-YA/images/`, which gives `images/<subject>/unprocessed/3T/T1w_MPR1/<subject>_3T_T1w_MPR1.nii.gz`.
2. Open-access behavioral data, all subjects and all columns (one CSV). Save it twice:
   `$DATA/HCP-YA/tables/unrestricted_hcpya.csv` and `$DATA/HCP-YA/tables/md.csv`.
3. Restricted data (after the HCP Restricted Data Use Terms are approved): the restricted CSV
   with `Subject` and `Age_in_Yrs`, saved as `$DATA/HCP-YA/restricted.csv`.

#### HCP-Aging — NIMH Data Archive, collection 2847, HCP-Aging Release 2.0

1. Images: **Preprocessed Image Data / Structural MRI / Structural Preprocessed Recommended**
   (data structure `fmriresults01`, 725 subjects). Download to
   `$DATA/HCP-Aging/fmriresults01/<subject>_V1_MR/` (contains `T1w/T1w_acpc_dc_restore.nii.gz`
   and the FreeSurfer `stats/`).
2. Behavioral data, these NDA tables into `$DATA/HCP-Aging/tables/`: `ndar_subject01.txt`,
   `cogcomp01.txt`, `moca01.txt`, `nffi01.txt`, `dccs01.txt`, `flanker01.txt`, `lswmt01.txt`,
   `orrt01.txt`, `pcps01.txt`, `psm01.txt`, `tpvt01.txt`.

#### HCP-Development — NIMH Data Archive, collection 2846, HCP-Development Release 2.0

Same as HCP-Aging (652 subjects), into `$DATA/HCP-Development/fmriresults01/` and
`$DATA/HCP-Development/tables/`, with `cbcl01.txt` and `mmse01.txt` in place of `moca01.txt`.

#### ABCD — NIMH Data Archive, collection 2573

1. Images: **Release 5.0 Minimally Processed Data, Recommended T1w (June 2023)**
   (`*_ABCD-MPROC-T1_*.tgz`, baseline, 2-year and 4-year follow-up). Unpack all archives into
   `$DATA/ABCD/images/` (gives `sub-<id>/ses-<event>/anat/*_run-01_T1w.nii`), then compress the
   images: `find $DATA/ABCD/images -name "*_T1w.nii" -exec gzip {} +`
2. Tabulated data, **Release 4.0**, these tables into `$DATA/ABCD/tables/`: `abcd_lt01.txt`,
   `pdem02.txt`, `abcd_smrip10201.txt`, `abcd_ant01.txt`, `abcd_cbcls01.txt`, `abcd_mri01.txt`,
   `abcd_tbss01.txt`.

#### ADNI — LONI Image and Data Archive

1. Images: Advanced Image Search, project ADNI, modality MRI, image type **Original**, all 3D
   T1-weighted series (descriptions MPRAGE, MP-RAGE, IR-SPGR, IR-FSPGR and their accelerated
   variants). Download as DICOM into `$DATA/ADNI/dicom/` (LONI layout
   `ADNI/<subject>/<sequence>/<date-time>/<image id>/`) and save the search result CSV as
   `$DATA/ADNI/tables/t1_images.csv`. We used the search of 21 May 2025.
2. Study data into `$DATA/ADNI/tables/`: `ADNIMERGE`, `UCSDVOL`, `UCSFSNTVOL`, `BSI`,
   `UCD_ADNI1_WMH`, `UCSFFSX7`, `UCSFFSX6`, `UCSFFSX51`, `UCSFFSX_11_02_15`, `PTDEMOG`, `MRIQC`.
   We used the versions of 02 Apr 2025 (PTDEMOG and MRIQC: 17 Jun 2025). The scripts expect the
   date in the file name, so name the files `ADNIMERGE_02Apr2025.csv`, `UCSDVOL_02Apr2025.csv`,
   `UCSFSNTVOL_02Apr2025.csv`, `BSI_02Apr2025.csv`, `UCD_ADNI1_WMH_02Apr2025.csv`,
   `PTDEMOG_17Jun2025.csv`, `MRIQC_17Jun2025.csv` (the UCSFFSX files keep their names). A newer
   download contains more visits, so a few values can differ from ours.

### 3. Preprocess the MRI

All T1 images go through the same steps: skull stripping (SynthStrip), rigid then affine
registration to MNI152NLin2009cAsym at 1 mm (SimpleITK), then N4 bias correction, masked z-score
and cropping. Registration samples voxels at random, so outputs differ slightly from run to run.

ADNI only, convert DICOM to NIfTI first:

    cd $DATA/ADNI/dicom/ADNI
    for d in */*/*/*/; do                       # <subject>/<sequence>/<date-time>/<image id>/
      s=$(echo $d | cut -d/ -f1); t=$(echo $d | cut -d/ -f3); i=$(echo $d | cut -d/ -f4)
      mkdir -p $DATA/ADNI/nifti/$s/$t && dcm2niix -z y -f ${i}_T1w -o $DATA/ADNI/nifti/$s/$t $d
    done
    cd -

Then for each cohort:

    export SYNTHSTRIP_SIF=$WORK/synthstrip_1.6.sif SMRI_WORKERS=8
    run_mri () {     # cohort, input folder
      export SMRI_COHORT=$1 SMRI_INPUT_DIR=$2 SMRI_OUTPUT_DIR=$WORK/mri/$1
      (cd preprocessing && ../venv-mri/bin/python skullstrip.py && ../venv-mri/bin/python reg.py \
        && ../venv-mri/bin/python postprocess_mni_mask_zscore_crop.py)
    }
    run_mri HCP-YA          $DATA/HCP-YA/images
    run_mri HCP-Aging       $DATA/HCP-Aging/fmriresults01
    run_mri HCP-Development $DATA/HCP-Development/fmriresults01
    run_mri ABCD            $DATA/ABCD/images
    run_mri ADNI            $DATA/ADNI/nifti

Output: `$WORK/mri/<cohort>/registration/.../T1w_mni_zscore_fixed_cropped.nii.gz` and
`*_mni_warped.nii.gz` for every scan; `$WORK/mri/<cohort>/skullstrip/qc_summary.csv` lists any
failed scan.

ADNI keeps one scan per session, the one with the best SynthSeg quality score. To use the same
rule, run FreeSurfer 7.4 `mri_synthseg --i <scan folder>/*_T1w_mni_warped.nii.gz --o <scan folder>/synthseg.nii.gz --qc <scan folder>/synthseg_qc.csv`
on each ADNI scan. Without it, the first scan of each session is kept.

### 4. Build the cohort tables

Scan index of each cohort (subject, session, image path, age, sex):

    I=$WORK/index; P="venv/bin/python preprocessing/make_t1_index.py"
    $P --cohort HCP-YA          --registration $WORK/mri/HCP-YA/registration          --provider $DATA/HCP-YA/tables/md.csv                        --out $I/HCP-YA
    $P --cohort HCP-Aging       --registration $WORK/mri/HCP-Aging/registration       --provider $DATA/HCP-Aging/tables/ndar_subject01.txt         --out $I/HCP-Aging
    $P --cohort HCP-Development --registration $WORK/mri/HCP-Development/registration --provider $DATA/HCP-Development/tables/ndar_subject01.txt   --out $I/HCP-Development
    $P --cohort ABCD            --registration $WORK/mri/ABCD/registration            --provider $DATA/ABCD/tables/pdem02.txt                      --out $I/ABCD
    $P --cohort ADNI            --registration $WORK/mri/ADNI/registration            --provider $DATA/ADNI/tables/t1_images.csv $DATA/ADNI/tables/MRIQC_17Jun2025.csv $DATA/ADNI/tables/PTDEMOG_17Jun2025.csv --out $I/ADNI

Cohort tables:

    M=$WORK/meta; mkdir -p $M; cd neuroqa
    ../venv/bin/python 01_build_hcpya_metadata.py    --t1meta $I/HCP-YA --metadata $DATA/HCP-YA/tables --output $M/hcpya_neuroqa_merged.csv
    ../venv/bin/python 01_build_hcpaging_metadata.py --t1meta $I/HCP-Aging --metadata $DATA/HCP-Aging/tables --fsraw $DATA/HCP-Aging/fmriresults01 --output $M/hcpaging_neuroqa_merged.csv
    ../venv/bin/python 01_build_hcpdev_metadata.py   --t1meta $I/HCP-Development --metadata $DATA/HCP-Development/tables --fsraw $DATA/HCP-Development/fmriresults01 --output $M/hcpdev_neuroqa_merged.csv
    ../venv/bin/python 01_build_abcd_metadata.py     --t1meta $I/ABCD/ABCD_T1_metadata.csv --behavdata $DATA/ABCD/tables --output $M/abcd_neuroqa_merged.csv
    ../venv/bin/python 01_build_adni_metadata.py     --input $I/ADNI/ADNI_T1_metadata.csv --ptdemog $DATA/ADNI/tables/PTDEMOG_17Jun2025.csv --extracted $DATA/ADNI/tables --output $M/adni_neuroqa_merged.csv
    ../venv/bin/python adni_add_freesurfer.py        --merged $M/adni_neuroqa_merged.csv --extracted $DATA/ADNI/tables
    cd ..

Output: five `*_neuroqa_merged.csv` files in `$WORK/meta` (one row per scan; we had 1,113
HCP-YA, 725 HCP-Aging, 652 HCP-Development, 20,988 ABCD and 10,170 ADNI rows).

### 5. Generate the NeuroQA questions and the split

The NeuroQA question generators and templates are not part of this repository. Get them from the
NeuroQA authors and pass their folder (with `02_generate_*_qa.py`, `wording_fixes.py`,
`skip_templates.py`, `cleanup_benchmark.py` and `templates.json`) as `--neuroqa`:

    PYTHONPATH=src venv/bin/python scripts/prepare_inputs.py --metadata $WORK/meta --neuroqa <NeuroQA folder> \
        --hcpya-restricted $DATA/HCP-YA/restricted.csv --abcd-lt01 $DATA/ABCD/tables/abcd_lt01.txt

This runs the question generators and the cleanup, assigns every subject to one split (70/10/10/10 train / val /
test_public / test_private per cohort, seed 42) and places all inputs under `data/`. It ends
with `<n>/<n> questions match a row of your tables`.

### 6. Build the items, measurements, normative scores and panels

    export PYTHONPATH=src
    venv/bin/python -m v2.data.build_items
    HCP_AGING_FS_DIR=$DATA/HCP-Aging/fmriresults01 HCP_DEVELOPMENT_FS_DIR=$DATA/HCP-Development/fmriresults01 \
        venv/bin/python -m v2.data.integrity --fix
    venv/bin/python -m v2.data.age_text --apply
    N="venv-norm/bin/python src/normative/run_pcntoolkit.py --work $WORK/pcn"
    $N --cohorts ABCD   --tag abcd_exact        --idps atoms --no-site ABCD
    $N --cohorts ADNI   --tag adni_base         --idps atoms
    $N --cohorts ADNI   --tag adni_base_distr   --idps distractors
    $N --cohorts HCP-YA --tag hcpya_exact
    $N --cohorts HCP-YA --tag hcpya_exact_distr --idps distractors
    venv-norm/bin/python -m v2.normative.precompute

Item selection. The paper kept the items that passed an audit by an LLM judge. Either run that
audit (API, step 7 row 1), or keep all built items:

    venv/bin/python scripts/select_items.py --all

Then render the panels and freeze:

    venv/bin/python scripts/render_panels.py
    venv/bin/python -m v2.data.freeze_keep --freeze

Output: `manifests/v2/eva_reason_v2_keep_frozen.json` (prints the number of items per split and
level and `FROZEN`), panels in `data/v2/panels/`, z-scores in `data/v2/normative/`.

### 7. Training data

Steps 7–9 run in the main environment: `. venv/bin/activate && export PYTHONPATH=src`.
Run in this order (API steps use Vertex AI, see [API access](#api-access)):

| # | Step | Command | Output |
|---|---|---|---|
| 1 | Item audit by the judge (API, optional, replaces `select_items.py`) | `python -m v2.eval.usability --all`; `python -m v2.eval.location_check`; `python -m v2.data.reasoning_depth`; `python -m v2.data.final_pass`; then step 6 from `render_panels.py` | `data/v2/items/manifests/keep_proposed.json` |
| 2 | Teacher trajectories (API) | `python -m v2.teacher.generate --tag train_full --k 3 --live --yes` | `data/v2/trajectories/teacher_train_full.jsonl` |
| 3 | Judge selection (API) | `python -m v2.judge.evaluate --tag train_full --live --yes`; `python -m v2.sft.salvage --tag train_full` | `data/v2/sft/sft_candidates_train_full.jsonl` |
| 4 | Initial student | `python -m v2.sft.train --data data/v2/sft/sft_candidates_train_full_cached.jsonl --tag v1` | `data/v2/checkpoints/eva-reason-sft-v1` |
| 5 | Student-state round 1 (API) | `python -m v2.dagger.rollout --n 800`; `python -m v2.dagger.select_states_v4`; `python -m v2.dagger.label --live --yes`; `python -m v2.dagger.label_gemini`; `python -m v2.dagger.arbitrate`; `python -m v2.dagger.build_dataset`; `python -m v2.dagger.train --arm B` | `results/v2/dagger_labels.jsonl` |
| 6 | Student-state round 2 (API) | `python -m v2.dagger.rollout2`; `python -m v2.dagger.select_states2`; `python -m v2.dagger.label --states results/v2/dagger2_states.json --out results/v2/dagger2_labels.jsonl` | `results/v2/dagger2_labels.jsonl` |
| 7 | NONE-answer repair (API) | `python -m v2.teacher.generate --tag none_repair --none-repair-instruction --fresh --live --yes` | `data/v2/sft/sft_patch_none_repair*.jsonl` |
| 8 | Reach-sufficiency pairs | `python -m v2.pilot2.pairs --live --yes` | `results/v2/pilot2_pairs.jsonl` |
| 9 | Training corpus | `python -m v2.paper.ablation_data --which raw` | `data/v2/ablation/raw.jsonl` |

Control corpora: `python -m v2.paper.rev_data`, `python -m v2.paper.rev_required build`,
`python -m v2.paper.oneshot build`.

### 8. Train

Each run trains for two epochs, keeps the checkpoint with the best score on a 5% item-disjoint
monitor slice of TRAIN, and never reads VAL or test_public.

    python -m v2.train --arm ABL_RAW --device cuda:0 --eval-every 200        # EVA-Reason
    python -m v2.paper.rev_train --arm direct          --device cuda:0
    python -m v2.paper.rev_train --arm required        --device cuda:0
    python -m v2.paper.rev_train --arm exhaustive      --device cuda:0
    python -m v2.paper.rev_train --arm recipe1_teacher --device cuda:0       # teacher-only
    python -m v2.paper.rev_train --arm holdout_cohort  --device cuda:0       # cohort holdout (no ABCD)
    python -m v2.paper.oneshot train --device cuda:0                         # then: monitor, finalize, lock
    python -m v2.paper.rev_qwen3 train --arm eva --device cuda:0             # also direct, required

Checkpoints are written to `data/v2/checkpoints/<run>/best`.

### 9. Evaluate

Every command takes `--split val` or `--split test_public`, and `--shard i/n` followed by
`--merge` for several GPUs. Use `--adapter` with your checkpoint from step 8.

    # EVA-Reason, Tool-ON
    python -m v2.eval.frontier_baseline --model qwen_abl_raw --adapter <checkpoint> --split test_public --router --device cuda:0
    # matched controls and evidence interventions
    python -m v2.paper.rev_eval --mode direct     --tag qwen_rev_direct       --adapter <checkpoint>
    python -m v2.paper.rev_eval --mode direct     --tag qwen_rev_direct_blank --adapter <checkpoint> --blank-image
    python -m v2.paper.rev_eval --mode required   --tag qwen_rev_required     --adapter <checkpoint>
    python -m v2.paper.rev_eval --mode exhaustive --tag qwen_rev_exh          --adapter <checkpoint>
    python -m v2.paper.rev_eval --mode noimg      --tag qwen_abl_raw_noimg
    python -m v2.paper.rev_eval --mode shuffle    --tag qwen_abl_raw_shuffle
    python -m v2.paper.rev_eval --mode toolon     --tag qwen_rev_recipe1      --adapter <checkpoint>
    python -m v2.paper.rev_eval --mode toolon     --tag qwen_rev_holdout_cohort --adapter <checkpoint>
    # One-Shot Selector
    python -m v2.paper.oneshot select --split test_public --device cuda:0
    python -m v2.paper.oneshot answer --split test_public --device cuda:0
    # open-loop acquisition
    python -m v2.paper.rev_openloop --device cuda:0
    # Qwen3-VL-4B (second environment)
    python -m v2.paper.rev_qwen3 eval --arm eva --split test_public --device cuda:0      # also --arm direct, --arm required
    # frontier models (API; Tool-ON and Tool-OFF)
    python -m v2.eval.frontier_baseline --model gpt55 --split test_public --router
    python -m v2.eval.tool_off --model gpt55 --split test_public
    # follow-up evaluations
    python -m v2.paper.unseen_forms run --split test_public
    python -m v2.paper.option_order run --model eva
    python -m v2.paper.local_timing run --method eva

Predictions go to `results/v2/baselines/<tag>_<split>_predictions.jsonl`. Then build the tables:

    python scripts/reproduce_tables.py

It runs the report scripts and compares each table with the paper's (`scripts/expected/`); on a
rebuilt dataset the values differ, and the differences are listed.

## Option 2: Statistical verification

`scores_aggregate/` holds counts only: no item or subject ids, questions, answers, measurements or
paths. `counts.csv` gives, per table, subset and model, the number of scored items and the number
correct. `pairs.csv` gives, per subset and model pair, how many items both models got right, only
A, only B, or neither. Subsets are cohort, level, question family, unseen form and option-order form.

    cd scores_aggregate && sha256sum -c SHA256SUMS && cd ..
    python3 scripts/reproduce_tables.py --data scores_aggregate/

Standard library only, a few seconds. It recomputes every count-based value of the 14 result
reports and compares it with `scripts/expected/scores/`. It ends with
`14/14 reports match on every count-based value` (3,145 values), followed by the list of values it
cannot check.

| Verified from the released counts | Not verifiable here (needs item- and subject-level data, not released) |
|---|---|
| n, correct, accuracy (strict and option-prefix), paired differences, discordant counts, exact McNemar p, Holm over McNemar p (main comparison) | item-bootstrap CIs, subject-cluster CIs, subject sign-flip p, Holm over sign-flip p (teacher-only, One-Shot, Qwen3, option order), subject counts |

Also not covered (they need item content, trajectories or run logs): None-gold and No-abnormality
L3 cells, majority baselines and the option-prior audit, answer rate, tool calls, reach-sufficiency,
timing and tokens, adaptive acquisition statistics, the fine-tuned visual probe.

The code of every statistic is in `scripts/score_tables.py`. After a rebuild (Option 1), the
tables, including the bootstrap and subject-level statistics, are recomputed from your own outputs
by `python scripts/reproduce_tables.py` (step 9).

Scoring and statistics:

- Canonical strict exact match: prediction and options are lower-cased, a leading option letter is
  removed, punctuation and whitespace are normalised; correct only if the result equals the gold option.
- Option-prefix scoring: an answer that begins with exactly one option verbatim is graded as that option.
- Paired difference: accuracy of A minus accuracy of B on the items both models answered, in points.
- Exact two-sided McNemar test on the discordant counts.
- Item bootstrap: 4,000 resamples of items, `random.Random(0)`, percentile 95% CI.
- Subject-cluster bootstrap: 4,000 resamples of subjects with replacement, `random.Random(0)`,
  percentile 95% CI of the difference over all items of the sampled subjects.
- Subject sign-flip test: per-subject summed differences; two-sided; exact enumeration for at most
  16 non-zero subjects, otherwise 20,000 random sign flips with `random.Random(0)`, p = (count + 1) / 20,001.
- Holm: step-down adjustment within each family below, separately for each row (Overall, L3, each
  family of L3):

  | Report | Holm family | p adjusted |
  |---|---|---|
  | Main comparison | EVA-Reason vs each of the nine Tool-ON models | exact McNemar p |
  | Subject-cluster tests | the same nine contrasts | subject sign-flip p |
  | One-Shot Selector | EVA-Reason − One-Shot, Teacher-only − One-Shot | subject sign-flip p |
  | Teacher-only | Teacher-only − EVA-Reason, Teacher-only − One-Shot | subject sign-flip p |
  | Qwen3-VL-4B | EVA vs Direct-SFT, EVA vs Static | subject sign-flip p |
  | Option order | EVA − Static (perturbed), EVA perturbed − original, Static perturbed − original | subject sign-flip p |

  With two contrasts, the larger p is unchanged by Holm. For example, EVA-Reason − One-Shot on L3
  has sign-flip p = 0.147 and Holm p = 0.147, and Teacher-only − One-Shot has 0.014 → 0.028.

## What cannot be repeated exactly

| Step | Why | Closest alternative |
|---|---|---|
| The paper's items, split and item selection | they are subject-level and restricted; the split code of the benchmark was not kept | new split (step 5), all items or the judge audit (step 6); the paper's count-based numbers are checked in Option 2 |
| NeuroQA question generation | the generators are later reconstructions of the ones that built the benchmark; on our tables they give the same templates but not exactly the same questions | the NeuroQA generators (step 5) |
| MRI preprocessing | random sampling in registration; the 2025 pipeline version is not preserved. For HCP and ABCD the panels are drawn from the MNI-registered T1, which gives the same panels as ours for the same registration | `preprocessing/` |
| ADNI scan choice | uses a SynthSeg quality score (FreeSurfer) and a list of excluded low-quality scans that names subjects and is not released | run SynthSeg as in step 3; no exclusion list |
| ADNI and ABCD tables | provider tables are updated over time | use the versions named in step 2 where available |
| Teacher, judge and audit steps | API models are not deterministic | same prompts and code; a rebuilt corpus differs |
| NONE-answer repair (step 7 row 7) | its acceptance filter was applied once and not kept as a script | none |
| Intermediate students (step 7 rows 4–5) and the cohort-holdout adapter | not released | retrain with steps 7–8 |
| Visual representation probe (`v2.paper.visual_probe`, `src/imagefirst/`) | its subject list (`manifests/r1_representation_v1.json`) is participant-level and is not released | the probe code is released; choose subjects from your rebuilt split |
