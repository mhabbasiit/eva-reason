# EVA-Reason

**Learning Adaptive Evidence Acquisition for Neuroimaging Reasoning**

Mohammad H. Abbasi, Gustavo Chau Loo Kung, Ehsan Adeli

Stanford Translational AI (STAI) Lab, Department of Psychiatry and Behavioral Sciences, Stanford University



https://github.com/user-attachments/assets/0e8c07d8-2e39-41ce-95d6-a56b0072c471



**Paper:** https://arxiv.org/abs/2612.06066

**Project page and video:** https://neuroqa.stanford.edu/evareason

EVA-Reason is a 3B vision-language model that answers brain MRI questions by requesting the
measurements it needs, one at a time, and deciding after each result what to check next. This
repository provides the implementation, experiment configurations, and instructions for
reproducing the paper.

[REPRODUCE.md](REPRODUCE.md) gives two ways to check the work:

1. **Full pipeline**: rebuild the benchmark, training data and models from the raw MRI data
   (needs approved access to HCP, ABCD and ADNI).
2. **Statistical verification**: recompute the paper's accuracies and count-based tests from the
   released counts (`python3 scripts/reproduce_tables.py --data scores_aggregate/`, seconds).

## Setup

    pip install -r requirements.txt
    export PYTHONPATH=src
    # optional: HF_CACHE_DIR (model cache); LLM_GATEWAY_URL, GCP_PROJECT (API steps only)

Paths are resolved relative to the repository root (`src/v2/paths.py`).

## Data

The experiments use T1-weighted brain MRI and study tables from five cohorts. We do not
redistribute any of this data; access is requested from each provider.

| Cohort | Access |
|---|---|
| [HCP Young Adult (S1200)](https://www.humanconnectome.org/study/hcp-young-adult) | [ConnectomeDB](https://db.humanconnectome.org/) (open access and Restricted Data) |
| [HCP-Aging (Release 2.0)](https://www.humanconnectome.org/study/hcp-lifespan-aging) | [NIMH Data Archive](https://nda.nih.gov/), collection 2847 |
| [HCP-Development (Release 2.0)](https://www.humanconnectome.org/study/hcp-lifespan-development) | [NIMH Data Archive](https://nda.nih.gov/), collection 2846 |
| [ABCD (Release 4.0 tables)](https://abcdstudy.org/) | [NIMH Data Archive](https://nda.nih.gov/), collection 2573 |
| [ADNI](https://adni.loni.usc.edu/) | [LONI Image and Data Archive](https://ida.loni.usc.edu/) |

Step 2 of [REPRODUCE.md](REPRODUCE.md) lists the exact releases, tables and folder layout for
each cohort. Use of each dataset is governed by its own data-use agreement, including the
acknowledgment text that each provider requires in publications.

## Code

| Component | Files |
|---|---|
| Items, splits and freeze | `src/v2/data/build_items.py`, `src/v2/data/questions.py`, `src/v2/data/splits.py`, `src/v2/data/freeze.py`, `src/v2/data/freeze_keep.py` |
| Normative z-scores | `src/normative/run_pcntoolkit.py`, `src/v2/normative/` |
| MRI panels | `scripts/render_panels.py`, `src/imagefirst/render_roi_v2.py` |
| Supervision (teacher, judge, student states) | `src/v2/teacher/generate.py`, `src/v2/judge/evaluate.py`, `src/v2/sft/`, `src/v2/dagger/`, `src/v2/pilot2/pairs.py` |
| Measurement tools | `src/v2/tools/` |
| Deterministic semantic router | `src/v2/router/semantic.py` |
| Episode loop and protocol | `src/v2/episode/` |
| Trajectory construction | `src/v2/teacher/agent1.py`, `src/v2/teacher/prompts.py`, `src/v2/judge/rubric.py`, `src/v2/paper/ablation_data.py` |
| Evidence audit (sufficiency) | `src/v2/data/sufficiency.py`, `src/v2/data/requirements.py`, `src/v2/data/failure_audit.py` |
| Training | `src/v2/train.py`, `src/v2/sft_utils.py`, `src/v2/paper/rev_train.py` |
| Scoring | `src/v2/eval/canonical.py`, `src/v2/paper/tables.py` (`lenient_ok`), `src/v2/paper/rev_stats.py` |
| Model backends | `src/v2/util/qwen_backend.py`, `src/v2/util/medgemma_backend.py`, `src/v2/util/llm.py`, `src/v2/eval/frontier_baseline.py` |

## Experiments

| Experiment | Command |
|---|---|
| Frontier and Qwen Tool-ON evaluation | `python -m v2.eval.frontier_baseline --help` |
| Tool-OFF evaluation | `python -m v2.eval.tool_off --help` |
| Main test table | `python -m v2.paper.frontier_test` |
| Matched controls (Direct-SFT, Static Relevant-Evidence, Full-Evidence) | `python -m v2.paper.rev_data`, `python -m v2.paper.rev_required build`, `python -m v2.paper.rev_train --help`, `python -m v2.paper.rev_eval --help`, `python -m v2.paper.rev_report` |
| Visual-input sensitivity | `python -m v2.paper.rev_noimg --help` |
| Statistics (subject-cluster CI, sign-flip, Holm) | `python -m v2.paper.rev_stats` |
| Inference efficiency | `python -m v2.paper.rev_inference_cost`, `python -m v2.paper.local_timing --help` |
| Visual representation probes | `python -m v2.paper.visual_probe --help`, `python -m v2.paper.rev_probe_finetune --help`, `python -m v2.paper.rev_probe_ft_paired`, `python -m v2.paper.rev_probe_evidence --help`, `src/imagefirst/train_capacity_v2.py` |
| One-Shot Selector | `python -m v2.paper.oneshot --help` |
| Teacher-only training data | `python -m v2.paper.rev_train --help` (`recipe1_teacher`), `python -m v2.paper.rev_teacher_only` |
| Adaptive acquisition statistics | `python -m v2.paper.rev_adaptive_stats` |
| Few-shot results by question family | `python -m v2.paper.rev_fewshot_families` |
| Evidence-sufficiency case analysis | `python -m v2.paper.rev_sufficiency_cases` |
| Direct-SFT analysis | `python -m v2.paper.rev_direct_analysis` |
| Open-loop acquisition | `python -m v2.paper.rev_openloop --help` |
| Unseen question forms | `python -m v2.paper.unseen_forms --help`, `python -m v2.paper.unseen_forms_direct --help` |
| Three-shot frontier evaluation and option-prefix scoring | `python -m v2.paper.rev_fewshot --help`, `python -m v2.paper.rev_fewshot_prefix` |
| Option-order perturbation | `python -m v2.paper.option_order --help` |
| Qwen3-VL-4B backbone | `python -m v2.paper.rev_qwen3 --help` (transformers 4.57.6, peft 0.17.1, torchvision 0.28.0) |

DAgger rows in the code are the student-state supervision of Section 3.3.

Trained adapters are not included in this repository; step 8 of REPRODUCE.md trains them. After a rebuild,
all tables are regenerated from your evaluation outputs with `python scripts/reproduce_tables.py`.

## Training configurations and checkpoint selection

`configs/` holds the recorded configuration of each reported model: base model and revision,
LoRA shape, optimizer settings, seed, data hash, monitor, selected step and adapter hash.

All models use LoRA (r 32, alpha 64, dropout 0.05, q/k/v/o projections) on the language model,
AdamW, learning rate 1e-4, effective batch 16, two epochs, seed 20260914 and greedy decoding.
Within each run, the checkpoint is selected on an item-disjoint 5% monitor slice of TRAIN; VAL
and test_public are not used. Among the SFT corpus variants, the raw-corpus variant was selected
on VAL L3 accuracy. Each test_public configuration was evaluated once.

## Citation

    @article{abbasi2026evareason,
      title  = {EVA-Reason: Learning Adaptive Evidence Acquisition for Neuroimaging Reasoning},
      author = {Abbasi, Mohammad H. and Chau Loo Kung, Gustavo and Adeli, Ehsan},
      journal = {arXiv preprint arXiv:2612.06066},
      year   = {2026}
    }

## License

Apache-2.0 (`LICENSE`).
