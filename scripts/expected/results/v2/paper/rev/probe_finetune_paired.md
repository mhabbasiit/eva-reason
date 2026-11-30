# Fine-tuned generation vs the frozen probes — paired subject-level tests (279 HCP-YA subjects)

One prediction per subject; the two frozen probe readouts are recomputed from the stored features with the frozen probe procedure and reproduce the published values exactly (post-projector 0.8968, final LM layer 0.7381). Paired bootstrap: 4,000 subject resamples, seed 0, balanced accuracy recomputed for both readouts on each resample. Sign-flip: 20,000 flips, seed 0, add-one. **A non-significant test is not evidence of equivalence.**

| Comparison | bal-acc A | bal-acc B | Δ | paired 95% CI (Δ bal-acc) | A✓B✗ | B✓A✗ | McNemar p (exact) | sign-flip p |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| fine-tuned generation vs frozen final-layer probe (llm_layer36) | 0.743 | 0.738 | +0.005 | [-0.101, +0.108] | 32 | 20 | 0.1263 | 0.1268 |
| fine-tuned generation vs frozen post-projector probe | 0.743 | 0.897 | -0.154 | [-0.254, -0.050] | 9 | 25 | 0.0090 | 0.0114 |

**fine-tuned generation vs frozen final-layer probe (llm_layer36)** — both correct 217, both wrong 10, discordant 52 subjects (32 fine-tuned-only, 20 probe-only); raw accuracy 0.892 vs 0.850.

**fine-tuned generation vs frozen post-projector probe** — both correct 240, both wrong 5, discordant 34 subjects (9 fine-tuned-only, 25 probe-only); raw accuracy 0.892 vs 0.950.

Descriptive only. A non-significant difference is NOT evidence that fine-tuned generation matches the final-layer probe; with this sample the test has little power.

This is the remaining-gap test: it asks whether language-side fine-tuning closes the gap to the representation that the language model actually receives.

## Probe-fine-tuning configuration, verified across the five folds



No recorded field differs across folds except the fold index and the fold-dependent split sizes.

|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 222 | 519 | 57 | 96 | 16 | 20260914 | 20260914 | 500b6fc6615c |
| 1 | 222 | 519 | 57 | 96 | 16 | 20260914 | 20260915 | 8e47e1cd4f1d |
| 2 | 224 | 522 | 55 | 96 | 16 | 20260914 | 20260916 | 4a45e465cc80 |
| 3 | 224 | 522 | 55 | 96 | 16 | 20260914 | 20260917 | 092628afdf70 |
| 4 | 224 | 522 | 55 | 96 | 16 | 20260914 | 20260918 | 883ccf1e41c3 |

Not recorded in the configuration files (values taken from the probe-fine-tuning source only, never from the main EVA-Reason recipe):

* precision: not recorded; the base model is loaded torch_dtype=torch.bfloat16
* source: src/v2/paper/rev_probe_finetune.py (run_fold)


