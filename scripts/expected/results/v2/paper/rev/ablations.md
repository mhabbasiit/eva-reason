# Ablations — frozen test_public (closed YN/MCQ, canonical strict scoring)


| Row | Overall strict | L3 strict | L3 lenient | Anatomy-L3 | Reasoning-L3 | Presence-L3 | None-gold L3 | Answer rate (L3) | Reach-suff. L3 | Mean tool calls L3 | Mean evidence values (L3) | Δ L3 vs EVA (pp), p | complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Qwen-3B Direct-SFT (Tool-OFF) | 64.5 | **82.2** | 82.2 | 86.0 | 73.1 | 90.7 | 100.0 | 100.0 | n/a | 0 | 0 | -7.1 [-12.9, -1.8], p=0.0195 | yes |
| Qwen-3B Direct-SFT, blank image | 63.2 | **80.4** | 80.4 | 87.7 | 68.8 | 89.3 | 100.0 | 100.0 | n/a | 0 | 0 | -8.9 [-14.2, -3.6], p=0.0022 | yes |
| Qwen-3B Static Relevant-Evidence | 94.6 | **88.9** | 88.9 | 98.2 | 75.3 | 98.7 | 100.0 | 100.0 | n/a | 0 | 0 | -0.4 [-5.3, +4.4], p=1.0000 | yes |
| Qwen-3B Full-Evidence | 97.7 | **94.7** | 94.7 | 98.2 | 89.2 | 98.7 | 100.0 | 100.0 | n/a | 0 | 138.6 | +5.3 [+0.9, +9.8], p=0.0290 | yes |
| EVA-Reason, no image (Tool-ON) | 96.2 | **89.3** | 89.3 | 100.0 | 80.6 | 92.0 | 100.0 | 100.0 | 78/200 = 39.0% | 3.34 | 3.5 | +0.0 [-2.7, +2.7], p=1.0000 | yes |
| EVA-Reason, shuffled evidence (donor subject, same calls) | 61.0 | **69.8** | 69.8 | 80.7 | 53.8 | 81.3 | 85.7 | 100.0 | 76/200 = 38.0% | 3.3 | 3.5 | -19.6 [-25.8, -13.3], p=0.0000 | yes |
| EVA-Reason, normal adaptive Tool-ON | 96.4 | **89.3** | 89.3 | 100.0 | 81.7 | 90.7 | 100.0 | 100.0 | 76/200 = 38.0% | 3.3 | 3.5 | (reference) | yes |

Overall-level paired differences vs EVA-Reason normal (pp, exact McNemar p):

- Qwen-3B Direct-SFT (Tool-OFF): -31.8 [-35.1, -28.8], p=0.0000 (arm-only 18 / eva-only 317)
- Qwen-3B Direct-SFT, blank image: -33.2 [-36.4, -30.1], p=0.0000 (arm-only 13 / eva-only 325)
- Qwen-3B Static Relevant-Evidence: -1.8 [-3.4, -0.2], p=0.0363 (arm-only 21 / eva-only 38)
- Qwen-3B Full-Evidence: +1.3 [+0.0, +2.7], p=0.0730 (arm-only 25 / eva-only 13)
- EVA-Reason, no image (Tool-ON): -0.2 [-1.1, +0.6], p=0.8036 (arm-only 7 / eva-only 9)
- EVA-Reason, shuffled evidence (donor subject, same calls): -35.4 [-38.6, -32.3], p=0.0000 (arm-only 8 / eva-only 340)

## Leave-one-cohort-out (−ABCD) — test_public

| Cell | N | holdout model | EVA-Reason normal (trained with it) | Δ (pp), p |
|---|---:|---:|---:|---|
| held-out items (all closed) | 271 | 97.8 (265/271) | 98.5 | -0.7, p=0.7266 |
| held-out L3 | 62 | 90.3 (56/62) | 93.5 | -3.2, p=0.7266 |
| held-out Anatomy-L3 | 9 | 100.0 (9/9) | 100.0 | +0.0, p=1.0000 |
| held-out Reasoning-L3 | 19 | 94.7 (18/19) | 100.0 | -5.3, p=1.0000 |
| held-out Presence-L3 | 34 | 85.3 (29/34) | 88.2 | -2.9, p=1.0000 |
| held-out None-gold L3 | 7 | 100.0 (7/7) | 100.0 | +0.0, p=1.0000 |
| held-out L1 | 112 | 100.0 (112/112) | 100.0 | +0.0, p=1.0000 |
| held-out L2 | 97 | 100.0 (97/97) | 100.0 | +0.0, p=1.0000 |
| rest-of-split L3 (non-held-out cohorts) | 163 | — | 87.7 | — |

Behaviour on the held-out L3 items (holdout model): {}

## Leave-one-cohort-out (−ABCD) — val

| Cell | N | holdout model | EVA-Reason normal (trained with it) | Δ (pp), p |
|---|---:|---:|---:|---|
| held-out items (all closed) | 264 | 97.7 (258/264) | 98.5 | -0.8, p=0.7266 |
| held-out L3 | 54 | 90.7 (49/54) | 96.3 | -5.6, p=0.4531 |
| held-out Anatomy-L3 | 2 | 100.0 (2/2) | 100.0 | +0.0, p=1.0000 |
| held-out Reasoning-L3 | 19 | 100.0 (19/19) | 100.0 | +0.0, p=1.0000 |
| held-out Presence-L3 | 33 | 84.8 (28/33) | 93.9 | -9.1, p=0.4531 |
| held-out None-gold L3 | 2 | 100.0 (2/2) | 100.0 | +0.0, p=1.0000 |
| held-out L1 | 110 | 100.0 (110/110) | 100.0 | +0.0, p=1.0000 |
| held-out L2 | 100 | 99.0 (99/100) | 98.0 | +1.0, p=1.0000 |
| rest-of-split L3 (non-held-out cohorts) | 171 | — | 89.5 | — |

Behaviour on the held-out L3 items (holdout model): {}

## VAL (frozen; reporting only — nothing was selected on it)

| Row | Overall | L3 | L3 lenient | Answer rate L3 | n |
|---|---:|---:|---:|---:|---:|
| Qwen-3B Direct-SFT (Tool-OFF) | 66.1 | 83.1 | 83.1 | 100.0 | 924 |
| Qwen-3B Full-Evidence | 97.9 | 95.1 | 95.1 | 100.0 | 924 |
| EVA-Reason, normal adaptive Tool-ON | 97.1 | 91.1 | 91.1 | 100.0 | 924 |

## Provenance


