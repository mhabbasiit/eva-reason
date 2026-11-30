# Subject-cluster uncertainty and Holm audit — frozen test_public (closed items; Overall n=939, L3 n=225; subjects: Overall 510, L3 162; L3 items per subject mean 1.39, max 5)

Item-level numbers reproduce the published ones (exact two-sided McNemar; item bootstrap 4,000/seed 0). Subject-cluster CI: 4,000 bootstrap resamples of subjects (seed 0), percentile. Subject sign-flip: paired permutation of per-subject summed differences, two-sided (20,000 Monte-Carlo flips, seed 0; exact when <= 16 subjects).

## EVA-Reason minus comparison model, Tool-ON

| Model | Cell | EVA | Model | Δ (pp) | item 95% CI | McNemar p (item) | subject-cluster 95% CI | sign-flip p (subject) | subjects |
|---|---|---:|---:|---:|---|---:|---|---:|---:|
| Claude Sonnet 5 **(headline)** | L3 | 89.3 | 80.0 | +9.3 | [+3.6, +15.1] | 0.0031 | [+3.9, +14.8] | 0.0023 | 162 |
| Claude Sonnet 5 | Overall | 96.4 | 93.6 | +2.8 | [+1.2, +4.5] | 0.0011 | [+1.2, +4.3] | 6.00e-04 | 510 |
| Gemini 2.5 Pro **(headline)** | L3 | 89.3 | 79.6 | +9.8 | [+3.6, +15.6] | 0.0026 | [+4.1, +15.1] | 0.0014 | 162 |
| Gemini 2.5 Pro | Overall | 96.4 | 94.2 | +2.1 | [+0.5, +3.8] | 0.0135 | [+0.7, +3.7] | 0.0096 | 510 |
| GPT-5.5 **(headline)** | L3 | 89.3 | 79.1 | +10.2 | [+4.4, +16.0] | 0.0014 | [+4.8, +15.9] | 5.50e-04 | 162 |
| GPT-5.5 | Overall | 96.4 | 94.1 | +2.2 | [+0.6, +3.8] | 0.0075 | [+0.7, +3.8] | 0.0047 | 510 |
| Claude Sonnet 4.6 **(headline)** | L3 | 89.3 | 75.6 | +13.8 | [+7.6, +20.0] | 4.71e-05 | [+8.1, +19.4] | 2.00e-04 | 162 |
| Claude Sonnet 4.6 | Overall | 96.4 | 93.0 | +3.4 | [+1.7, +5.1] | 1.01e-04 | [+1.9, +5.0] | 1.50e-04 | 510 |
| Claude Opus 5 | L3 | 89.3 | 43.1 | +46.2 | [+39.1, +53.8] | 7.55e-26 | [+38.7, +53.1] | 5.00e-05 | 162 |
| Claude Opus 5 | Overall | 96.4 | 75.4 | +21.0 | [+18.1, +23.7] | 9.06e-50 | [+18.2, +23.6] | 5.00e-05 | 510 |
| Gemini 2.5 Flash | L3 | 89.3 | 61.8 | +27.6 | [+20.0, +34.7] | 9.33e-12 | [+20.8, +34.6] | 5.00e-05 | 162 |
| Gemini 2.5 Flash | Overall | 96.4 | 88.1 | +8.3 | [+6.2, +10.4] | 1.29e-14 | [+6.2, +10.4] | 5.00e-05 | 510 |
| GPT-4o | L3 | 89.3 | 24.9 | +64.4 | [+57.3, +71.1] | 2.15e-37 | [+57.5, +71.1] | 5.00e-05 | 162 |
| GPT-4o | Overall | 96.4 | 72.9 | +23.4 | [+20.7, +26.3] | 3.97e-57 | [+20.8, +26.2] | 5.00e-05 | 510 |
| Llama-4 Maverick | L3 | 89.3 | 32.4 | +56.9 | [+49.8, +63.6] | 3.23e-34 | [+50.2, +63.3] | 5.00e-05 | 162 |
| Llama-4 Maverick | Overall | 96.4 | 73.7 | +22.7 | [+19.8, +25.6] | 2.66e-54 | [+19.9, +25.5] | 5.00e-05 | 510 |
| MedGemma-4B-IT | L3 | 89.3 | 31.6 | +57.8 | [+50.7, +64.9] | 6.21e-34 | [+50.6, +64.5] | 5.00e-05 | 162 |
| MedGemma-4B-IT | Overall | 96.4 | 42.7 | +53.7 | [+50.4, +57.0] | 4.50e-141 | [+50.5, +56.8] | 5.00e-05 | 510 |

## Tool-ON minus Tool-OFF, same model

| Model | Cell | ON | OFF | Δ (pp) | item 95% CI | McNemar p (item) | subject-cluster 95% CI | sign-flip p (subject) | subjects |
|---|---|---:|---:|---:|---|---:|---|---:|---:|
| Claude Sonnet 5 | L3 | 80.0 | 43.6 | +36.4 | [+29.3, +43.6] | 1.09e-18 | [+29.1, +44.1] | 5.00e-05 | 162 |
| Claude Sonnet 5 | Overall | 93.6 | 54.1 | +39.5 | [+36.3, +42.7] | 5.14e-96 | [+36.3, +42.8] | 5.00e-05 | 510 |
| Gemini 2.5 Pro | L3 | 79.6 | 56.0 | +23.6 | [+16.4, +31.1] | 5.24e-09 | [+16.1, +31.1] | 5.00e-05 | 162 |
| Gemini 2.5 Pro | Overall | 94.2 | 56.1 | +38.1 | [+34.7, +41.4] | 1.57e-87 | [+34.7, +41.6] | 5.00e-05 | 510 |
| GPT-5.5 | L3 | 79.1 | 53.3 | +25.8 | [+16.9, +34.2] | 3.58e-08 | [+17.4, +34.0] | 5.00e-05 | 162 |
| GPT-5.5 | Overall | 94.1 | 57.5 | +36.6 | [+33.1, +40.0] | 7.52e-78 | [+33.1, +40.3] | 5.00e-05 | 510 |
| Claude Sonnet 4.6 | L3 | 75.6 | 55.1 | +20.4 | [+13.3, +28.0] | 2.27e-07 | [+13.5, +27.5] | 5.00e-05 | 162 |
| Claude Sonnet 4.6 | Overall | 93.0 | 51.8 | +41.2 | [+37.8, +44.6] | 6.44e-95 | [+37.8, +44.7] | 5.00e-05 | 510 |
| Claude Opus 5 | L3 | 43.1 | 53.8 | -10.7 | [-19.1, -1.8] | 0.0210 | [-18.6, -1.8] | 0.0218 | 162 |
| Claude Opus 5 | Overall | 75.4 | 51.9 | +23.5 | [+19.7, +27.5] | 5.70e-29 | [+19.8, +27.4] | 5.00e-05 | 510 |
| Gemini 2.5 Flash | L3 | 61.8 | 56.4 | +5.3 | [-4.4, +15.6] | 0.3309 | [-3.9, +14.5] | 0.2925 | 162 |
| Gemini 2.5 Flash | Overall | 88.1 | 57.2 | +30.9 | [+27.3, +34.7] | 4.52e-47 | [+27.2, +34.7] | 5.00e-05 | 510 |
| GPT-4o | L3 | 24.9 | 36.4 | -11.6 | [-19.1, -4.0] | 0.0043 | [-19.2, -4.2] | 0.0053 | 162 |
| GPT-4o | Overall | 72.9 | 49.6 | +23.3 | [+19.4, +27.3] | 2.66e-28 | [+19.4, +27.3] | 5.00e-05 | 510 |
| Llama-4 Maverick | L3 | 32.4 | 36.9 | -4.4 | [-11.1, +1.8] | 0.2370 | [-11.1, +2.2] | 0.2293 | 162 |
| Llama-4 Maverick | Overall | 73.7 | 46.8 | +26.9 | [+23.3, +30.8] | 1.21e-40 | [+23.2, +30.8] | 5.00e-05 | 510 |
| MedGemma-4B-IT | L3 | 31.6 | 40.9 | -9.3 | [-17.3, -1.3] | 0.0314 | [-17.4, -1.6] | 0.0279 | 162 |
| MedGemma-4B-IT | Overall | 42.7 | 51.9 | -9.2 | [-13.1, -5.1] | 1.13e-05 | [-13.2, -5.1] | 5.00e-05 | 510 |

## Holm correction across all nine EVA-Reason vs Tool-ON model tests — L3

| Model | Δ (pp, EVA − model) | raw exact McNemar p | Holm-adjusted p | significant at 0.05 after Holm |
|---|---:|---:|---:|---|
| GPT-4o | +64.4 | 2.15e-37 | 1.94e-36 | yes |
| Llama-4 Maverick | +56.9 | 3.23e-34 | 2.58e-33 | yes |
| MedGemma-4B-IT | +57.8 | 6.21e-34 | 4.35e-33 | yes |
| Claude Opus 5 | +46.2 | 7.55e-26 | 4.53e-25 | yes |
| Gemini 2.5 Flash | +27.6 | 9.33e-12 | 4.66e-11 | yes |
| Claude Sonnet 4.6 | +13.8 | 4.71e-05 | 1.88e-04 | yes |
| GPT-5.5 | +10.2 | 0.0014 | 0.0042 | yes |
| Gemini 2.5 Pro | +9.8 | 0.0026 | 0.0052 | yes |
| Claude Sonnet 5 | +9.3 | 0.0031 | 0.0052 | yes |

## Holm correction across all nine EVA-Reason vs Tool-ON model tests — Overall

| Model | Δ (pp, EVA − model) | raw exact McNemar p | Holm-adjusted p | significant at 0.05 after Holm |
|---|---:|---:|---:|---|
| MedGemma-4B-IT | +53.7 | 4.50e-141 | 4.05e-140 | yes |
| GPT-4o | +23.4 | 3.97e-57 | 3.18e-56 | yes |
| Llama-4 Maverick | +22.7 | 2.66e-54 | 1.86e-53 | yes |
| Claude Opus 5 | +21.0 | 9.06e-50 | 5.44e-49 | yes |
| Gemini 2.5 Flash | +8.3 | 1.29e-14 | 6.45e-14 | yes |
| Claude Sonnet 4.6 | +3.4 | 1.01e-04 | 4.06e-04 | yes |
| Claude Sonnet 5 | +2.8 | 0.0011 | 0.0032 | yes |
| GPT-5.5 | +2.2 | 0.0075 | 0.0150 | yes |
| Gemini 2.5 Pro | +2.1 | 0.0135 | 0.0150 | yes |


