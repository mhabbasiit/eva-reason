| Model | Overall | L3 | Anatomy | Reasoning | Presence |
|---|---|---|---|---|---|
| Qwen3-VL Direct-SFT | 65.3 | 79.6 | 87.7 | 66.7 | 89.3 |
| Qwen3-VL Static Relevant-Evidence | 95.8 | 92.4 | 98.2 | 83.9 | 98.7 |
| Qwen3-VL EVA-Reason | 96.5 | 89.8 | 91.2 | 88.2 | 90.7 |

Qwen2.5-VL-3B reference (reported runs, same scorer):

| Model | Overall | L3 | Anatomy | Reasoning | Presence |
|---|---|---|---|---|---|
| Qwen2.5-VL Direct-SFT | 64.5 | 82.2 | 86.0 | 73.1 | 90.7 |
| Qwen2.5-VL Static Relevant-Evidence | 94.6 | 88.9 | 98.2 | 75.3 | 98.7 |
| Qwen2.5-VL EVA-Reason | 96.4 | 89.3 | 100.0 | 81.7 | 90.7 |

| Contrast | Group | Δ pp | subject CI95 | sign-flip p | McNemar p | Holm p |
|---|---|---|---|---|---|---|
| EVA vs direct | Overall | +31.2 | [28.0, 34.6] | 5e-05 | 5.2e-73 | 0.0001 |
| EVA vs required | Overall | +0.6 | [-0.8, 2.1] | 0.475 | 0.48 | 0.475 |
| EVA vs direct | L3 | +10.2 | [4.8, 16.4] | 0.0005 | 0.000431 | 0.001 |
| EVA vs required | L3 | -2.7 | [-6.9, 1.4] | 0.315 | 0.307 | 0.315 |
| EVA vs direct | Anatomy | +3.5 | [-7.0, 14.0] | 0.754 | 0.754 | 0.754 |
| EVA vs required | Anatomy | -7.0 | [-14.0, -1.8] | 0.125 | 0.125 | 0.25 |
| EVA vs direct | Reasoning | +21.5 | [12.6, 31.2] | 5e-05 | 3.59e-05 | 0.0001 |
| EVA vs required | Reasoning | +4.3 | [-3.3, 11.8] | 0.424 | 0.424 | 0.424 |
| EVA vs direct | Presence | +1.3 | [-5.3, 8.2] | 1 | 1 | 1 |
| EVA vs required | Presence | -8.0 | [-14.7, -2.6] | 0.0312 | 0.0312 | 0.0625 |
