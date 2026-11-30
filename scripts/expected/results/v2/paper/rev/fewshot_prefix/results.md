# 3-shot + option-prefix leniency — L3 test_public (225 items), stored predictions only

| Model | condition | strict L3 | prefix L3 | format-only +/− | EVA − model, strict: Δ [subject 95% CI], p | EVA − model, prefix: Δ [subject 95% CI], p | discordant (prefix) EVA/model |
|---|---|---:|---:|---|---|---|---|
| EVA-Reason | — | 89.3 | 89.3 | +0/−0 | — | — | — |
| Claude Sonnet 5 | zero-shot | 80.0 | 84.0 | +9/−0 | +9.3 [+3.9, +14.8], p=0.002 | +5.3 [-0.4, +10.7], p=0.078 | 27/15 |
| Claude Sonnet 5 | 3-shot | 86.7 | 86.7 | +0/−0 | +2.7 [-2.8, +8.2], p=0.424 | +2.7 [-2.8, +8.2], p=0.424 | 25/19 |
| Gemini 2.5 Pro | zero-shot | 79.6 | 79.6 | +0/−0 | +9.8 [+4.1, +15.1], p=0.001 | +9.8 [+4.1, +15.1], p=0.001 | 36/14 |
| Gemini 2.5 Pro | 3-shot | 82.2 | 82.2 | +0/−0 | +7.1 [+1.4, +12.8], p=0.026 | +7.1 [+1.4, +12.8], p=0.026 | 35/19 |
| GPT-5.5 | zero-shot | 79.1 | 79.1 | +0/−0 | +10.2 [+4.8, +15.9], p=5.50e-04 | +10.2 [+4.8, +15.9], p=5.50e-04 | 36/13 |
| GPT-5.5 | 3-shot | 86.2 | 86.2 | +0/−0 | +3.1 [-2.0, +8.4], p=0.305 | +3.1 [-2.0, +8.4], p=0.305 | 25/18 |

p = subject-cluster sign-flip; item-level McNemar in results.json. Prefix = uniform option-prefix leniency (answer begins with exactly one option verbatim), applied to every model including EVA-Reason.


