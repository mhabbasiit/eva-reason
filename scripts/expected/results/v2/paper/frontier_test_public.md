# Frontier comparison on the frozen test_public split (final paper table)


| Model | N | Overall | L1 | L2 | **L3** | Anatomy-L3 | Reasoning-L3 | Presence-L3 | None-gold L3 | Answer rate | Reach-suff. L3 | Calls/ep L3 | Redund./ep | Tool err | Backend retries | Δ L3 vs EVA-Reason (pp) [95% CI], wins/losses, p | Δ Overall (pp), p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Claude Sonnet 4.6 | 939 | 93.0 | 99.2 | 97.7 | **75.6** | 49.1 | 83.9 | 85.3 | 40.8 | 100.0 | 62/200 = 31.0 | 3.61 | 0.01 | 19 | 0 | -13.8 [-20.0, -7.6], 13/44, p=0.000 | -3.4, 17/49, p=0.000 |
| Claude Sonnet 5 | 939 | 93.6 | 98.7 | 97.1 | **80.0** | 68.4 | 86.0 | 81.3 | 63.3 | 100.0 | 4/200 = 2.0 | 2.78 | 0 | 4 | 0 | -9.3 [-15.1, -3.6], 13/34, p=0.003 | -2.8, 17/43, p=0.001 |
| Claude Opus 5 | 939 | 75.4 | 75.6 | 96.5 | **43.1** | 5.3 | 65.6 | 44.0 | 2.0 | 100.0 | 70/200 = 35.0 | 3.66 | 0 | 13 | 0 | -46.2 [-53.3, -39.1], 6/110, p=0.000 | -21.0, 9/206, p=0.000 |
| GPT-5.5 | 939 | 94.1 | 99.7 | 97.9 | **79.1** | 70.2 | 88.2 | 74.7 | 65.3 | 100.0 | 116/200 = 58.0 | 3.8 | 0 | 8 | 0 | -10.2 [-16.0, -4.4], 13/36, p=0.001 | -2.2, 18/39, p=0.007 |
| Gemini 2.5 Pro | 939 | 94.2 | 99.7 | 97.9 | **79.6** | 49.1 | 91.4 | 88.0 | 40.8 | 99.7 | 163/200 = 81.5 | 5.04 | 0 | 71 | 0 | -9.8 [-15.6, -3.6], 14/36, p=0.003 | -2.1, 20/40, p=0.013 |
| Gemini 2.5 Flash | 939 | 88.1 | 97.3 | 95.3 | **61.8** | 24.6 | 75.3 | 73.3 | 12.2 | 97.8 | 147/200 = 73.5 | 4.91 | 0.08 | 72 | 0 | -27.6 [-34.7, -20.0], 13/75, p=0.000 | -8.3, 16/94, p=0.000 |
| GPT-4o | 939 | 72.9 | 90.1 | 85.9 | **24.9** | 10.5 | 44.1 | 12.0 | 0.0 | 82.6 | 62/200 = 31.0 | 4.56 | 0.33 | 176 | 0 | -64.4 [-71.1, -57.3], 6/151, p=0.000 | -23.4, 8/228, p=0.000 |
| Llama-4 Maverick (open-weight) | 939 | 73.7 | 84.2 | 89.4 | **32.4** | 7.0 | 51.6 | 28.0 | 2.0 | 96.9 | 55/200 = 27.5 | 7.25 | 0.65 | 364 | 0 | -56.9 [-63.6, -49.8], 4/132, p=0.000 | -22.7, 9/222, p=0.000 |
| MedGemma-4B-IT (open-weight medical VLM, local) | 939 | 42.7 | 31.1 | 62.8 | **31.6** | 8.8 | 29.0 | 52.0 | 0.0 | 88.7 | 0/200 = 0.0 | 1.57 | 0.38 | 88 | 0 | -57.8 [-64.9, -50.7], 5/135, p=0.000 | -53.7, 7/511, p=0.000 |
| EVA-Reason (3B, local) | 939 | 96.4 | 98.7 | 98.5 | **89.3** | 100.0 | 81.7 | 90.7 | 100.0 | 100.0 | 76/200 = 38.0 | 3.3 | 0.01 | 10 | 0 | — (reference) | — (reference) |

Secondary sensitivity analysis — UNIFORM option-prefix leniency (an answer that begins with exactly one option verbatim is graded on that option; applied identically to every model):

| Model | Overall (lenient) | L3 (lenient) | Δ L3 vs EVA-Reason (lenient, pp), wins/losses, p |
|---|---:|---:|---|
| Claude Sonnet 4.6 | 93.1 | 76.0 | -13.3, 14/44, p=0.000 |
| Claude Sonnet 5 | 94.8 | 84.0 | -5.3, 15/27, p=0.088 |
| Claude Opus 5 | 95.8 | 87.1 | -2.2, 17/22, p=0.522 |
| GPT-5.5 | 94.1 | 79.1 | -10.2, 13/36, p=0.001 |
| Gemini 2.5 Pro | 94.2 | 79.6 | -9.8, 14/36, p=0.003 |
| Gemini 2.5 Flash | 88.1 | 61.8 | -27.6, 13/75, p=0.000 |
| GPT-4o | 73.1 | 25.3 | -64.0, 6/150, p=0.000 |
| Llama-4 Maverick (open-weight) | 73.7 | 32.4 | -56.9, 4/132, p=0.000 |
| MedGemma-4B-IT (open-weight medical VLM, local) | 42.8 | 32.0 | -57.3, 6/135, p=0.000 |
| EVA-Reason (3B, local) | 96.4 | 89.3 | — (reference) |

Run metadata and telemetry (L3 episodes; local models run on one A6000-class GPU with no API calls):

| Model | model id | lane | decoding | model calls / L3 ep | latency / L3 ep | tokens (L3 total) | backend failures | canonicalisation changes | scored ids = reference |
|---|---|---|---|---:|---:|---:|---:|---:|---|




