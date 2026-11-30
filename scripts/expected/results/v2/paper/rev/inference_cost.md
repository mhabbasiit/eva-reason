# Inference efficiency from the frozen evaluation logs (no re-run)


## L3 cell (n = 225)

| Model | model calls / item | tool calls / item | input tok / item | output tok / item | reasoning tok / item | latency s / item (mean, median) |
|---|---:|---:|---:|---:|---:|---:|
| EVA-Reason (Qwen2.5-VL-3B + LoRA, local L40S) | 4.3 | 3.3 | 11,429 | 338 | — | 12.1, 11.4 |
| Claude Sonnet 5 | 3.8 | 2.8 | 14,451 | 877 | — | 16.5, 15.9 |
| Gemini 2.5 Pro | 6.4 | 5.0 | 19,736 | 1,181 | 4,818 | 66.8, 61.2 |
| GPT-5.5 | 4.8 | 3.8 | 12,801 | 1,198 | — | 25.3, 23.9 |
| Claude Opus 5 | 4.7 | 3.7 | 17,970 | 1,106 | — | 25.4, 22.9 |

## Overall cell (n = 939)

| Model | model calls / item | tool calls / item | input tok / item | output tok / item | reasoning tok / item | latency s / item (mean, median) |
|---|---:|---:|---:|---:|---:|---:|
| EVA-Reason (Qwen2.5-VL-3B + LoRA, local L40S) | 2.8 | 1.8 | 7,035 | 207 | — | 7.4, 5.3 |
| Claude Sonnet 5 | 2.6 | 1.6 | 9,287 | 392 | — | 9.0, 6.3 |
| Gemini 2.5 Pro | 3.5 | 2.4 | 11,353 | 526 | 2,246 | 31.3, 18.9 |
| GPT-5.5 | 2.9 | 1.9 | 7,266 | 483 | — | 11.7, 7.8 |
| Claude Opus 5 | 3.0 | 2.0 | 10,910 | 471 | — | 12.8, 7.8 |

Token source per arm: EVA-Reason (Qwen2.5-VL-3B + LoRA, local L40S) — reconstructed offline from the stored prompts/outputs; Claude Sonnet 5 — provider usage; Gemini 2.5 Pro — provider usage; GPT-5.5 — provider usage; Claude Opus 5 — provider usage.



