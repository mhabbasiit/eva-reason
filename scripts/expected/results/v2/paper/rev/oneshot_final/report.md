# One-Shot Selector (test_public, K=7)


| Group | n | One-Shot | EVA-Reason | Teacher-only EVA | EVA − OS pp [CI], Holm p | Teacher-only − OS pp [CI], Holm p |
|---|---|---|---|---|---|---|
| Overall | 939 | 95.0 | 96.4 | 96.5 | +1.4 [0.0, 2.8], 0.121 | +1.5 [0.0, 2.9], 0.121 |
| L1 | 373 | 98.1 | 98.7 | 97.1 | +0.5 [-0.5, 1.6], 0.625 | -1.1 [-2.6, 0.3], 0.578 |
| L2 | 341 | 98.2 | 98.5 | 99.1 | +0.3 [0.0, 0.9], 1 | +0.9 [-0.3, 2.2], 0.75 |
| L3 | 225 | 84.9 | 89.3 | 91.6 | +4.4 [-0.9, 9.9], 0.147 | +6.7 [1.8, 11.6], 0.0277 |
| Anatomy (L3) | 57 | 80.7 | 100.0 | 91.2 | +19.3 [10.5, 29.8], 0.00195 | +10.5 [-3.5, 24.6], 0.21 |
| Reasoning (L3) | 93 | 81.7 | 81.7 | 88.2 | +0.0 [-10.5, 10.5], 1 | +6.5 [-2.1, 15.8], 0.479 |
| Presence (L3) | 75 | 92.0 | 90.7 | 96.0 | -1.3 [-6.8, 4.2], 1 | +4.0 [0.0, 9.2], 0.5 |

| Model | Level | tool calls | successful | values mean/p95/max | model calls | latency mean/median s |
|---|---|---:|---:|---|---:|---:|
| One-Shot | L3 | 2.84 | 2.83 | 2.97/4/4 | 2 | 6.92/6.839 |
| One-Shot | all | 1.68 | 1.68 | 2.24/4/4 | 2 | 4.77/4.194 |
| EVA-Reason | L3 | 3.3 | 3.26 | 3.53/6/7 | 4.3 | 12.12/11.4 |
| EVA-Reason | all | 1.84 | 1.82 | 2.46/4/7 | 2.84 | 7.4/5.3 |
| Teacher-only EVA | L3 | 3.57 | 3.5 | 3.61/5/7 | 4.57 | 18.43/17.95 |
| Teacher-only EVA | all | 1.94 | 1.9 | 2.45/4/7 | 2.94 | 10.21/6.95 |

Audit: {"invalid_batches": 0, "forced_final": 0, "batches_hitting_cap": 0, "rejected_requests": 5, "no_evidence": 2, "no_final": 0}
