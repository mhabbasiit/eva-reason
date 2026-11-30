# Open-loop (no evidence feedback) acquisition — frozen EVA-Reason checkpoint, L3 test_public

n = 225 | open-loop: no returned value is visible during acquisition; all values revealed once, then one FINAL, no tools

| Metric | EVA normal | Open-loop |
|---|---:|---:|
| L3 accuracy | 89.3 (201/225) | 76.9 (173/225) |
| Answer rate | 100.0 | 100.0 |
| Mean tool calls attempted | 3.30 | 6.31 |
| Mean successful calls | — | 4.36 |
| Mean scalar values revealed | — | 4.80 |

Paired EVA − open-loop: **+12.4 pp**; subject-cluster 95% CI [+7.6, +16.9], subject sign-flip p = 5e-05; exact McNemar p = 2.545e-05 (discordant 36 / 8), item CI [+6.7, +18.2].

K-O: unproductive-rule terminations 79 (35.1%); FINAL during acquisition 144; turn-cap/other 2. Mean UNIQUE successful identities 4.36. Duplicate share of attempted calls 0.303. Accuracy by termination: FINAL-during-acquisition {"n": 144, "correct": 104, "acc": 72.2}, unproductive {"n": 79, "correct": 68, "acc": 86.1}, turn-cap/other {"n": 2, "correct": 1, "acc": 50.0}. Matched-acquisition-set subset: {"n": 68, "pct_of_all": 30.2, "eva_acc": 92.6, "openloop_acc": 88.2, "delta_pp": 4.4, "discordant_eva_only_openloop_only": [4, 1], "item_mcnemar_p_exact": 0.375, "item_boot_ci95": [-1.5, 11.8], "subject_ci95": [-1.5, 11.6], "subject_signflip_p": 0.375, "answer_changed": 6, "answer_changed_pct": 8.8}.

Final answer differs from the normal run on 49/225 items (21.8%). Acquisition overlap with the normal run: identical request set on 66 items (29.3%), mean Jaccard 0.709, mean differing requests 1.56. FINAL emitted before any request: 0. Forced FINAL at reveal: 0. Reach-sufficiency (v6) of the open-loop request set: 126/200 = 63.0%.

