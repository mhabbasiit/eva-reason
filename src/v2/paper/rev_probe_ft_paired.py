#!/usr/bin/env python
"""Paired tests for the fine-tuned-generation baseline against the two frozen probes, plus a verification of the five probe-fine-tuning configurations.

    PYTHONPATH=src python -m v2.paper.rev_probe_ft_paired
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np

from v2.paper.rev_common import CKPT, OUT_RES, sha
from v2.paper.rev_stats import sign_flip
from v2.paper.tables import mcnemar
from v2.paper.visual_probe import CLASSES, IDX, OUTD, bal_acc, probe_oof, subjects
from v2.paths import ROOT, rel
from v2.util.logging import RunLogger

FT = ROOT / "results/v2/paper/rev/probe_finetune"
N_BOOT, SEED = 4000, 0
PUBLISHED = {"post_projector": 0.8968, "llm_layer36": 0.7381}


def paired_boot(y, a, b):
    rng = np.random.default_rng(SEED); m = len(y); d = []
    for _ in range(N_BOOT):
        k = rng.integers(0, m, m)
        d.append(bal_acc(y[k], a[k]) - bal_acc(y[k], b[k]))
    d.sort(); return [round(d[int(0.025 * N_BOOT)], 3), round(d[int(0.975 * N_BOOT)], 3)]


def pair(name_a, name_b, y, a, b, subj_ids):
    ca = {s: int(a[i] == y[i]) for i, s in enumerate(subj_ids)}
    cb = {s: int(b[i] == y[i]) for i, s in enumerate(subj_ids)}
    x = sum(1 for s in subj_ids if ca[s] and not cb[s]); w = sum(1 for s in subj_ids if cb[s] and not ca[s])
    p_flip, kind, m_nz = sign_flip(list(subj_ids), ca, cb, {s: s for s in subj_ids})
    return {"A": name_a, "B": name_b, "n_subjects": len(subj_ids),
            "bal_acc_A": round(bal_acc(y, a), 4), "bal_acc_B": round(bal_acc(y, b), 4),
            "delta_bal_acc": round(bal_acc(y, a) - bal_acc(y, b), 4),
            "paired_boot_ci95_delta_bal_acc": paired_boot(y, a, b),
            "accuracy_A": round(float(np.mean(a == y)), 4), "accuracy_B": round(float(np.mean(b == y)), 4),
            "discordant_A_correct_B_wrong": x, "discordant_B_correct_A_wrong": w,
            "concordant_both_correct": sum(1 for s in subj_ids if ca[s] and cb[s]),
            "concordant_both_wrong": sum(1 for s in subj_ids if not ca[s] and not cb[s]),
            "mcnemar_p_exact_two_sided": mcnemar(x, w),
            "subject_signflip_p": p_flip, "subject_signflip_method": kind, "n_subjects_with_nonzero_diff": m_nz}


def configs():
    """Task 3."""
    keep = ("base", "base_revision", "lora", "lr", "epochs", "grad_accum", "micro_batch", "max_len",
            "seed", "class_balance", "checkpoint_rule", "decoding", "steps")
    cfg, adp = {}, {}
    for k in range(5):
        d = CKPT / f"eva-rev-probe-ft-fold{k}"
        cfg[k] = json.loads((d / "config.json").read_text())
        adp[k] = json.loads((d / "final/adapter_config.json").read_text())
    shared, differing = {}, {}
    for f in keep:
        vals = {k: cfg[k].get(f) for k in cfg}
        (shared if len({json.dumps(v, sort_keys=True) for v in vals.values()}) == 1 else differing)[f] =\
            (cfg[0].get(f) if len({json.dumps(v, sort_keys=True) for v in vals.values()}) == 1 else vals)
    afields = ("r", "lora_alpha", "lora_dropout", "target_modules", "bias", "task_type", "use_dora",
               "use_rslora", "modules_to_save", "base_model_name_or_path", "init_lora_weights")
    ashared, adiff = {}, {}
    for f in afields:
        vals = {k: adp[k].get(f) for k in adp}
        v = {json.dumps(x, sort_keys=True) for x in vals.values()}
        (ashared if len(v) == 1 else adiff)[f] = (adp[0].get(f) if len(v) == 1 else vals)
    per_fold = {k: {"fold": cfg[k]["fold"], "n_train_subjects": cfg[k]["n_train_subjects"],
                    "n_train_examples_after_balancing": cfg[k]["n_train_examples_after_balancing"],
                    "n_test_subjects": cfg[k]["n_test_subjects"], "optimizer_steps": cfg[k]["steps"],
                    "effective_batch": cfg[k]["micro_batch"] * cfg[k]["grad_accum"],
                    "torch_seed": cfg[k]["seed"], "data_shuffle_seed": cfg[k]["seed"] + cfg[k]["fold"],
                    "adapter_sha256": list(cfg[k]["adapter_sha"].values())[0]} for k in cfg}
    return {"identical_across_folds": shared, "differing_across_folds": differing,
            "adapter_config_identical": ashared, "adapter_config_differing": adiff, "per_fold": per_fold,
            "not_recorded_in_the_config_files": {
                "weight_decay": "not recorded; the training code constructs torch.optim.AdamW(params, lr=1e-4) "
                                "with no weight_decay argument, i.e. the PyTorch AdamW default 0.01",
                "lr_schedule": "not recorded; the training code never constructs a scheduler, i.e. constant 1e-4",
                "grad_clip": "not recorded; the training code calls clip_grad_norm_(params, 1.0)",
                "precision": "not recorded; the base model is loaded torch_dtype=torch.bfloat16",
                "source": "src/v2/paper/rev_probe_finetune.py (run_fold)"}}


def main() -> None:
    OUT_RES.mkdir(parents=True, exist_ok=True)
    with RunLogger("rev_probe_ft_paired") as log:
        rows = subjects(check_files=False)
        y = np.array([r["y"] for r in rows]); fold = np.array([r["fold"] for r in rows])
        sids = [r["subject"] for r in rows]
        G = {}
        for f in sorted(FT.glob("fold*.jsonl")):
            if ".smoke." in f.name:
                continue
            for l in f.open():
                d = json.loads(l); G[d["subject"]] = d
        assert set(G) == set(sids), (len(G), len(sids))
        ft = np.array([IDX[G[s]["pred"]] if G[s]["pred"] in IDX else -1 for s in sids])
        z = np.load(OUTD / "feat_layers_qwen.npz")
        assert list(z["subjects"]) == sids
        probes = {}
        for pt in ("post_projector", "llm_layer36"):
            oof, C = probe_oof(z[pt].astype(np.float64), y, fold)
            got = round(bal_acc(y, oof), 4)
            assert abs(got - PUBLISHED[pt]) < 1e-4, (pt, got, PUBLISHED[pt])
            probes[pt] = (oof, C); log.info(f"{pt}: reproduced bal-acc {got:.4f} (published {PUBLISHED[pt]}), C per fold {C}")
        out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "n_subjects": len(sids),
               "labels": {c: int((y == IDX[c]).sum()) for c in CLASSES}, "method": __doc__.strip(),
               "reproduction_check": {pt: {"recomputed_bal_acc": round(bal_acc(y, probes[pt][0]), 4),
                                           "published_bal_acc": PUBLISHED[pt], "C_per_fold": probes[pt][1]} for pt in probes},
               "comparisons": {
                   "fine-tuned generation vs frozen final-layer probe (llm_layer36)":
                       pair("fine-tuned generation", "frozen probe, final LM layer", y, ft, probes["llm_layer36"][0], sids),
                   "fine-tuned generation vs frozen post-projector probe":
                       pair("fine-tuned generation", "frozen probe, post-projector", y, ft, probes["post_projector"][0], sids)},
               "interpretation": {
                   "final_layer": "Descriptive only. A non-significant difference is NOT evidence that fine-tuned generation "
                                  "matches the final-layer probe; with this sample the test has little power.",
                   "post_projector": "This is the remaining-gap test: it asks whether language-side fine-tuning closes the gap "
                                     "to the representation that the language model actually receives."},
               "training_configuration": configs(),
               "artifacts": {rel(f): sha(f) for f in sorted(FT.glob("fold*.jsonl")) if ".smoke." not in f.name}}
        out["artifacts"][rel(OUTD / "feat_layers_qwen.npz")] = sha(OUTD / "feat_layers_qwen.npz")
        (OUT_RES / "probe_finetune_paired.json").write_text(json.dumps(out, indent=1) + "\n")

        f = lambda p: ("%.2e" % p) if p < 1e-3 else ("%.4f" % p)
        c = out["comparisons"]; cf = out["training_configuration"]; pf = cf["per_fold"]
        md = ["# Fine-tuned generation vs the frozen probes — paired subject-level tests (279 HCP-YA subjects)", "",
              "One prediction per subject; the two frozen probe readouts are recomputed from the stored features with the "
              f"frozen probe procedure and reproduce the published values exactly "
              f"(post-projector {PUBLISHED['post_projector']}, final LM layer {PUBLISHED['llm_layer36']}). "
              "Paired bootstrap: 4,000 subject resamples, seed 0, balanced accuracy recomputed for both readouts on each resample. "
              "Sign-flip: 20,000 flips, seed 0, add-one. **A non-significant test is not evidence of equivalence.**", "",
              "| Comparison | bal-acc A | bal-acc B | Δ | paired 95% CI (Δ bal-acc) | A✓B✗ | B✓A✗ | McNemar p (exact) | sign-flip p |",
              "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
        for k, r in c.items():
            md.append("| %s | %.3f | %.3f | %+.3f | [%+.3f, %+.3f] | %d | %d | %s | %s |" %
                      (k, r["bal_acc_A"], r["bal_acc_B"], r["delta_bal_acc"], *r["paired_boot_ci95_delta_bal_acc"],
                       r["discordant_A_correct_B_wrong"], r["discordant_B_correct_A_wrong"],
                       f(r["mcnemar_p_exact_two_sided"]), f(r["subject_signflip_p"])))
        for k, r in c.items():
            md += ["", f"**{k}** — both correct {r['concordant_both_correct']}, both wrong {r['concordant_both_wrong']}, "
                   f"discordant {r['discordant_A_correct_B_wrong'] + r['discordant_B_correct_A_wrong']} subjects "
                   f"({r['discordant_A_correct_B_wrong']} fine-tuned-only, {r['discordant_B_correct_A_wrong']} probe-only); "
                   f"raw accuracy {r['accuracy_A']:.3f} vs {r['accuracy_B']:.3f}."]
        md += ["", out["interpretation"]["final_layer"], "", out["interpretation"]["post_projector"], "",
               "## Probe-fine-tuning configuration, verified across the five folds", "",
               "Identical in all five recorded configurations: " +
               ", ".join(f"`{k}` = {json.dumps(v)}" for k, v in cf["identical_across_folds"].items() if k != "lora") + ".", "",
               "LoRA (identical in all five, and in all five `final/adapter_config.json`): " + json.dumps(cf["identical_across_folds"].get("lora")) + ".", "",
               ("Differing across folds: " + json.dumps(cf["differing_across_folds"])) if cf["differing_across_folds"] else "No recorded field differs across folds except the fold index and the fold-dependent split sizes.", "",
               "| fold | train subjects | train examples after balancing | test subjects | optimizer steps | effective batch | torch seed | shuffle seed | adapter sha256 |",
               "|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for k in sorted(pf):
            r = pf[k]
            md.append("| %d | %d | %d | %d | %d | %d | %d | %d | %s |" % (k, r["n_train_subjects"], r["n_train_examples_after_balancing"],
                      r["n_test_subjects"], r["optimizer_steps"], r["effective_batch"], r["torch_seed"], r["data_shuffle_seed"], r["adapter_sha256"][:12]))
        md += ["", "Not recorded in the configuration files (values taken from the probe-fine-tuning source only, never from the main EVA-Reason recipe):", ""]
        md += [f"* {k}: {v}" for k, v in cf["not_recorded_in_the_config_files"].items()]
        md += ["", "Artifacts (sha256): " + ", ".join(f"`{k}` {v[:12]}" for k, v in out["artifacts"].items()), ""]
        (OUT_RES / "probe_finetune_paired.md").write_text("\n".join(md) + "\n"); log.info("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
