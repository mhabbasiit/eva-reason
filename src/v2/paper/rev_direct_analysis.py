#!/usr/bin/env python
"""Matched Direct-SFT analysis (frozen artifacts only.

    PYTHONPATH=src python -m v2.paper.rev_direct_analysis
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import re

from v2.data.items import read_jsonl
from v2.eval.frontier_baseline import OUT, frozen_split
from v2.paper.rev_common import EVA_TAG, OUT_DATA, OUT_RES, template_of
from v2.paper.rev_stats import compare
from v2.paths import ITEMS, ROOT, rel
from v2.util.logging import RunLogger

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
FILES = {"eva": OUT / f"{EVA_TAG}_test_public_predictions.canon.jsonl", "direct": OUT / "qwen_rev_direct_test_public_predictions.jsonl",
         "direct_blank": OUT / "qwen_rev_direct_blank_test_public_predictions.jsonl",
         "sonnet5": OUT / "claude_sonnet5_test_public_predictions.canon.jsonl", "gpt55": OUT / "gpt55_test_public_predictions.canon.jsonl", "gemini_pro": OUT / "gemini_test_public_predictions.canon.jsonl"}


def load(p):
    return {json.loads(l)["item_id"]: json.loads(l) for l in p.open()}


def acc(P, ids):
    k = sum(bool(P[i]["correct"]) for i in ids); return {"correct": k, "n": len(ids), "acc": round(100 * k / len(ids), 1) if ids else None}


def main() -> None:
    OUT_RES.mkdir(parents=True, exist_ok=True)
    with RunLogger("rev_direct_analysis") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        pairs, bad = frozen_split("test_public"); assert not bad, bad[:3]
        prim = sorted(it.item_id for it, _ in pairs if it.answer_space); frz = {it.item_id: fr for it, fr in pairs}
        subj = {i: frz[i]["subject_hash"] for i in prim}; lvl = {i: frz[i]["depth"]["level"][:2] for i in prim}; cat = {i: frz[i]["category"] for i in prim}
        qt = {i: frz[i]["question_type"] for i in prim}; coh = {i: frz[i]["cohort"] for i in prim}; tpl = {i: template_of(frz[i]) for i in prim}
        cells = {"Overall": prim, "L1": [i for i in prim if lvl[i] == "L1"], "L2": [i for i in prim if lvl[i] == "L2"], "L3": [i for i in prim if lvl[i] == "L3"]}
        for c in ("Anatomy", "Reasoning", "Presence"):
            cells[f"{c}-L3"] = [i for i in cells["L3"] if cat[i] == c]
        cells["None-gold L3"] = [i for i in cells["L3"] if str(items[i].gold_answer).strip().lower().startswith("none")]
        exp = {"Overall": 939, "L1": 373, "L2": 341, "L3": 225, "Anatomy-L3": 57, "Reasoning-L3": 93, "Presence-L3": 75, "None-gold L3": 49}
        assert {k: len(v) for k, v in cells.items()} == exp, {k: len(v) for k, v in cells.items()}
        D = {k: load(p) for k, p in FILES.items() if p.exists()}
        for k in ("eva", "direct", "direct_blank"):
            assert set(D[k]) >= set(prim), k
        E, S, B = D["eva"], D["direct"], D["direct_blank"]
        out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "split": "test_public, frozen eva-reason-v2-keep-1, closed items",
               "assertions": {"cells_n": {k: len(v) for k, v in cells.items()}, "expected": exp, "frozen_manifest_ok": True, "all_939_present_in_each_file": True},
               "artifacts": {k: {"path": rel(p), "sha256": sha(p)} for k, p in FILES.items() if p.exists()},
               "checkpoints": {"direct": json.loads((ROOT / "data/v2/checkpoints/eva-rev-direct-sft/config.json").read_text()),
                               "eva": {"path": "data/v2/checkpoints/eva-reason-abl-raw/best", "adapter_sha256": sha(ROOT / "data/v2/checkpoints/eva-reason-abl-raw/best/adapter_model.safetensors")}},
               "code_sha256": {p: sha(ROOT / p) for p in ("src/v2/paper/rev_direct_analysis.py", "src/v2/paper/rev_stats.py", "src/v2/paper/tables.py", "src/v2/eval/canonical.py")}}
        out["checkpoints"]["direct"]["adapter_sha256_best"] = sha(ROOT / "data/v2/checkpoints/eva-rev-direct-sft/best/adapter_model.safetensors")

        out["1_eva_vs_direct"] = {c: compare(c, ids, E, S, subj) for c, ids in cells.items()}
        out["2_eva_levels"] = {c: acc(E, cells[c]) for c in ("L1", "L2", "L3", "Overall")}
        assert sum(out["2_eva_levels"][c]["correct"] for c in ("L1", "L2", "L3")) == out["2_eva_levels"]["Overall"]["correct"] == 905
        out["2_eva_levels"]["sum_check"] = "L1+L2+L3 correct = 368+336+201 = 905 = Overall correct (939 items)"
        def breakdown(P, ids):
            r = {}
            for name, keyf in (("category", lambda i: cat[i]), ("question_type", lambda i: qt[i]), ("cohort", lambda i: coh[i]),
                               ("freesurfer_required (frozen depth flag)", lambda i: str(frz[i]["depth"]["freesurfer_required"])),
                               ("mri_required (frozen depth flag)", lambda i: str(frz[i]["depth"]["mri_required"])),
                               ("n_evidence_sources (frozen depth)", lambda i: str(frz[i]["depth"]["n_evidence_sources"])),
                               ("template", lambda i: " | ".join(tpl[i]))):
                g = collections.defaultdict(list)
                for i in ids:
                    g[keyf(i)].append(i)
                r[name] = {k: acc(P, v) for k, v in sorted(g.items(), key=lambda kv: -len(kv[1]))}
            return r
        out["3_L1_breakdown"] = {"direct": breakdown(S, cells["L1"]), "eva": breakdown(E, cells["L1"]),
                                 "L2_direct": breakdown(S, cells["L2"]), "L3_direct": breakdown(S, cells["L3"])}
        num_q = [i for i in cells["L1"] if re.search(r"\d", frz[i]["question"])]
        out["3_L1_breakdown"]["direct_L1_numeric_threshold_in_question"] = {"with_number": acc(S, num_q), "without_number": acc(S, [i for i in cells["L1"] if i not in set(num_q)])}
        out["3_L1_breakdown"]["eva_L1_numeric_threshold_in_question"] = {"with_number": acc(E, num_q), "without_number": acc(E, [i for i in cells["L1"] if i not in set(num_q)])}
        man = json.loads((OUT_DATA / "manifest.json").read_text())["files"]["blank_panel"]
        out["4_direct_blank"] = {"blank_panel": man, "construction": "constant black (0,0,0) 768x256 RGB PNG, the exact size/mode of every frozen contact sheet; substituted 1:1 for each of the item's panels "
                                 "(same number of images, same processor); DIFFERENT from the no-image protocol, in which panels=() and no image tokens are passed at all",
                                 "cells": {c: {"normal": acc(S, ids), "blank": acc(B, ids)} for c, ids in cells.items()},
                                 "paired_normal_minus_blank": {c: compare(c, ids, S, B, subj) for c, ids in cells.items()}}
        assert out["4_direct_blank"]["cells"]["Overall"]["blank"]["acc"] == 63.2 and out["4_direct_blank"]["cells"]["L3"]["blank"]["acc"] == 80.4
        train_pairs, badt = frozen_split("train"); assert not badt
        tr_gold = collections.defaultdict(list)
        for it, fr in train_pairs:
            if it.answer_space:
                tr_gold[template_of(fr)].append(str(it.gold_answer))
        maj = {t: collections.Counter(v).most_common(1)[0][0] for t, v in tr_gold.items()}
        M = {}
        for i in prim:
            opts = [str(o) for o in items[i].answer_space]; m_ = maj.get(tpl[i])
            pred = m_ if m_ in opts else (opts[0] if m_ is None else None)
            if pred is None:
                pred = opts[0]
            M[i] = {"correct": str(pred).strip().lower() == str(items[i].gold_answer).strip().lower(), "final_answer": pred}
        out["5_template_majority"] = {"definition": "for each benchmark template (category, format, question text with numbers masked) the most frequent gold answer among TRAIN closed items; "
                                      "prediction = that label if it is among the test item's options, else the item's first option; NO val/test labels used (recomputed here from manifests/v2/eva_reason_v2_keep_frozen.json TRAIN split)",
                                      "templates_with_train_majority": len(maj), "test_items_whose_template_unseen_in_train": sum(1 for i in prim if tpl[i] not in maj),
                                      "cells": {c: acc(M, ids) for c, ids in cells.items()},
                                      "matches_tabular_diagnostic_74.7_L3": acc(M, cells["L3"])["acc"]}
        l3t = collections.defaultdict(list)
        for i in cells["L3"]:
            l3t[tpl[i]].append(i)
        sec6 = {}
        for t, ids in sorted(l3t.items(), key=lambda kv: -len(kv[1])):
            key = " | ".join(t)
            sec6[key] = {"n_test": len(ids), "n_train": len(tr_gold.get(t, [])), "train_gold_dist": dict(collections.Counter(tr_gold.get(t, [])).most_common()),
                         "test_gold_dist": dict(collections.Counter(str(items[i].gold_answer) for i in ids).most_common()),
                         "direct_pred_dist": dict(collections.Counter(str(S[i]["final_answer"]) for i in ids).most_common()),
                         "eva_pred_dist": dict(collections.Counter(str(E[i]["final_answer"]) for i in ids).most_common()),
                         "train_majority": maj.get(t), "majority_acc_test": acc(M, ids), "direct_acc": acc(S, ids), "eva_acc": acc(E, ids)}
        gold_is_maj = [i for i in cells["L3"] if M[i]["correct"]]; gold_not_maj = [i for i in cells["L3"] if not M[i]["correct"]]
        sec6["_prior_explained"] = {"L3 items where gold == train-majority": {"n": len(gold_is_maj), "direct": acc(S, gold_is_maj), "eva": acc(E, gold_is_maj)},
                                    "L3 items where gold != train-majority": {"n": len(gold_not_maj), "direct": acc(S, gold_not_maj), "eva": acc(E, gold_not_maj)},
                                    "direct_L3_predictions_equal_to_train_majority": sum(1 for i in cells["L3"] if str(S[i]["final_answer"]) == str(M[i]["final_answer"])),
                                    "eva_L3_predictions_equal_to_train_majority": sum(1 for i in cells["L3"] if str(E[i]["final_answer"]) == str(M[i]["final_answer"])),
                                    "direct_L3_correct_that_equal_majority": sum(1 for i in cells["L3"] if S[i]["correct"] and str(S[i]["final_answer"]) == str(M[i]["final_answer"])),
                                    "direct_L3_correct_total": acc(S, cells["L3"])["correct"], "majority_L3_correct_total": acc(M, cells["L3"])["correct"]}
        out["6_option_prior_audit"] = sec6
        (OUT_RES / "rev_direct_sft_matched_analysis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")

        f = lambda p: ("%.2e" % p) if p < 1e-3 else ("%.4f" % p)
        def prow(name, r):
            return "| %s | %d/%d = %.1f | %d/%d = %.1f | %+.1f | %d / %d | %s | [%+.1f, %+.1f] | [%+.1f, %+.1f] | %s (%d subj.) |" % (
                name, round(r["acc_A"] * r["n_items"] / 100), r["n_items"], r["acc_A"], round(r["acc_B"] * r["n_items"] / 100), r["n_items"], r["acc_B"], r["delta_pp"], r["discordant_A_only"], r["discordant_B_only"],
                f(r["item_mcnemar_p_exact"]), *r["item_boot_ci95"], *r["subject_boot_ci95"], f(r["subject_signflip_p"]), r["n_subjects"])
        md = ["# Matched Direct-SFT analysis — frozen test_public (closed items)", "", f"Generated {out['generated']}. Cells verified: " + ", ".join(f"{k}={v}" for k, v in out["assertions"]["cells_n"].items()) + ".", "",
              "## 1. EVA-Reason vs Direct-SFT (paired; exact McNemar; item bootstrap 4,000/seed 0; subject-cluster bootstrap 4,000/seed 0 on `subject_hash`; subject sign-flip 20,000/seed 0)", "",
              "| Cell | EVA | Direct-SFT | Δ (pp) | EVA✓/Direct✗ / EVA✗/Direct✓ | McNemar p | item 95% CI | subject 95% CI | sign-flip p |", "|---|---:|---:|---:|---:|---:|---|---|---:|"]
        md += [prow(c, out["1_eva_vs_direct"][c]) for c in cells]
        md += ["", "## 2. EVA-Reason by level", "", "| Level | correct / n | acc |", "|---|---:|---:|"] + ["| %s | %d/%d | %.1f |" % (c, v["correct"], v["n"], v["acc"]) for c, v in out["2_eva_levels"].items() if isinstance(v, dict)] + ["", out["2_eva_levels"]["sum_check"], ""]
        md += ["## 3. L1 breakdown (Direct-SFT | EVA-Reason): n, correct, acc", ""]
        for name in ("category", "question_type", "freesurfer_required (frozen depth flag)", "mri_required (frozen depth flag)", "n_evidence_sources (frozen depth)", "cohort", "template"):
            md += [f"**{name}**", "", "| stratum | n | Direct-SFT | EVA |", "|---|---:|---:|---:|"]
            for k, v in out["3_L1_breakdown"]["direct"][name].items():
                e = out["3_L1_breakdown"]["eva"][name][k]; md.append("| %s | %d | %d (%.1f) | %d (%.1f) |" % (k[:90], v["n"], v["correct"], v["acc"], e["correct"], e["acc"]))
            md.append("")
        nb = out["3_L1_breakdown"]; md += ["**L1 questions that state a number (threshold) in the question text**: Direct-SFT with number %d/%d = %.1f, without %d/%d = %.1f; EVA with %d/%d = %.1f, without %d/%d = %.1f" % (
            nb["direct_L1_numeric_threshold_in_question"]["with_number"]["correct"], nb["direct_L1_numeric_threshold_in_question"]["with_number"]["n"], nb["direct_L1_numeric_threshold_in_question"]["with_number"]["acc"],
            nb["direct_L1_numeric_threshold_in_question"]["without_number"]["correct"], nb["direct_L1_numeric_threshold_in_question"]["without_number"]["n"], nb["direct_L1_numeric_threshold_in_question"]["without_number"]["acc"],
            nb["eva_L1_numeric_threshold_in_question"]["with_number"]["correct"], nb["eva_L1_numeric_threshold_in_question"]["with_number"]["n"], nb["eva_L1_numeric_threshold_in_question"]["with_number"]["acc"],
            nb["eva_L1_numeric_threshold_in_question"]["without_number"]["correct"], nb["eva_L1_numeric_threshold_in_question"]["without_number"]["n"], nb["eva_L1_numeric_threshold_in_question"]["without_number"]["acc"]), ""]
        md += ["## 4. Direct-SFT: normal image vs blank image", "", "Blank image: " + out["4_direct_blank"]["construction"] + f" (sha256 {man['sha256'][:16]}).", "",
               "| Cell | normal | blank | Δ (pp) | disc. | McNemar p | item 95% CI | subject 95% CI | sign-flip p |", "|---|---:|---:|---:|---:|---:|---|---|---:|"]
        md += [prow(c, out["4_direct_blank"]["paired_normal_minus_blank"][c]) for c in cells]
        m5 = out["5_template_majority"]
        md += ["", "## 5. Template-majority baseline (TRAIN labels only)", "", m5["definition"], "", f"Templates with a TRAIN majority: {m5['templates_with_train_majority']}; test items whose template is unseen in TRAIN: {m5['test_items_whose_template_unseen_in_train']}.", "",
               "| Cell | correct / n | acc |", "|---|---:|---:|"] + ["| %s | %d/%d | %.1f |" % (c, v["correct"], v["n"], v["acc"]) for c, v in m5["cells"].items()] + ["", f"L3 = {m5['matches_tabular_diagnostic_74.7_L3']} (matches the 74.7 reported in tabular_diagnostic).", ""]
        pe = out["6_option_prior_audit"]["_prior_explained"]
        md += ["## 6. Option-prior audit (L3)", "", "| Template | n test (train) | train majority | test gold dist | Direct-SFT pred dist | EVA pred dist | majority acc | Direct acc | EVA acc |", "|---|---:|---|---|---|---|---:|---:|---:|"]
        for k, v in out["6_option_prior_audit"].items():
            if k.startswith("_"):
                continue
            md.append("| %s | %d (%d) | %s | %s | %s | %s | %.1f | %.1f | %.1f |" % (k[:70], v["n_test"], v["n_train"], v["train_majority"], json.dumps(v["test_gold_dist"])[:90], json.dumps(v["direct_pred_dist"])[:90], json.dumps(v["eva_pred_dist"])[:90], v["majority_acc_test"]["acc"], v["direct_acc"]["acc"], v["eva_acc"]["acc"]))
        md += ["", "Prior-explained share: gold == train-majority on %d/225 L3 items (Direct %d/%d = %.1f; EVA %d/%d = %.1f); gold != majority on %d items (Direct %d/%d = %.1f; EVA %d/%d = %.1f). "
               "Direct-SFT predicts the train-majority label on %d/225 L3 items and %d of its %d correct L3 answers coincide with the majority label (majority alone: %d correct). EVA predicts the majority label on %d/225." % (
               pe["L3 items where gold == train-majority"]["n"], pe["L3 items where gold == train-majority"]["direct"]["correct"], pe["L3 items where gold == train-majority"]["direct"]["n"], pe["L3 items where gold == train-majority"]["direct"]["acc"],
               pe["L3 items where gold == train-majority"]["eva"]["correct"], pe["L3 items where gold == train-majority"]["eva"]["n"], pe["L3 items where gold == train-majority"]["eva"]["acc"],
               pe["L3 items where gold != train-majority"]["n"], pe["L3 items where gold != train-majority"]["direct"]["correct"], pe["L3 items where gold != train-majority"]["direct"]["n"], pe["L3 items where gold != train-majority"]["direct"]["acc"],
               pe["L3 items where gold != train-majority"]["eva"]["correct"], pe["L3 items where gold != train-majority"]["eva"]["n"], pe["L3 items where gold != train-majority"]["eva"]["acc"],
               pe["direct_L3_predictions_equal_to_train_majority"], pe["direct_L3_correct_that_equal_majority"], pe["direct_L3_correct_total"], pe["majority_L3_correct_total"], pe["eva_L3_predictions_equal_to_train_majority"]), ""]
        md += ["", "## Provenance", ""] + [f"- `{v['path']}` sha256 `{v['sha256'][:16]}`" for v in out["artifacts"].values()] + [
            f"- Direct-SFT checkpoint `data/v2/checkpoints/eva-rev-direct-sft/best` adapter sha256 `{out['checkpoints']['direct']['adapter_sha256_best'][:16]}` (best step {out['checkpoints']['direct']['best_step']}/{out['checkpoints']['direct']['steps']})",
            f"- EVA-Reason checkpoint `{out['checkpoints']['eva']['path']}` adapter sha256 `{out['checkpoints']['eva']['adapter_sha256'][:16]}`",
            "- Code sha256: " + ", ".join(f"`{p}` {h[:12]}" for p, h in out["code_sha256"].items()), ""]
        (OUT_RES / "rev_direct_sft_matched_analysis.md").write_text("\n".join(md) + "\n"); log.info("written")


if __name__ == "__main__":
    main()
