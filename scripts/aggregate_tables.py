#!/usr/bin/env python
"""Recompute the count-based results of the paper from scores_aggregate/.

    python scripts/reproduce_tables.py --data scores_aggregate/

scores_aggregate/ has no item rows. counts.csv holds, per table, subset and model, the number of
scored items and the number correct. pairs.csv holds, per subset and model pair, the 2x2 table
(both correct, only A, only B, neither). These give accuracies, differences, discordant counts,
exact McNemar p and Holm over McNemar p. Bootstrap CIs, subject-level CIs, sign-flip p and Holm
over sign-flip p need item and subject rows and are listed as not checked.

The aggregate files were written from the item-level scores with
    python scripts/aggregate_tables.py --export scores/ --out scores_aggregate/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_tables as T  # noqa: E402
from score_tables import EVA, mcnemar, holm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("cohort", "level", "family", "form", "split", "question_form")
NOT_FROM_COUNTS = {"ci95", "item_ci95", "item_boot_ci95", "subject_ci95", "subject_boot_ci95", "signflip_p",
                   "subject_signflip_p", "subject_signflip_method", "holm_p_3", "n_subjects", "n_subjects_with_nonzero_diff", "mean", "max"}


def key(sub):
    return "&".join(sorted(sub)) or "all"


# ---- sources ----------------------------------------------------------------------------

class FromScores:
    """Item-level scores (private); records every count and pair the reports ask for."""

    def __init__(self, path):
        self.S = T.Scores(path); self.models = set(self.S.cols); self.counts = {}; self.pairs = {}

    def ids(self, sub):
        out = self.S.ids
        for cond in sub:
            f, neg, v = re.match(r"(\w+)(!?)=(.*)", cond).groups()
            col = getattr(self.S, f)
            out = [i for i in out if (col[i] == v) != bool(neg)]
        return out

    def count(self, sub, col, within=""):
        A = self.S.cols[col]; W = self.S.cols[within] if within else A
        ids = [i for i in self.ids(sub) if i in A and i in W]
        r = self.counts[(key(sub), col, within)] = (len(ids), sum(A[i] for i in ids))
        return r

    def pair(self, sub, a, b):
        A, B = self.S.cols[a], self.S.cols[b]
        ids = [i for i in self.ids(sub) if i in A and i in B]
        both = sum(1 for i in ids if A[i] and B[i]); x = sum(1 for i in ids if A[i] and not B[i]); y = sum(1 for i in ids if B[i] and not A[i])
        r = self.pairs[(key(sub), a, b)] = (len(ids), both, x, y)
        return r

    def values(self, sub, field):
        col = getattr(self.S, field)
        return sorted({col[i] for i in self.ids(sub)})


class FromAggregate:
    def __init__(self, data, table):
        self.counts, self.pairs, self.models = {}, {}, set()
        for r in csv.DictReader(open(data / "counts.csv", newline="")):
            if r["table"] == table:
                self.counts[(r["subset"], r["model"], r["within"])] = (int(r["n"]), int(r["correct"])); self.models.add(r["model"])
        for r in csv.DictReader(open(data / "pairs.csv", newline="")):
            if r["table"] == table:
                self.pairs[(r["subset"], r["model_a"], r["model_b"])] = (int(r["n"]), int(r["both"]), int(r["a_only"]), int(r["b_only"]))
                self.models |= {r["model_a"], r["model_b"]}

    def count(self, sub, col, within=""):
        return self.counts[(key(sub), col, within)]

    def pair(self, sub, a, b):
        return self.pairs[(key(sub), a, b)]

    def values(self, sub, field):
        base, out = set(sub), set()
        for k in list(self.counts) + list(self.pairs):
            parts = set(k[0].split("&")) - {"all"}
            extra = parts - base
            if base <= parts and len(extra) == 1 and next(iter(extra)).startswith(field + "="):
                out.add(next(iter(extra)).split("=", 1)[1])
        return sorted(out)


# ---- reports (same layout as score_tables.py, count-based fields only) -------------------

def acc(n, k):
    return round(100 * k / n, 1)


def cells(extra=True):
    out = {"Overall": (), "L1": ("level=L1",), "L2": ("level=L2",), "L3": ("level=L3",)}
    if extra:
        for f in ("Anatomy", "Reasoning", "Presence"):
            out[f"{f}-L3"] = ("level=L3", f"family={f}")
    return out


def compare(A, sub, a, b):
    n, both, x, y = A.pair(sub, a, b)
    return {"n_items": n, "acc_A": acc(n, both + x), "acc_B": acc(n, both + y), "delta_pp": round(100 * (x - y) / n, 1),
            "discordant_A_only": x, "discordant_B_only": y, "item_mcnemar_p_exact": mcnemar(x, y)}


def table1(A):
    out = {"models": {}}
    for name, col in T.TOOLON + [("EVA-Reason (3B, local)", EVA)]:
        m = {"accuracy": {}, "lenient": {}, "paired_vs_ref": {}, "paired_vs_ref_lenient": {}}
        for c, sub in cells().items():
            n, k = A.count(sub, col); m["accuracy"][c] = {"n": n, "correct": k, "acc": acc(n, k)}
            n, k = A.count(sub, col + "_prefix", col); m["lenient"][c] = {"n": n, "acc": acc(n, k)}
            if col != EVA:
                for kk, a, b in (("paired_vs_ref", col, EVA), ("paired_vs_ref_lenient", col + "_prefix", EVA + "_prefix")):
                    n, _, x, y = A.pair(sub, a, b)
                    m[kk][c] = {"n": n, "model_minus_ref_pp": round(100 * (x - y) / n, 1), "model_wins": x, "ref_wins": y, "mcnemar_p": round(mcnemar(x, y), 4)}
        if col == EVA:
            del m["paired_vs_ref"], m["paired_vs_ref_lenient"]
        out["models"][name] = m
    return out


def cluster_stats(A):
    cs = {k: v for k, v in cells(False).items() if k in ("Overall", "L3")}
    out = {"eva_vs_toolon": {}, "toolon_vs_tooloff": {}, "holm": {}, "cells_n": {c: A.count(s, EVA)[0] for c, s in cs.items()}}
    for name, col in T.STATS_ORDER:
        out["eva_vs_toolon"][name] = {c: compare(A, s, EVA, col) for c, s in cs.items()}
        if col + "_tooloff" in A.models:
            out["toolon_vs_tooloff"][name] = {c: compare(A, s, col, col + "_tooloff") for c, s in cs.items()}
    names = [n for n, _ in T.STATS_ORDER]
    for c in cs:
        raw = [out["eva_vs_toolon"][n][c]["item_mcnemar_p_exact"] for n in names]
        out["holm"][c] = {n: {"delta_pp": out["eva_vs_toolon"][n][c]["delta_pp"], "raw_p": r, "holm_p": h} for n, r, h in zip(names, raw, holm(raw))}
    return out


def holdout(A, H):
    ho = ("cohort=ABCD",)
    sub = {"held-out items (all closed)": ho, "held-out L3": ho + ("level=L3",), "held-out L1": ho + ("level=L1",), "held-out L2": ho + ("level=L2",),
           "rest-of-split L3 (non-held-out cohorts)": ("level=L3", "cohort!=ABCD")}
    for f in ("Anatomy", "Reasoning", "Presence"):
        sub[f"held-out {f}-L3"] = ho + ("level=L3", f"family={f}")
    blk = {"arm": {"accuracy": {}}, "eva_reference": {"accuracy": {}}}
    for c, s in sub.items():
        n, k = A.count(s, H)
        if n:
            blk["arm"]["accuracy"][c] = {"n": n, "correct": k, "acc": acc(n, k)}
        n, k = A.count(s, EVA); blk["eva_reference"]["accuracy"][c] = {"n": n, "correct": k, "acc": acc(n, k)}
    return blk


def arms(A, arms_list, paired):
    out = {}
    for tag, col in arms_list:
        arm = {"accuracy": {}, "paired_vs_eva": {}}
        for c, s in cells().items():
            n, k = A.count(s, col); _, kl = A.count(s, col + "_prefix", col)
            arm["accuracy"][c] = {"n": n, "correct": k, "acc": acc(n, k), "acc_lenient": acc(n, kl)}
            if paired and col != EVA:
                n, _, x, y = A.pair(s, col, EVA)
                arm["paired_vs_eva"][c] = {"n": n, "arm_minus_eva_pp": round(100 * (x - y) / n, 1), "arm_only": x, "eva_only": y, "mcnemar_p": round(mcnemar(x, y), 4)}
        if not arm["paired_vs_eva"]:
            del arm["paired_vs_eva"]
        out[tag] = arm
    return out


def ablations(A):
    return {"splits": {"test_public": {"arms": arms(A, T.ARMS, True), "holdout": {"cohort": holdout(A, "eva_reason_cohort_holdout")}}}}


def ablations_val(A):
    a = arms(A, (("qwen_rev_direct", "direct_sft"), ("qwen_rev_exh", "full_evidence"), ("qwen_abl_raw", EVA)), False)
    return {"splits": {"val": {"arms": a, "holdout": {"cohort": holdout(A, "eva_reason_cohort_holdout")}}}}


def noimage(A):
    cs = {k: v for k, v in cells().items() if k not in ("L1", "L2")}
    out = {"toolon": {}, "tooloff": {}}
    for name, col in T.STATS_ORDER:
        for mode, a, b in (("toolon", col, col + "_noimg"), ("tooloff", col + "_tooloff", col + "_tooloff_noimg")):
            if a not in A.models or b not in A.models:
                continue
            r = {"cells": {}, "paired": {}}
            for c, s in cs.items():
                k = compare(A, s, a, b)
                r["cells"][c] = {"n": k["n_items"], "normal": k["acc_A"], "no_image": k["acc_B"]}
                if c in ("Overall", "L3"):
                    r["paired"][c] = {"delta_pp": k["delta_pp"], "mcnemar_p": k["item_mcnemar_p_exact"], "normal_only": k["discordant_A_only"], "noimg_only": k["discordant_B_only"]}
            out[mode][name] = r
    return out


def three_way(A, models, pairs, groups, accname, correct):
    out = {"groups": {}}
    for g, s in groups.items():
        d = {"n": A.count(s, EVA)[0], accname: {m: acc(*A.count(s, c)) for m, c in models.items()}, "paired": {}}
        if correct:
            d["correct"] = {m: A.count(s, c)[1] for m, c in models.items()}
        for lab, a, b in pairs:
            k = compare(A, s, models[a], models[b])
            d["paired"][lab] = {"delta_pp": k["delta_pp"], "mcnemar_p": k["item_mcnemar_p_exact"], "discordant": [k["discordant_A_only"], k["discordant_B_only"]]}
        out["groups"][g] = d
    return out


def l3_groups(fam):
    g = {"Overall": (), "L1": ("level=L1",), "L2": ("level=L2",), "L3": ("level=L3",)}
    g.update({fam(f): ("level=L3", f"family={f}") for f in ("Anatomy", "Reasoning", "Presence")})
    return g


def teacher_only(A):
    return three_way(A, {"Teacher-only": "teacher_only", "EVA-Reason": EVA, "One-Shot": "oneshot_selector"},
                     [("Teacher-only vs EVA-Reason", "Teacher-only", "EVA-Reason"), ("Teacher-only vs One-Shot", "Teacher-only", "One-Shot")],
                     l3_groups(lambda f: f"{f} (L3)"), "accuracy_pct", True)


def oneshot(A):
    return three_way(A, {"One-Shot": "oneshot_selector", "EVA-Reason": EVA, "Teacher-only EVA": "teacher_only"},
                     [("EVA-Reason - One-Shot", "EVA-Reason", "One-Shot"), ("Teacher-only EVA - One-Shot", "Teacher-only EVA", "One-Shot")],
                     l3_groups(lambda f: f"{f} (L3)"), "accuracy_pct", True)


def qwen3_full(A):
    g = {k: v for k, v in l3_groups(lambda f: f).items() if k not in ("L1", "L2")}
    out = three_way(A, {"direct": "qwen3vl4b_direct_sft", "required": "qwen3vl4b_static_relevant_evidence", "eva": "qwen3vl4b_eva_reason"},
                    [("EVA vs direct", "eva", "direct"), ("EVA vs required", "eva", "required")], g, "acc", False)
    out["qwen25_reference_acc"] = {k: {"direct": acc(*A.count(s, "direct_sft")), "required": acc(*A.count(s, "static_relevant_evidence")),
                                       "eva": acc(*A.count(s, EVA))} for k, s in g.items()}
    return out


def fewshot_prefix(A):
    l3 = ("level=L3",); out = {"models": {}}
    _, _, g, l = A.pair(l3, EVA + "_prefix", EVA)
    out["models"]["EVA-Reason"] = {"strict": acc(*A.count(l3, EVA)), "prefix": acc(*A.count(l3, EVA + "_prefix")), "format_only_gains": g, "format_only_losses": l}
    out["n_L3"] = A.count(l3, EVA)[0]
    for name, col in (("Claude Sonnet 5", "claude_sonnet_5"), ("Gemini 2.5 Pro", "gemini_2_5_pro"), ("GPT-5.5", "gpt_5_5")):
        for cond, c in (("zero-shot", col), ("3-shot", col + "_3shot")):
            _, _, g, l = A.pair(l3, c + "_prefix", c)
            out["models"][f"{name} | {cond}"] = {"strict": acc(*A.count(l3, c)), "prefix": acc(*A.count(l3, c + "_prefix")), "format_only_gains": g, "format_only_losses": l,
                                                 "eva_minus_model_strict": compare(A, l3, EVA, c), "eva_minus_model_prefix": compare(A, l3, EVA + "_prefix", c + "_prefix")}
    return out


def fewshot_families(A):
    l3 = ("level=L3",); out = {"models": {}}
    for arm, col in (("Claude Sonnet 5", "claude_sonnet_5"), ("Gemini 2.5 Pro", "gemini_2_5_pro"), ("GPT-5.5", "gpt_5_5")):
        n, z = A.count(l3, col); _, t = A.count(l3, col + "_3shot")
        m = {"families": {}, "L3_total": {"n": n, "zero_shot_correct": z, "three_shot_correct": t, "zero_shot_acc": acc(n, z), "three_shot_acc": acc(n, t),
                                          "delta_pp": round(100 * (t - z) / n, 1)}}
        for f in ("Anatomy", "Reasoning", "Presence"):
            n, both, x, y = A.pair(l3 + (f"family={f}",), col + "_3shot", col)
            z, t = both + y, both + x
            m["families"][f] = {"n": n, "zero_shot_correct": z, "three_shot_correct": t, "zero_shot_acc": acc(n, z), "three_shot_acc": acc(n, t),
                                "delta_pp": round(100 * (t - z) / n, 1), "gained_3shot_only": x, "lost_zeroshot_only": y, "mcnemar_p_exact_two_sided": round(mcnemar(x, y), 4)}
        out["models"][arm] = m
    return out


def direct_analysis(A):
    cs = cells(); D, B = "direct_sft", "direct_sft_blank_image"
    out = {"1_eva_vs_direct": {c: compare(A, s, EVA, D) for c, s in cs.items()}}
    out["2_eva_levels"] = {c: dict(zip(("n", "correct"), A.count(cs[c], EVA)), acc=acc(*A.count(cs[c], EVA))) for c in ("L1", "L2", "L3", "Overall")}
    def breakdown(col, field):
        return {v: dict(zip(("n", "correct"), A.count(("level=L1", f"{field}={v}"), col)), acc=acc(*A.count(("level=L1", f"{field}={v}"), col)))
                for v in A.values(("level=L1",), field)}
    out["3_L1_breakdown"] = {m: {"category": breakdown(c, "family"), "cohort": breakdown(c, "cohort")} for m, c in (("direct", D), ("eva", EVA))}
    out["4_direct_blank"] = {"cells": {}, "paired_normal_minus_blank": {}}
    for c, s in cs.items():
        k = compare(A, s, D, B); n, both, x, y = A.pair(s, D, B)
        out["4_direct_blank"]["cells"][c] = {"normal": {"correct": both + x, "n": n, "acc": k["acc_A"]},
                                            "blank": {"correct": both + y, "n": n, "acc": k["acc_B"]}}
        out["4_direct_blank"]["paired_normal_minus_blank"][c] = k
    return out


def unseen(A):
    out = {"splits": {}}
    for split in ("test_public", "val"):
        o = {}
        for f in ("U1", "U2", "U3"):
            n, k = A.count((f"split={split}", f"form={f}"), EVA); o[f] = {"n": n, "correct": k}
        n, k = A.count((f"split={split}",), EVA); o["All"] = {"n": n, "correct": k}
        o["macro_pct"] = round(sum(100 * o[f]["correct"] / o[f]["n"] for f in ("U1", "U2", "U3")) / 3, 1)
        out["splits"][split] = o
    return out


def unseen_direct(A):
    tp = ("split=test_public",); out = {"n": A.count(tp, EVA)[0], "groups": {}}
    for g in ("U1", "U2", "U3", "All"):
        s = tp if g == "All" else tp + (f"form={g}",)
        k = compare(A, s, EVA, "direct_sft")
        out["groups"][g] = {"n": k["n_items"], "acc": {"EVA-Reason": k["acc_A"], "Direct-SFT": k["acc_B"]}, "delta_pp": k["delta_pp"],
                            "mcnemar_p": k["item_mcnemar_p_exact"], "discordant_eva_only_direct_only": [k["discordant_A_only"], k["discordant_B_only"]]}
    return out


def option_order(A):
    groups = {"All (199)": ()}
    groups.update({f: (f"form={f}",) for f in A.values((), "form")})
    groups.update({f"  {q}": (f"question_form={q}",) for q in sorted(A.values((), "question_form"))})
    names = {"eva_reason": "EVA-Reason", "static_relevant_evidence": "Static Relevant-Evidence"}
    out = {"n": A.count((), "eva_reason_original")[0], "groups": {}}
    for g, s in groups.items():
        d = {"n": A.count(s, "eva_reason_original")[0], "acc": {f"{names[m]} {v}": acc(*A.count(s, f"{m}_{v}")) for m in names for v in ("original", "perturbed")}, "paired": {}}
        for lab, a, b in (("EVA − Static (perturbed)", "eva_reason_perturbed", "static_relevant_evidence_perturbed"),
                          ("EVA perturbed − original", "eva_reason_perturbed", "eva_reason_original"),
                          ("Static perturbed − original", "static_relevant_evidence_perturbed", "static_relevant_evidence_original")):
            k = compare(A, s, a, b)
            d["paired"][lab] = {"delta_pp": k["delta_pp"], "mcnemar_p": k["item_mcnemar_p_exact"], "discordant": [k["discordant_A_only"], k["discordant_B_only"]]}
        out["groups"][g] = d
    return out


REPORTS = {"table1": table1, "cluster_stats": cluster_stats, "ablations": ablations, "ablations_val": ablations_val, "noimage": noimage,
           "direct_analysis": direct_analysis, "teacher_only": teacher_only, "oneshot": oneshot, "qwen3_full": qwen3_full, "unseen": unseen,
           "unseen_direct": unseen_direct, "fewshot_prefix": fewshot_prefix, "fewshot_families": fewshot_families, "option_order": option_order}


# ---- export / check -----------------------------------------------------------------------

def export(scores, out):
    out.mkdir(parents=True, exist_ok=True); counts, pairs = [], []
    for csvf in sorted({r[3] for r in T.REPORTS}):
        src = FromScores(scores / csvf); table = csvf[:-4]
        for _, _, fn, f in T.REPORTS:
            if f == csvf:
                REPORTS[fn.__name__](src)
        counts += [(table, s, m, w, n, k) for (s, m, w), (n, k) in sorted(src.counts.items())]
        pairs += [(table, s, a, b, n, both, x, y, n - both - x - y) for (s, a, b), (n, both, x, y) in sorted(src.pairs.items())]
    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["table", "subset", "model", "within", "n", "correct"]); w.writerows(counts)
    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["table", "subset", "model_a", "model_b", "n", "both", "a_only", "b_only", "neither"]); w.writerows(pairs)
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in ("counts.csv", "pairs.csv")))
    print(f"{len(counts)} count rows, {len(pairs)} pair rows -> {out}")


def check(data):
    status, skipped = [], {}
    for _, what, fn, csvf in T.REPORTS:
        slug = re.sub(r"[^a-z0-9]+", "_", what.lower()).strip("_")
        comp = REPORTS[fn.__name__](FromAggregate(data, csvf[:-4]))
        expected = json.loads((ROOT / "scripts" / "expected" / "scores" / f"{slug}.json").read_text())
        n = bad = 0; first = None
        for path, e in T.leaves(expected):
            c = comp
            for k in path:
                c = c.get(k) if isinstance(c, dict) else None
            if c is None:
                last = next((k for k in path if k in NOT_FROM_COUNTS or k == "items_per_subject_L3"), path[-1])
                if last == path[-1] == "holm_p" and "paired" in path:
                    last = "holm_p (over sign-flip p)"
                elif last not in NOT_FROM_COUNTS and last != "items_per_subject_L3":
                    bad += 1; first = first or "/".join(path) + " (not recomputed)"
                skipped[last] = skipped.get(last, 0) + 1
                continue
            n += 1
            if not T.same(c, e):
                bad += 1; first = first or "/".join(path)
        status.append(("PASS" if not bad else "FAIL", what, f"{n} values checked" + (f", {bad} wrong, e.g. {first}" if bad else "")))
    print()
    for s, what, info in status:
        print(f"{s:6s} {what:60s} {info}")
    ok = sum(s == "PASS" for s, _, _ in status)
    print(f"\n{ok}/{len(status)} reports match on every count-based value")
    print("Not checked (needs item and subject rows): " + ", ".join(f"{k} ({v})" for k, v in sorted(skipped.items())))
    return int(ok != len(status))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="scores_aggregate/ directory")
    ap.add_argument("--export", type=Path, help="item-level scores/ directory (private)")
    ap.add_argument("--out", type=Path, default=ROOT / "scores_aggregate")
    a = ap.parse_args()
    if a.export:
        return export(a.export, a.out)
    return check(a.data or ROOT / "scores_aggregate")


if __name__ == "__main__":
    sys.exit(main())
