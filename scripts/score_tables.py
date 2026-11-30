"""Recompute the accuracy and paired statistics of the paper from scores/ alone.

    python scripts/reproduce_tables.py --data scores/

Standard library only; nothing from src/ is imported. Input: scores/test_public_closed.csv
(one row per closed test_public item, one 0/1 column per model, blank = no prediction).
"""
from __future__ import annotations

import csv
import itertools
import math
import random

N_BOOT, N_FLIP = 4000, 20000

EVA = "eva_reason"
TOOLON = [("Claude Sonnet 4.6", "claude_sonnet_4_6"), ("Claude Sonnet 5", "claude_sonnet_5"), ("Claude Opus 5", "claude_opus_5"),
          ("GPT-5.5", "gpt_5_5"), ("Gemini 2.5 Pro", "gemini_2_5_pro"), ("Gemini 2.5 Flash", "gemini_2_5_flash"), ("GPT-4o", "gpt_4o"),
          ("Llama-4 Maverick (open-weight)", "llama_4_maverick"), ("MedGemma-4B-IT (open-weight medical VLM, local)", "medgemma_4b_it")]
STATS_ORDER = [("Claude Sonnet 5", "claude_sonnet_5"), ("Gemini 2.5 Pro", "gemini_2_5_pro"), ("GPT-5.5", "gpt_5_5"),
               ("Claude Sonnet 4.6", "claude_sonnet_4_6"), ("Claude Opus 5", "claude_opus_5"), ("Gemini 2.5 Flash", "gemini_2_5_flash"),
               ("GPT-4o", "gpt_4o"), ("Llama-4 Maverick", "llama_4_maverick"), ("MedGemma-4B-IT", "medgemma_4b_it")]
ARMS = [("qwen_rev_direct", "direct_sft"), ("qwen_rev_direct_blank", "direct_sft_blank_image"), ("qwen_rev_required", "static_relevant_evidence"),
        ("qwen_rev_exh", "full_evidence"), ("qwen_abl_raw_noimg", "eva_reason_noimg"), ("qwen_abl_raw_shuffle", "eva_reason_shuffled_evidence"),
        ("qwen_abl_raw", EVA)]


# ---- statistics -------------------------------------------------------------------------

def mcnemar(b, c):
    """Exact two-sided McNemar p from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def item_boot(ids, a, b, n=N_BOOT):
    """Item-level paired bootstrap 95% CI of the accuracy difference (percentile, seed 0)."""
    rng = random.Random(0); d = [a[i] - b[i] for i in ids]; m = len(d); s = []
    for _ in range(n):
        s.append(sum(d[rng.randrange(m)] for _ in range(m)) / m)
    s.sort(); return 100 * s[int(0.025 * n)], 100 * s[int(0.975 * n)]


def cluster_boot(ids, a, b, cl):
    """Subject-cluster bootstrap 95% CI: resample clusters with replacement (seed 0)."""
    groups = {}
    for i in ids:
        groups.setdefault(cl[i], []).append(a[i] - b[i])
    S = list(groups.values()); rng = random.Random(0); m = len(S); s = []
    for _ in range(N_BOOT):
        tot = n = 0
        for _ in range(m):
            g = S[rng.randrange(m)]; tot += sum(g); n += len(g)
        s.append(tot / n)
    s.sort(); return [round(100 * s[int(0.025 * N_BOOT)], 1), round(100 * s[int(0.975 * N_BOOT)], 1)], m


def sign_flip(ids, a, b, cl):
    """Two-sided paired sign-flip test on per-cluster summed differences (exact if <= 16 clusters)."""
    groups = {}
    for i in ids:
        groups[cl[i]] = groups.get(cl[i], 0) + (a[i] - b[i])
    d = [v for v in groups.values() if v != 0]; T = abs(sum(d)); m = len(d)
    if m == 0:
        return 1.0, "exact", 0
    if m <= 16:
        cnt = sum(1 for sg in itertools.product((1, -1), repeat=m) if abs(sum(s * x for s, x in zip(sg, d))) >= T)
        return cnt / 2 ** m, "exact", m
    rng = random.Random(0); cnt = 0
    for _ in range(N_FLIP):
        if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= T:
            cnt += 1
    return (cnt + 1) / (N_FLIP + 1), "monte-carlo", m


def holm(p):
    order = sorted(range(len(p)), key=lambda i: p[i]); adj = [None] * len(p); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i])); adj[i] = run
    return adj


def compare(ids, a, b, cl):
    x = sum(1 for i in ids if a[i] and not b[i]); y = sum(1 for i in ids if b[i] and not a[i])
    lo, hi = item_boot(ids, a, b); cci, m = cluster_boot(ids, a, b, cl); p, kind, mnz = sign_flip(ids, a, b, cl)
    return {"n_items": len(ids), "n_subjects": m, "acc_A": acc(ids, a), "acc_B": acc(ids, b),
            "delta_pp": round(100 * (sum(a[i] for i in ids) - sum(b[i] for i in ids)) / len(ids), 1),
            "discordant_A_only": x, "discordant_B_only": y, "item_mcnemar_p_exact": mcnemar(x, y), "item_boot_ci95": [round(lo, 1), round(hi, 1)],
            "subject_boot_ci95": cci, "subject_signflip_p": p, "subject_signflip_method": kind, "n_subjects_with_nonzero_diff": mnz}


def acc(ids, a):
    return round(100 * sum(a[i] for i in ids) / len(ids), 1)


# ---- data -------------------------------------------------------------------------------

class Scores:
    def __init__(self, path):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        self.ids = [r["item_id"] for r in rows]
        self.cluster = {r["item_id"]: r["cluster_id"] for r in rows}
        self.level = {r["item_id"]: r.get("level") for r in rows}
        self.family = {r["item_id"]: r.get("family") for r in rows}
        self.cohort = {r["item_id"]: r.get("cohort") for r in rows}
        self.form = {r["item_id"]: r.get("form") for r in rows}
        self.split = {r["item_id"]: r.get("split") for r in rows}
        self.question_form = {r["item_id"]: r.get("question_form") for r in rows}
        meta = {"item_id", "cohort", "cluster_id", "level", "family", "form", "split", "question_form"}
        self.cols = {c: {r["item_id"]: int(r[c]) for r in rows if r[c] != ""} for c in rows[0] if c not in meta}

    def cells(self, ids=None, extra=True):
        ids = self.ids if ids is None else ids
        l3 = [i for i in ids if self.level[i] == "L3"]
        out = {"Overall": ids, "L1": [i for i in ids if self.level[i] == "L1"], "L2": [i for i in ids if self.level[i] == "L2"], "L3": l3}
        if extra:
            for f in ("Anatomy", "Reasoning", "Presence"):
                out[f"{f}-L3"] = [i for i in l3 if self.family[i] == f]
        return out


# ---- reports ----------------------------------------------------------------------------

def table1(S):
    out = {"models": {}}
    E, EL = S.cols[EVA], S.cols[EVA + "_prefix"]
    for name, col in TOOLON + [("EVA-Reason (3B, local)", EVA)]:
        A, AL = S.cols[col], S.cols[col + "_prefix"]
        m = {"accuracy": {}, "lenient": {}, "paired_vs_ref": {}, "paired_vs_ref_lenient": {}}
        for c, ids in S.cells().items():
            ids = [i for i in ids if i in A]
            m["accuracy"][c] = {"n": len(ids), "correct": sum(A[i] for i in ids), "acc": acc(ids, A)}
            m["lenient"][c] = {"n": len(ids), "acc": acc(ids, AL)}
            if col != EVA:
                for key, a, b in (("paired_vs_ref", A, E), ("paired_vs_ref_lenient", AL, EL)):
                    x = sum(1 for i in ids if a[i] and not b[i]); y = sum(1 for i in ids if b[i] and not a[i]); lo, hi = item_boot(ids, a, b)
                    m[key][c] = {"n": len(ids), "model_minus_ref_pp": round(100 * (sum(a[i] for i in ids) - sum(b[i] for i in ids)) / len(ids), 1),
                                 "ci95": [round(lo, 1), round(hi, 1)], "model_wins": x, "ref_wins": y, "mcnemar_p": round(mcnemar(x, y), 4)}
        if col == EVA:
            del m["paired_vs_ref"], m["paired_vs_ref_lenient"]
        out["models"][name] = m
    return out


def cluster_stats(S):
    cells = {k: v for k, v in S.cells(extra=False).items() if k in ("Overall", "L3")}
    out = {"eva_vs_toolon": {}, "toolon_vs_tooloff": {}, "holm": {}, "cells_n": {k: len(v) for k, v in cells.items()},
           "n_subjects": {k: len({S.cluster[i] for i in v}) for k, v in cells.items()}}
    per = {}
    for i in cells["L3"]:
        per[S.cluster[i]] = per.get(S.cluster[i], 0) + 1
    out["items_per_subject_L3"] = {"mean": round(sum(per.values()) / len(per), 2), "max": max(per.values()), "n_subjects": len(per)}
    E = S.cols[EVA]
    for name, col in STATS_ORDER:
        M = S.cols[col]
        out["eva_vs_toolon"][name] = {c: drop_method(compare([i for i in ids if i in M and i in E], E, M, S.cluster)) for c, ids in cells.items()}
        if col + "_tooloff" in S.cols:
            ON, OFF = S.cols[col], S.cols[col + "_tooloff"]
            out["toolon_vs_tooloff"][name] = {c: drop_method(compare([i for i in ids if i in ON and i in OFF], ON, OFF, S.cluster)) for c, ids in cells.items()}
    for c in cells:
        names = [n for n, _ in STATS_ORDER]
        raw = [out["eva_vs_toolon"][n][c]["item_mcnemar_p_exact"] for n in names]
        out["holm"][c] = {n: {"delta_pp": out["eva_vs_toolon"][n][c]["delta_pp"], "raw_p": r, "holm_p": h} for n, r, h in zip(names, raw, holm(raw))}
    return out


def drop_method(d):
    d = dict(d); d.pop("subject_signflip_method", None); return d


def ablations(S):
    out = {"splits": {"test_public": {"arms": {}, "holdout": {}}}}
    sp = out["splits"]["test_public"]
    E = S.cols[EVA]; cells = S.cells()
    for tag, col in ARMS:
        A, AL = S.cols[col], S.cols[col + "_prefix"]
        arm = {"accuracy": {}, "paired_vs_eva": {}}
        for c, ids in cells.items():
            ids = [i for i in ids if i in A]
            arm["accuracy"][c] = {"n": len(ids), "correct": sum(A[i] for i in ids), "acc": acc(ids, A), "acc_lenient": acc(ids, AL)}
            if col != EVA:
                x = sum(1 for i in ids if A[i] and not E[i]); y = sum(1 for i in ids if E[i] and not A[i]); lo, hi = item_boot(ids, A, E)
                arm["paired_vs_eva"][c] = {"n": len(ids), "arm_minus_eva_pp": round(100 * (sum(A[i] for i in ids) - sum(E[i] for i in ids)) / len(ids), 1),
                                           "ci95": [round(lo, 1), round(hi, 1)], "arm_only": x, "eva_only": y, "mcnemar_p": round(mcnemar(x, y), 4)}
        if col == EVA:
            del arm["paired_vs_eva"]
        sp["arms"][tag] = arm
    ho = [i for i in S.ids if S.cohort[i] == "ABCD"]
    sub = {"held-out items (all closed)": ho, "held-out L3": [i for i in ho if S.level[i] == "L3"]}
    for f in ("Anatomy", "Reasoning", "Presence"):
        sub[f"held-out {f}-L3"] = [i for i in ho if S.level[i] == "L3" and S.family[i] == f]
    sub["held-out L1"] = [i for i in ho if S.level[i] == "L1"]; sub["held-out L2"] = [i for i in ho if S.level[i] == "L2"]
    sub["rest-of-split L3 (non-held-out cohorts)"] = [i for i in S.ids if S.level[i] == "L3" and S.cohort[i] != "ABCD"]
    H = S.cols["eva_reason_cohort_holdout"]
    blk = {"arm": {"accuracy": {}}, "eva_reference": {"accuracy": {}}}
    for c, ids in sub.items():
        h = [i for i in ids if i in H]
        if h:
            blk["arm"]["accuracy"][c] = {"n": len(h), "correct": sum(H[i] for i in h), "acc": acc(h, H)}
        blk["eva_reference"]["accuracy"][c] = {"n": len(ids), "correct": sum(E[i] for i in ids), "acc": acc(ids, E)}
    sp["holdout"]["cohort"] = blk
    return out


def noimage(S):
    cells = {k: v for k, v in S.cells().items() if k not in ("L1", "L2")}
    out = {"toolon": {}, "tooloff": {}}
    for name, col in STATS_ORDER:
        for mode, a_col, b_col in (("toolon", col, col + "_noimg"), ("tooloff", col + "_tooloff", col + "_tooloff_noimg")):
            if a_col not in S.cols or b_col not in S.cols:
                continue
            N, I = S.cols[a_col], S.cols[b_col]
            r = {"cells": {}, "paired": {}}
            for c, ids in cells.items():
                ids2 = [i for i in ids if i in N and i in I]
                r["cells"][c] = {"n": len(ids2), "normal": acc(ids2, N), "no_image": acc(ids2, I)}
                if c in ("Overall", "L3"):
                    k = compare(ids2, N, I, S.cluster)
                    r["paired"][c] = {"delta_pp": k["delta_pp"], "item_ci95": k["item_boot_ci95"], "mcnemar_p": k["item_mcnemar_p_exact"],
                                      "normal_only": k["discordant_A_only"], "noimg_only": k["discordant_B_only"], "subject_ci95": k["subject_boot_ci95"],
                                      "subject_signflip_p": k["subject_signflip_p"], "n_subjects": k["n_subjects"]}
            out[mode][name] = r
    return out


def three_way(S, models, pairs, names):
    """Accuracy per group plus Holm over the sign-flip p of each pair (teacher-only, One-Shot, Qwen3 reports)."""
    groups = {"Overall": S.ids, "L1": S.cells()["L1"], "L2": S.cells()["L2"], "L3": S.cells()["L3"]}
    for f in ("Anatomy", "Reasoning", "Presence"):
        groups[names["fam"](f)] = [i for i in S.cells()["L3"] if S.family[i] == f]
    out = {"groups": {}}
    for g, mem in groups.items():
        if g not in names["groups"]:
            continue
        d = {"n": len(mem), names["acc"]: {m: acc(mem, S.cols[c]) for m, c in models.items()}, "paired": {}}
        if names.get("correct"):
            d["correct"] = {m: sum(S.cols[c][i] for i in mem) for m, c in models.items()}
        cs = {lab: compare(mem, S.cols[models[a]], S.cols[models[b]], S.cluster) for lab, a, b in pairs}
        for (lab, c), hp in zip(cs.items(), holm([c["subject_signflip_p"] for c in cs.values()])):
            d["paired"][lab] = {"delta_pp": c["delta_pp"], names["ci"]: c["subject_boot_ci95"], "signflip_p": c["subject_signflip_p"],
                                "mcnemar_p": c["item_mcnemar_p_exact"], "holm_p": hp, "discordant": [c["discordant_A_only"], c["discordant_B_only"]]}
        out["groups"][g] = d
    return out


def teacher_only(S):
    return three_way(S, {"Teacher-only": "teacher_only", "EVA-Reason": EVA, "One-Shot": "oneshot_selector"},
                     [("Teacher-only vs EVA-Reason", "Teacher-only", "EVA-Reason"), ("Teacher-only vs One-Shot", "Teacher-only", "One-Shot")],
                     {"fam": lambda f: f"{f} (L3)", "acc": "accuracy_pct", "ci": "subject_ci95", "correct": True,
                      "groups": {"Overall", "L1", "L2", "L3", "Anatomy (L3)", "Reasoning (L3)", "Presence (L3)"}})


def oneshot(S):
    return three_way(S, {"One-Shot": "oneshot_selector", "EVA-Reason": EVA, "Teacher-only EVA": "teacher_only"},
                     [("EVA-Reason - One-Shot", "EVA-Reason", "One-Shot"), ("Teacher-only EVA - One-Shot", "Teacher-only EVA", "One-Shot")],
                     {"fam": lambda f: f"{f} (L3)", "acc": "accuracy_pct", "ci": "subject_ci95", "correct": True,
                      "groups": {"Overall", "L1", "L2", "L3", "Anatomy (L3)", "Reasoning (L3)", "Presence (L3)"}})


def qwen3(S):
    return three_way(S, {"direct": "qwen3vl4b_direct_sft", "required": "qwen3vl4b_static_relevant_evidence", "eva": "qwen3vl4b_eva_reason"},
                     [("EVA vs direct", "eva", "direct"), ("EVA vs required", "eva", "required")],
                     {"fam": lambda f: f, "acc": "acc", "ci": "ci95", "groups": {"Overall", "L3", "Anatomy", "Reasoning", "Presence"}})


def qwen3_full(S):
    out = qwen3(S); cells = S.cells()
    ref = {"Overall": cells["Overall"], "L3": cells["L3"], "Anatomy": cells["Anatomy-L3"], "Reasoning": cells["Reasoning-L3"], "Presence": cells["Presence-L3"]}
    out["qwen25_reference_acc"] = {g: {"direct": acc(ids, S.cols["direct_sft"]), "required": acc(ids, S.cols["static_relevant_evidence"]), "eva": acc(ids, S.cols[EVA])}
                                   for g, ids in ref.items()}
    return out


def fewshot_prefix(S):
    l3 = S.cells()["L3"]; out = {"models": {}}
    E, EL = S.cols[EVA], S.cols[EVA + "_prefix"]
    out["models"]["EVA-Reason"] = {"strict": acc(l3, E), "prefix": acc(l3, EL), "format_only_gains": sum(1 for i in l3 if EL[i] and not E[i]),
                                   "format_only_losses": sum(1 for i in l3 if E[i] and not EL[i])}
    out["n_L3"] = len(l3)
    for name, col in (("Claude Sonnet 5", "claude_sonnet_5"), ("Gemini 2.5 Pro", "gemini_2_5_pro"), ("GPT-5.5", "gpt_5_5")):
        for cond, c in (("zero-shot", col), ("3-shot", col + "_3shot")):
            A, AL = S.cols[c], S.cols[c + "_prefix"]
            m = {"strict": acc(l3, A), "prefix": acc(l3, AL),
                 "format_only_gains": sum(1 for i in l3 if AL[i] and not A[i]), "format_only_losses": sum(1 for i in l3 if A[i] and not AL[i]),
                 "eva_minus_model_strict": compare(l3, E, A, S.cluster), "eva_minus_model_prefix": compare(l3, EL, AL, S.cluster)}
            out["models"][f"{name} | {cond}"] = m
    return out


def fewshot_families(S):
    l3 = S.cells()["L3"]; out = {"models": {}}
    for arm, col in (("Claude Sonnet 5", "claude_sonnet_5"), ("Gemini 2.5 Pro", "gemini_2_5_pro"), ("GPT-5.5", "gpt_5_5")):
        Z, F = S.cols[col], S.cols[col + "_3shot"]; m = {"families": {}}
        z = sum(Z[i] for i in l3); t = sum(F[i] for i in l3)
        m["L3_total"] = {"n": len(l3), "zero_shot_correct": z, "three_shot_correct": t, "zero_shot_acc": acc(l3, Z), "three_shot_acc": acc(l3, F),
                         "delta_pp": round(100 * (t - z) / len(l3), 1)}
        for f in ("Anatomy", "Reasoning", "Presence"):
            ids = [i for i in l3 if S.family[i] == f and i in Z and i in F]
            z = sum(Z[i] for i in ids); t = sum(F[i] for i in ids)
            m["families"][f] = {"n": len(ids), "zero_shot_correct": z, "three_shot_correct": t, "zero_shot_acc": acc(ids, Z), "three_shot_acc": acc(ids, F),
                                "delta_pp": round(100 * (t - z) / len(ids), 1), "gained_3shot_only": sum(1 for i in ids if F[i] and not Z[i]),
                                "lost_zeroshot_only": sum(1 for i in ids if Z[i] and not F[i]),
                                "mcnemar_p_exact_two_sided": round(mcnemar(sum(1 for i in ids if F[i] and not Z[i]), sum(1 for i in ids if Z[i] and not F[i])), 4)}
        out["models"][arm] = m
    return out


def direct_analysis(S):
    cells = {k: v for k, v in S.cells().items()}
    E, D, B = S.cols[EVA], S.cols["direct_sft"], S.cols["direct_sft_blank_image"]
    out = {"1_eva_vs_direct": {c: drop_method(compare(ids, E, D, S.cluster)) for c, ids in cells.items()}}
    out["2_eva_levels"] = {c: {"correct": sum(E[i] for i in cells[c]), "n": len(cells[c]), "acc": acc(cells[c], E)} for c in ("L1", "L2", "L3", "Overall")}
    def breakdown(A, ids, key):
        g = {}
        for i in ids:
            g.setdefault(key[i], []).append(i)
        return {k: {"correct": sum(A[i] for i in v), "n": len(v), "acc": acc(v, A)} for k, v in g.items()}
    out["3_L1_breakdown"] = {m: {"category": breakdown(A, cells["L1"], S.family), "cohort": breakdown(A, cells["L1"], S.cohort)} for m, A in (("direct", D), ("eva", E))}
    out["4_direct_blank"] = {"cells": {c: {"normal": {"correct": sum(D[i] for i in ids), "n": len(ids), "acc": acc(ids, D)},
                                           "blank": {"correct": sum(B[i] for i in ids), "n": len(ids), "acc": acc(ids, B)}} for c, ids in cells.items()},
                             "paired_normal_minus_blank": {c: drop_method(compare(ids, D, B, S.cluster)) for c, ids in cells.items()}}
    return out


def ablations_val(V):
    out = {"splits": {"val": {"arms": {}, "holdout": {}}}}
    sp = out["splits"]["val"]; E = V.cols[EVA]
    for tag, col in (("qwen_rev_direct", "direct_sft"), ("qwen_rev_exh", "full_evidence"), ("qwen_abl_raw", EVA)):
        A, AL = V.cols[col], V.cols[col + "_prefix"]
        sp["arms"][tag] = {"accuracy": {c: {"n": len([i for i in ids if i in A]), "correct": sum(A[i] for i in ids if i in A), "acc": acc([i for i in ids if i in A], A),
                                           "acc_lenient": acc([i for i in ids if i in A], AL)} for c, ids in V.cells().items()}}
    ho = [i for i in V.ids if V.cohort[i] == "ABCD"]; H = V.cols["eva_reason_cohort_holdout"]
    sub = {"held-out items (all closed)": ho, "held-out L3": [i for i in ho if V.level[i] == "L3"], "held-out L1": [i for i in ho if V.level[i] == "L1"],
           "held-out L2": [i for i in ho if V.level[i] == "L2"], "rest-of-split L3 (non-held-out cohorts)": [i for i in V.ids if V.level[i] == "L3" and V.cohort[i] != "ABCD"]}
    for f in ("Anatomy", "Reasoning", "Presence"):
        sub[f"held-out {f}-L3"] = [i for i in ho if V.level[i] == "L3" and V.family[i] == f]
    blk = {"arm": {"accuracy": {}}, "eva_reference": {"accuracy": {}}}
    for c, ids in sub.items():
        h = [i for i in ids if i in H]
        if h:
            blk["arm"]["accuracy"][c] = {"n": len(h), "correct": sum(H[i] for i in h), "acc": acc(h, H)}
        blk["eva_reference"]["accuracy"][c] = {"n": len(ids), "correct": sum(E[i] for i in ids), "acc": acc(ids, E)}
    sp["holdout"]["cohort"] = blk
    return out


def unseen(U):
    out = {"splits": {}}
    for split in ("test_public", "val"):
        ids = [i for i in U.ids if U.split[i] == split]; E = U.cols[EVA]; o = {}
        for f in ("U1", "U2", "U3"):
            g = [i for i in ids if U.form[i] == f]
            o[f] = {"n": len(g), "correct": sum(E[i] for i in g)}
        o["All"] = {"n": len(ids), "correct": sum(E[i] for i in ids)}
        o["macro_pct"] = round(sum(100 * o[f]["correct"] / o[f]["n"] for f in ("U1", "U2", "U3")) / 3, 1)
        out["splits"][split] = o
    return out


def unseen_direct(U):
    ids = [i for i in U.ids if U.split[i] == "test_public"]; E, D = U.cols[EVA], U.cols["direct_sft"]; out = {"n": len(ids), "groups": {}}
    for g in ("U1", "U2", "U3", "All"):
        mem = ids if g == "All" else [i for i in ids if U.form[i] == g]
        c = compare(mem, E, D, U.cluster)
        out["groups"][g] = {"n": len(mem), "acc": {"EVA-Reason": acc(mem, E), "Direct-SFT": acc(mem, D)}, "delta_pp": c["delta_pp"], "ci95": c["subject_boot_ci95"],
                            "signflip_p": c["subject_signflip_p"], "mcnemar_p": c["item_mcnemar_p_exact"],
                            "discordant_eva_only_direct_only": [c["discordant_A_only"], c["discordant_B_only"]]}
    return out




def option_order(O):
    ids = O.ids; forms = sorted({O.form[i] for i in ids})
    groups = {"All (199)": ids, **{f: [i for i in ids if O.form[i] == f] for f in forms},
              **{f"  {q}": [i for i in ids if O.question_form[i] == q] for q in sorted({O.question_form[i] for i in ids})}}
    names = {"eva_reason": "EVA-Reason", "static_relevant_evidence": "Static Relevant-Evidence"}
    out = {"n": len(ids), "groups": {}}
    for g, mem in groups.items():
        d = {"n": len(mem), "acc": {f"{names[m]} {v}": acc(mem, O.cols[f"{m}_{v}"]) for m in names for v in ("original", "perturbed")}}
        C = lambda m, v: O.cols[f"{m}_{v}"]
        cs = {"EVA − Static (perturbed)": compare(mem, C("eva_reason", "perturbed"), C("static_relevant_evidence", "perturbed"), O.cluster),
              "EVA perturbed − original": compare(mem, C("eva_reason", "perturbed"), C("eva_reason", "original"), O.cluster),
              "Static perturbed − original": compare(mem, C("static_relevant_evidence", "perturbed"), C("static_relevant_evidence", "original"), O.cluster)}
        hp = holm([c["subject_signflip_p"] for c in cs.values()])
        d["paired"] = {k: {"delta_pp": c["delta_pp"], "ci95": c["subject_boot_ci95"], "signflip_p": c["subject_signflip_p"], "mcnemar_p": c["item_mcnemar_p_exact"],
                           "holm_p_3": p, "discordant": [c["discordant_A_only"], c["discordant_B_only"]]} for (k, c), p in zip(cs.items(), hp)}
        out["groups"][g] = d
    return out


TEST, VAL, UNSEEN, OPT = "test_public_closed.csv", "val_closed.csv", "unseen_forms.csv", "option_order.csv"
REPORTS = [
    ("frontier_test_public.json", "Table 1, Tool-ON comparison", table1, TEST),
    ("rev/cluster_stats.json", "Subject-cluster CIs, sign-flip, Holm", cluster_stats, TEST),
    ("rev/ablations.json", "Matched controls, visual-input checks, cohort holdout (test)", ablations, TEST),
    ("rev/ablations.json", "Matched controls and cohort holdout (VAL)", ablations_val, VAL),
    ("rev/noimage_sensitivity.json", "Visual-input sensitivity", noimage, TEST),
    ("rev/rev_direct_sft_matched_analysis.json", "Direct-SFT analysis", direct_analysis, TEST),
    ("rev/eva_teacher_only/results.json", "Teacher-only training data", teacher_only, TEST),
    ("rev/oneshot_final/report.json", "One-Shot Selector", oneshot, TEST),
    ("rev/qwen3_backbone/results.json", "Qwen3-VL-4B backbone", qwen3_full, TEST),
    ("rev/unseen_forms_final/report.json", "Unseen question forms (EVA-Reason)", unseen, UNSEEN),
    ("rev/unseen_forms_direct_sft/results.json", "Unseen question forms (Direct-SFT)", unseen_direct, UNSEEN),
    ("rev/fewshot_prefix/results.json", "Three-shot frontier models, option-prefix scoring", fewshot_prefix, TEST),
    ("rev/fewshot_families.json", "Few-shot results by question family", fewshot_families, TEST),
    ("rev/option_composition/results.json", "Option-order perturbation", option_order, OPT),
]


# ---- comparison ---------------------------------------------------------------------------

def leaves(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, path + (k,))
    else:
        yield path, o


def same(c, e):
    if isinstance(e, list) and isinstance(c, list):
        return len(c) == len(e) and all(same(x, y) for x, y in zip(c, e))
    if isinstance(e, bool) or isinstance(c, bool) or isinstance(e, str):
        return c == e
    if isinstance(e, (int, float)) and isinstance(c, (int, float)):
        return math.isclose(c, e, rel_tol=1e-9, abs_tol=1e-9)
    return c == e


def check(computed, expected):
    """Every expected leaf must be recomputed and equal; returns (n_checked, list of mismatches)."""
    bad, n = [], 0
    for path, e in leaves(expected):
        c = computed
        for k in path:
            c = c.get(k) if isinstance(c, dict) else None
        n += 1
        if c is None or not same(c, e):
            bad.append(("/".join(map(str, path)), e, c))
    return n, bad
