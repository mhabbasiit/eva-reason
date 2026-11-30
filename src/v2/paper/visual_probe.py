#!/usr/bin/env python
"""Visual-token probe on the capacity-v2 set.

    python src/v2/paper/visual_probe.py extract  --model qwen     --device cuda:0
    python src/v2/paper/visual_probe.py extract  --model medgemma --device cuda:1
    python src/v2/paper/visual_probe.py generate --model qwen     --device cuda:0
    python src/v2/paper/visual_probe.py generate --model medgemma --device cuda:1
    python src/v2/paper/visual_probe.py probe
    python src/v2/paper/visual_probe.py report
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTD = ROOT / "results/v2/paper/visual_probe"; OUTD.mkdir(parents=True, exist_ok=True)
PAN = ROOT / "data/imagefirst/roi_panels"
CACHE = os.environ.get("HF_CACHE_DIR")  # None -> default Hugging Face cache
CLASSES = ("LOW", "NORMAL", "HIGH"); IDX = {c: i for i, c in enumerate(CLASSES)}
MODELS = {"qwen": ("Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"),
          "medgemma": ("google/medgemma-4b-it", "290cda5eeccb")}
FORMS = ("tiles12", "sheet")
SYSTEM_GEN = ("You are an expert neuroimaging analyst. You are shown MRI slices through the lateral ventricles of one subject "
              "from the HCP Young Adult cohort. Judge the lateral ventricular volume relative to age- and sex-matched norms.")
Q_GEN = ("Subject context: cohort HCP-YA, age {age:.0f} years, sex {sex}.\n\n"
         "Relative to normative expectation for this age and sex, is the bilateral lateral ventricular volume LOW, NORMAL, or HIGH?\n"
         "Answer with exactly one word: LOW, NORMAL, or HIGH.")


def subjects(check_files=True):
    r1 = json.loads((ROOT / "manifests/r1_representation_v1.json").read_text())["subjects"]["R1V"]
    oof = json.loads((ROOT / "results/capacity_v2.json").read_text())["results"]["A_R1V"]["oof"]
    assert [x["subject"] for x in oof] == [s["subject"] for s in r1]
    cap = {s["subject"]: s for s in json.loads((ROOT / "manifests/capacity_hcpya_v1.json").read_text())["subjects"]}
    rows = []
    for s, o in zip(r1, oof):
        d = PAN / s["panel_stem"]; m = json.loads((d / "panel.json").read_text())
        tiles = [str(d / Path(p).name) for p in m["tile_paths"]]
        rows.append({"subject": s["subject"], "label": s["label"], "y": IDX[s["label"]], "fold": int(o["fold"]), "cnn_oof": o["oof_prediction"],
                     "stem": s["panel_stem"], "tiles": tiles, "sheet": str(d / f"{s['panel_stem']}_contactsheet.png"),
                     "age": cap[s["subject"]]["age"], "sex": cap[s["subject"]]["sex"]})
    assert not check_files or (all(Path(t).exists() for r in rows for t in r["tiles"]) and all(Path(r["sheet"]).exists() for r in rows))
    return rows


def images_for(r, form):
    from PIL import Image
    paths = r["tiles"] if form == "tiles12" else [r["sheet"]]
    return [Image.open(p).convert("RGB") for p in paths]


def load_model(name, device):
    import torch
    mid, rev = MODELS[name]
    if name == "qwen":
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained(mid, revision=rev, cache_dir=CACHE)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, revision=rev, cache_dir=CACHE, torch_dtype=torch.bfloat16, device_map=device)
    else:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(mid, revision=rev, cache_dir=CACHE)
        model = AutoModelForImageTextToText.from_pretrained(mid, revision=rev, cache_dir=CACHE, torch_dtype=torch.bfloat16, device_map=device)
    model.eval(); return model, proc


def build_inputs(name, proc, images, text, device, system=None):
    import torch
    if name == "qwen":
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
        msgs = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) + [{"role": "user", "content": content}]
        t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return proc(text=[t], images=images, padding=True, return_tensors="pt").to(device)
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
    msgs = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) + [{"role": "user", "content": content}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(device, dtype=torch.bfloat16)


def extract(a):
    import torch
    rows = subjects(); model, proc = load_model(a.model, a.device)
    grab = {}
    if a.model == "qwen":
        proj = model.visual.merger; img_tok = model.config.image_token_id; L = model.config.num_hidden_layers
    else:
        proj = model.multi_modal_projector; img_tok = model.config.image_token_index; L = model.config.text_config.num_hidden_layers
    def hook(m, inp, out):
        x = inp[0]; grab["pre"] = x.float().reshape(-1, x.shape[-1]).mean(0).cpu().numpy()
        y = out[0] if isinstance(out, tuple) else out; grab["post"] = y.float().reshape(-1, y.shape[-1]).mean(0).cpu().numpy()
    h = proj.register_forward_hook(hook)
    mid = L // 2
    for form in FORMS:
        feats = collections.defaultdict(list); t0 = time.time()
        for k, r in enumerate(rows):
            ims = images_for(r, form)
            inp = build_inputs(a.model, proc, ims, "Describe the ventricles.", a.device)
            with torch.no_grad():
                out = model(**inp, output_hidden_states=True)
            ids = inp["input_ids"][0]; pos = (ids == img_tok).nonzero().flatten()
            assert len(pos) > 0
            hs = out.hidden_states
            feats["vision_pre_projector"].append(grab["pre"]); feats["post_projector"].append(grab["post"])
            feats[f"llm_layer{mid}"].append(hs[mid][0, pos].float().mean(0).cpu().numpy())
            feats[f"llm_layer{L}"].append(hs[L][0, pos].float().mean(0).cpu().numpy())
            if k % 50 == 0:
                print(f"{a.model} {form} {k}/{len(rows)} n_img_tokens={len(pos)} ({time.time()-t0:.0f}s)", flush=True)
        np.savez(OUTD / f"feat_{a.model}_{form}.npz", subjects=np.array([r["subject"] for r in rows]), n_layers=L,
                 **{k: np.stack(v) for k, v in feats.items()})
        print("saved", OUTD / f"feat_{a.model}_{form}.npz", {k: np.stack(v).shape for k, v in feats.items()}, flush=True)
    h.remove()


def generate(a):
    import torch
    rows = subjects(); model, proc = load_model(a.model, a.device)
    outp = OUTD / f"gen_{a.model}.jsonl"; done = set()
    if outp.exists():
        done = {json.loads(l)["key"] for l in outp.open()}
    with outp.open("a") as fh:
        for form in FORMS:
            for k, r in enumerate(rows):
                key = f"{form}|{r['subject']}"
                if key in done:
                    continue
                inp = build_inputs(a.model, proc, images_for(r, form), Q_GEN.format(age=r["age"], sex=r["sex"]), a.device, system=SYSTEM_GEN)
                with torch.no_grad():
                    g = model.generate(**inp, max_new_tokens=16, do_sample=False)
                txt = proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
                m = re.search(r"\b(LOW|NORMAL|HIGH)\b", txt.upper()); pred = m.group(1) if m else None
                fh.write(json.dumps({"key": key, "form": form, "subject": r["subject"], "gold": r["label"], "raw": txt, "pred": pred}) + "\n"); fh.flush()
                if k % 50 == 0:
                    print(f"{a.model} gen {form} {k}/{len(rows)} -> {txt!r}", flush=True)


def bal_acc(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(3) if np.any(y == c)]))


def macro_f1(y, p):
    f = []
    for c in range(3):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f))


def probe_oof(X, y, fold):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.full(len(y), -1); chosen = []
    for k in sorted(set(fold)):
        te = fold == k; tr = ~te
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
        gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]}, scoring="balanced_accuracy",
                          cv=StratifiedKFold(5, shuffle=True, random_state=1234), n_jobs=4)
        gs.fit(X[tr], y[tr]); oof[te] = gs.predict(X[te]); chosen.append(gs.best_params_["logisticregression__C"])
    return oof, chosen


def boot_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed); m = len(y); s = []
    for _ in range(n):
        i = rng.integers(0, m, m); s.append(bal_acc(y[i], p[i]))
    s.sort(); return [round(s[int(.025 * n)], 3), round(s[int(.975 * n)], 3)]


def probe(a):
    rows = subjects(); y = np.array([r["y"] for r in rows]); fold = np.array([r["fold"] for r in rows])
    res = {"n": len(rows), "per_class": dict(collections.Counter(r["label"] for r in rows)), "folds": dict(collections.Counter(fold.tolist())), "rows": {}}
    cnn = np.array([IDX[r["cnn_oof"]] for r in rows])
    res["rows"]["CNN (capacity v2, trained end-to-end on the 12 tiles)"] = {"bal_acc": round(bal_acc(y, cnn), 4), "macro_f1": round(macro_f1(y, cnn), 4), "ci95": boot_ci(y, cnn), "source": "results/capacity_v2.json A_R1V oof"}
    cv2 = json.loads((ROOT / "results/capacity_v2.json").read_text())["results"]
    for key, name in (("E_icv_ventricle", "ICV-only control (capacity v2)"), ("B_R0_ventricle", "CNN on R0 whole-brain 10-tile panels (capacity v2)")):
        o = cv2[key]["oof"]; sub = {x["subject"]: IDX[x["oof_prediction"]] for x in o}
        p = np.array([sub[r["subject"]] for r in rows]); res["rows"][name] = {"bal_acc": round(bal_acc(y, p), 4), "macro_f1": round(macro_f1(y, p), 4), "ci95": boot_ci(y, p), "source": f"results/capacity_v2.json {key} oof"}
    for name in MODELS:
        for form in FORMS:
            f = OUTD / f"feat_{name}_{form}.npz"
            if not f.exists():
                continue
            z = np.load(f); assert list(z["subjects"]) == [r["subject"] for r in rows]
            for pt in [k for k in z.files if k not in ("subjects", "n_layers")]:
                X = z[pt].astype(np.float64); oof, C = probe_oof(X, y, fold)
                conf = [[int(np.sum((y == i) & (oof == j))) for j in range(3)] for i in range(3)]
                res["rows"][f"{name} | {form} | linear probe on {pt} (d={X.shape[1]})"] = {
                    "bal_acc": round(bal_acc(y, oof), 4), "macro_f1": round(macro_f1(y, oof), 4), "ci95": boot_ci(y, oof), "confusion": conf,
                    "per_fold_bal_acc": [round(bal_acc(y[fold == k], oof[fold == k]), 3) for k in sorted(set(fold))], "C_per_fold": C, "dim": int(X.shape[1])}
                print(name, form, pt, res["rows"][f"{name} | {form} | linear probe on {pt} (d={X.shape[1]})"]["bal_acc"], flush=True)
        g = OUTD / f"gen_{name}.jsonl"
        if g.exists():
            G = {}
            for l in g.open():
                d = json.loads(l); G[d["key"]] = d
            for form in FORMS:
                P = [G.get(f"{form}|{r['subject']}") for r in rows]
                if not all(P):
                    continue
                pred = np.array([IDX[d["pred"]] if d["pred"] else -1 for d in P]); ok = pred >= 0
                res["rows"][f"{name} | {form} | direct generation (3-way question, greedy)"] = {
                    "bal_acc": round(bal_acc(y, pred), 4), "macro_f1": round(macro_f1(y, pred), 4), "ci95": boot_ci(y, pred),
                    "parse_rate": round(float(ok.mean()), 3), "pred_distribution": dict(collections.Counter(d["pred"] for d in P)),
                    "confusion": [[int(np.sum((y == i) & (pred == j))) for j in range(3)] for i in range(3)]}
    (ROOT / "results/v2/paper/visual_probe.json").write_text(json.dumps(res, indent=1) + "\n")
    report(a)


def report(a):
    res = json.loads((ROOT / "results/v2/paper/visual_probe.json").read_text())
    md = ["# Visual-token probe on the capacity-v2 set (279 HCP-YA subjects, bilateral lateral-ventricle normative band, R1-V ROI panels)", "",
          f"Same subjects, labels ({res['per_class']}), 5 subject-level folds and OOF balanced-accuracy metric as the CNN capacity study; only the representation changes. "
          "Linear probes: StandardScaler + multinomial logistic regression (L2, C by inner 5-fold CV, class-weight balanced) on frozen features; no metadata enters any probe. "
          "Direct generation: the same VLM asked the 3-way question on the same input (subject context: cohort, age, sex), greedy. Chance = 0.333.", "",
          "| Representation / readout | OOF balanced acc | 95% CI | macro-F1 | per-fold | notes |", "|---|---:|---|---:|---|---|"]
    for name, r in res["rows"].items():
        md.append("| %s | **%.3f** | [%.3f, %.3f] | %.3f | %s | %s |" % (name, r["bal_acc"], r["ci95"][0], r["ci95"][1], r["macro_f1"],
                  " ".join("%.2f" % x for x in r.get("per_fold_bal_acc", [])) or "—",
                  ("parse %.0f%%, preds %s" % (100 * r["parse_rate"], r["pred_distribution"])) if "parse_rate" in r else r.get("source", "")))
    md += ["", "Features: `results/v2/paper/visual_probe/feat_*.npz`; generations: `gen_*.jsonl`. Models: Qwen2.5-VL-3B-Instruct@66285546 (base, untrained), google/medgemma-4b-it@290cda5e. "
           "Inputs: `tiles12` = the CNN's 12 R1-V tiles given as 12 images; `sheet` = the R1-V contact sheet as one image.", ""]
    (ROOT / "results/v2/paper/visual_probe.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


def extract_layers(a):
    """Mean-pooled visual-token hidden state at EVERY language-model layer (embedding output = layer 0 ..."""
    import torch
    rows = subjects(); model, proc = load_model(a.model, a.device)
    grab = {}
    if a.model == "qwen":
        proj = model.visual.merger; img_tok = model.config.image_token_id; L = model.config.num_hidden_layers
    else:
        proj = model.multi_modal_projector; img_tok = model.config.image_token_index; L = model.config.text_config.num_hidden_layers
    def hook(m, inp, out):
        x = inp[0]; grab["pre"] = x.float().reshape(-1, x.shape[-1]).mean(0).cpu().numpy()
        y = out[0] if isinstance(out, tuple) else out; grab["post"] = y.float().reshape(-1, y.shape[-1]).mean(0).cpu().numpy()
    h = proj.register_forward_hook(hook)
    feats = collections.defaultdict(list); t0 = time.time()
    for k, r in enumerate(rows):
        inp = build_inputs(a.model, proc, images_for(r, "tiles12"), "Describe the ventricles.", a.device)
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
        pos = (inp["input_ids"][0] == img_tok).nonzero().flatten()
        feats["vision_pre_projector"].append(grab["pre"]); feats["post_projector"].append(grab["post"])
        for li, hs in enumerate(out.hidden_states):
            feats[f"llm_layer{li:02d}"].append(hs[0, pos].float().mean(0).cpu().numpy())
        if k % 50 == 0:
            print(f"{a.model} layers {k}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    h.remove()
    np.savez(OUTD / f"feat_layers_{a.model}.npz", subjects=np.array([r["subject"] for r in rows]), n_layers=L, **{k: np.stack(v) for k, v in feats.items()})
    print("saved", OUTD / f"feat_layers_{a.model}.npz", "layers", L, flush=True)


def probe_layers(a):
    rows = subjects(); y = np.array([r["y"] for r in rows]); fold = np.array([r["fold"] for r in rows])
    res = {"n": len(rows), "chance": round(1 / 3, 3), "models": {}}
    cnn = np.array([IDX[r["cnn_oof"]] for r in rows]); res["cnn"] = {"bal_acc": round(bal_acc(y, cnn), 4), "ci95": boot_ci(y, cnn)}
    gen = {}
    for name in MODELS:
        g = OUTD / f"gen_{name}.jsonl"
        if g.exists():
            G = {json.loads(l)["key"]: json.loads(l) for l in g.open()}
            P = [G[f"tiles12|{r['subject']}"] for r in rows]; pred = np.array([IDX[d["pred"]] if d["pred"] else -1 for d in P])
            gen[name] = round(bal_acc(y, pred), 4)
    for name in MODELS:
        f = OUTD / f"feat_layers_{name}.npz"
        if not f.exists():
            continue
        z = np.load(f); assert list(z["subjects"]) == [r["subject"] for r in rows]
        keys = ["vision_pre_projector", "post_projector"] + sorted(k for k in z.files if k.startswith("llm_layer"))
        out = {"n_layers": int(z["n_layers"]), "direct_generation": gen.get(name), "points": []}
        for pt in keys:
            X = z[pt].astype(np.float64); oof, C = probe_oof(X, y, fold)
            out["points"].append({"name": pt, "bal_acc": round(bal_acc(y, oof), 4), "ci95": boot_ci(y, oof), "macro_f1": round(macro_f1(y, oof), 4), "dim": int(X.shape[1])})
            print(name, pt, out["points"][-1]["bal_acc"], flush=True)
        res["models"][name] = out
    (ROOT / "results/v2/paper/visual_probe_layers.json").write_text(json.dumps(res, indent=1) + "\n")
    plot_layers(a)


def plot_layers(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.loads((ROOT / "results/v2/paper/visual_probe_layers.json").read_text())
    names = [n for n in ("qwen", "medgemma") if n in res["models"]]
    fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    label = {"qwen": "Qwen2.5-VL-3B-Instruct", "medgemma": "MedGemma-4B-IT"}
    md = ["# Layer-wise linear probes on the capacity-v2 set (279 subjects, chance 0.333)", "",
          f"CNN reference {res['cnn']['bal_acc']:.3f} {res['cnn']['ci95']}", ""]
    for ax, name in zip(axes, names):
        m = res["models"][name]; pts = m["points"]; n = len(pts)
        xs = list(range(n)); ys = [p["bal_acc"] for p in pts]; lo = [p["ci95"][0] for p in pts]; hi = [p["ci95"][1] for p in pts]
        ax.axvspan(-0.5, 0.5, color="0.92", lw=0); ax.axvspan(0.5, 1.5, color="0.85", lw=0)
        ax.text(0.5, 1.035, "V | P", ha="center", va="bottom", fontsize=6.5, color="0.25", transform=ax.get_xaxis_transform())
        ax.text((n + 2) / 2, 1.035, "language-model layers (visual-token positions)", ha="center", va="bottom", fontsize=6.5, color="0.25", transform=ax.get_xaxis_transform())
        ax.axvline(1.5, color="0.4", lw=0.8)
        ax.fill_between(xs, lo, hi, alpha=0.18, color="C0", lw=0)
        ax.plot(xs, ys, "-o", ms=2.6, color="C0", label="linear probe on visual tokens (95% CI)")
        ax.axhline(res["cnn"]["bal_acc"], color="C2", ls="--", lw=1.3, label=f"end-to-end CNN reference ({res['cnn']['bal_acc']:.3f})")
        g = m.get("direct_generation")
        if g is not None:
            ax.axhline(g, color="C3", ls="-", lw=2.0, alpha=0.85, label=f"direct generation by the VLM ({g:.3f})")
            ax.plot([n - 1], [g], marker="X", ms=9, color="C3", zorder=5)
        ax.axhline(1 / 3, color="k", ls=":", lw=1.1, label="chance (0.333)")
        ax.text(n - 2.6, 1 / 3 + 0.02, "chance = 0.333", ha="right", va="bottom", fontsize=7, color="k")
        box = dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9)
        ax.annotate(f"projector: {ys[1]:.3f}", (1, ys[1]), xytext=(3.2, 0.60), fontsize=7.5, color="C0", fontweight="bold", ha="left", va="center",
                    bbox=box, arrowprops=dict(arrowstyle="-", color="C0", lw=0.7, shrinkB=2))
        ax.annotate(f"last layer: {ys[-1]:.3f}", (n - 1, ys[-1]), xytext=(n - 3, 0.60), fontsize=7.5, color="C0", fontweight="bold", ha="right", va="center",
                    bbox=box, arrowprops=dict(arrowstyle="-", color="C0", lw=0.7, shrinkB=2))
        ticks = [0, 1] + list(range(8, n, 6))
        ax.set_xticks(ticks); ax.set_xticklabels(["V", "P"] + [f"L{int(pts[i]['name'][-2:])}" for i in ticks[2:]], fontsize=7)
        ax.set_xlim(-0.7, n - 0.3); ax.set_ylim(0.25, 1.02); ax.grid(alpha=0.25)
        ax.set_yticks([0.333, 0.5, 0.7, 0.9, 1.0]); ax.set_yticklabels(["0.333", "0.5", "0.7", "0.9", "1.0"], fontsize=8)
        ax.set_title(label[name], fontsize=9.5, pad=16)
        md += [f"## {label[name]} (direct generation {g})", "", "| point | bal-acc | 95% CI |", "|---|---:|---|"] + [f"| {p['name']} | {p['bal_acc']:.3f} | [{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}] |" for p in pts] + [""]
    axes[0].set_ylabel("OOF balanced accuracy", fontsize=9)
    axes[0].legend(loc="center", bbox_to_anchor=(0.52, 0.30), fontsize=6.6, frameon=True, framealpha=0.95, edgecolor="0.8")
    axes[-1].text(0.5, 0.30, "representation probed:\nV = vision encoder output\nP = projector output\nL$k$ = language-model layer $k$",
                  transform=axes[-1].transAxes, ha="center", va="center", fontsize=6.8, color="0.2",
                  bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="0.8", alpha=0.95))
    fig.tight_layout()
    (ROOT / "results/v2/paper/figs").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"results/v2/paper/figs/visual_probe_layers.{ext}", dpi=200, bbox_inches="tight")
    (ROOT / "results/v2/paper/visual_probe_layers.md").write_text("\n".join(md) + "\n"); print("plotted")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["extract", "generate", "probe", "report", "extract_layers", "probe_layers", "plot_layers"]); ap.add_argument("--model", choices=list(MODELS)); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(); {"extract": extract, "generate": generate, "probe": probe, "report": report, "extract_layers": extract_layers, "probe_layers": probe_layers, "plot_layers": plot_layers}[a.cmd](a)


