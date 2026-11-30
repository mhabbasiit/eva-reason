#!/usr/bin/env python
"""One-Shot Selector control: a Qwen-3B student trained to request
ONE evidence batch, then answer, with no intermediate feedback. Self-contained.

    PYTHONPATH=src python -m v2.paper.oneshot build
    PYTHONPATH=src python -m v2.paper.oneshot check
    PYTHONPATH=src python -m v2.paper.oneshot train    --device cuda:0
    PYTHONPATH=src python -m v2.paper.oneshot monitor  --device cuda:1
    PYTHONPATH=src python -m v2.paper.oneshot finalize
    PYTHONPATH=src python -m v2.paper.oneshot lock
    PYTHONPATH=src python -m v2.paper.oneshot select   --split val --device cuda:0
    PYTHONPATH=src python -m v2.paper.oneshot answer   --split val --device cuda:0
    PYTHONPATH=src python -m v2.paper.oneshot select   --split test_public --device cuda:0
    PYTHONPATH=src python -m v2.paper.oneshot answer   --split test_public --device cuda:0
    PYTHONPATH=src python -m v2.paper.oneshot report
    PYTHONPATH=src python -m v2.paper.oneshot verify   # stored artifacts reproduce from this file

Supervision: the 6,026 judge-selected TRAIN trajectories of the teacher-only model (Recipe 1),
collapsed per item into a selector example (unique successful calls in teacher order,
thought-free, prefix capped at 7 scalars) and an answer example (the same evidence in one block;
the teacher's own FINAL; L3 FINAL x2). Where the cap shortens a trajectory the answer example is
dropped, because its FINAL thought cites a withheld value. No gold enters a prompt; the selector
never sees a value.

Selector prompt (training and inference): SYSTEM_SELECT below plus the question, answer options,
subject context and tool list. It contains no number about evidence.

Inference: one greedy selector turn; each call goes through the frozen router/executor in the
model's order; a call whose values would pass the budget K = 7 is withheld and ends the batch; the
acquired values are revealed once; one FINAL with no tools. Nothing is requested again. K is fixed
at 7 and written to the lock before any answer run.

Every stage refuses to overwrite an existing artifact (build/train/finalize/lock), and select and
answer resume by item, so re-running a finished stage is a no-op.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import shutil
import statistics as st
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from v2.paper.rev_common import CKPT, EVA_ADAPTER, EVA_TAG, FROZEN, OUT_DATA, sha
from v2.paths import ROOT, rel
from v2.util.logging import RunLogger

# sp = simple prompt
TAG = "qwen_rev_oneshot_sp"
TO_TAG = "qwen_rev_recipe1"                     # teacher-only EVA (Recipe 1)
SEED = 20260914
K = 7
DATA = OUT_DATA / "oneshot_sp_train.jsonl"
MANIFEST = OUT_DATA / "oneshot_sp_manifest.json"
OUT = CKPT / "eva-rev-oneshot-sp-sft"
RES = ROOT / "results/v2/paper/rev/oneshot_sp"   # protocol, preflight, lock
LOCK = RES / "oneshot_lock.json"
REPORT = ROOT / "results/v2/paper/rev/oneshot_final"
BASE_DIR = ROOT / "results/v2/baselines"
R1_DATA = OUT_DATA / "recipe1_teacher.jsonl"
TEACHER = ROOT / "data/v2/sft/sft_candidates_train_full.jsonl"
SKIP_TOOLS = ("subject_context", "mri_panel")
BLOCKS_OUT = ("Evidence acquired so far:", "Turns used:", "Call one tool")

SYSTEM_SELECT = """Given the MRI question and answer options, which measurements would you like to request from the available tools?

Respond with a single valid JSON object and nothing else:
  {"action": "TOOL_BATCH", "calls": [{"tool": "<tool name>", "args": {<arguments>}}, ...]}"""

LORA = {"r": 32, "alpha": 64, "dropout": 0.05, "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]}
OPTIM = {"optimizer": "AdamW", "lr": 1e-4, "weight_decay": "AdamW default 0.01", "micro_batch": 1, "grad_accum": 16, "precision": "bf16", "clip": 1.0, "max_len": 4096, "seed": SEED}
TOTAL_STEPS, GRID, MONITOR_N = 2262, 40, 200
SCALAR_CAP_TARGETS = 7


def n_scalars(o):
    """Every numeric value of a tool result counts (laterality 3, normalized_volume 2, others 1)."""
    from v2.paper.rev_openloop import n_scalars as f
    return f(o)


def selector_user(first_prompt: str) -> str:
    """Question, options, subject context and tool list; the turn counter/evidence blocks are removed."""
    return "\n\n".join(b for b in first_prompt.split("\n\n") if not b.startswith(BLOCKS_OUT))


def answer_user(first_prompt: str, acquired) -> str:
    from v2.paper.rev_openloop import reveal_user
    return reveal_user(first_prompt, acquired)


def key(tool, args) -> str:
    return json.dumps([tool, args or {}], sort_keys=True)


def parse_batch(raw: str):
    """-> list of (tool, args) or None when the output is not a valid batch."""
    s = raw.strip(); obj = None
    try:
        obj = json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                return None
    if not isinstance(obj, dict) or obj.get("action") != "TOOL_BATCH" or not isinstance(obj.get("calls"), list):
        return None
    out = []
    for c in obj["calls"]:
        if not isinstance(c, dict) or not isinstance(c.get("tool"), str) or not isinstance(c.get("args", {}), dict):
            return None
        out.append((c["tool"], c.get("args") or {}))
    return out


def run_batch(it, calls, k):
    """Frozen router/executor, model order. Returns (first_prompt, acquired, stats). Nothing
    executed here is shown to the model until the batch is complete."""
    from v2.episode.env import DEFAULT_MAX_TURNS
    from v2.router.semantic import RoutedEpisode
    from v2.teacher.prompts import user_prompt
    ep = RoutedEpisode(it, max_turns=DEFAULT_MAX_TURNS)
    first = user_prompt(ep.state)
    seen = set(); acquired = []; s = 0
    st_ = {"requested": len(calls or []), "duplicates": 0, "errors": 0, "withheld": 0, "not_reached": 0, "scalars": 0, "ok_calls": 0, "attempted": 0}
    for j, (tool, args) in enumerate(calls or []):
        kk = key(tool, args)
        if kk in seen:
            st_["duplicates"] += 1; continue
        seen.add(kk)
        if ep.done:
            st_["not_reached"] = len(calls) - j; break
        turn = ep.step(json.dumps({"thought": "", "action": "TOOL_CALL", "tool": tool, "args": args}))
        st_["attempted"] += 1
        if turn.kind != "TOOL_CALL" or turn.outcome != "ok":
            st_["errors"] += 1; continue
        n = n_scalars(turn.observation)
        if s + n > k:
            st_["withheld"] = 1; st_["not_reached"] = len(calls) - j - 1; break
        s += n; st_["ok_calls"] += 1; acquired.append((turn.call, turn.observation))
    st_["scalars"] = s
    return first, acquired, st_


def closed_items(split):
    from v2.eval.frontier_baseline import frozen_split
    pairs, bad = frozen_split(split); assert not bad
    return [(it, fr) for it, fr in pairs if it.answer_space]


def frozen_hashes():
    out = {}
    for p in [EVA_ADAPTER / "adapter_model.safetensors", CKPT / "eva-rev-recipe1-teacher/best/adapter_model.safetensors", OUT_DATA.parent / "raw.jsonl", R1_DATA, TEACHER, FROZEN,
              BASE_DIR / f"{EVA_TAG}_test_public_predictions.jsonl", BASE_DIR / f"{EVA_TAG}_val_predictions.jsonl", BASE_DIR / f"{TO_TAG}_test_public_predictions.jsonl"]:
        out[rel(p)] = sha(p)
    return out


def build_rows():
    from v2.paper.rev_openloop import SYSTEM_REVEAL
    frozen = {r["item_id"]: r for r in json.loads(FROZEN.read_text())["items"]}
    panels = {}
    for l in R1_DATA.open():
        e = json.loads(l); panels.setdefault(e["item_id"], e["panels"])
    tr = [t for t in map(json.loads, TEACHER.open()) if t["item_id"] in panels]
    assert len(tr) == 6026 and len({t["item_id"] for t in tr}) == 6026
    rows, c = [], collections.Counter(); per = collections.defaultdict(list)
    for t in tr:
        fr = frozen[t["item_id"]]; assert fr["split"] == "train"
        lv = fr["depth"]["level"][:2]; seen = {}; s = 0; trimmed = False
        for x in t["turns"]:
            if x.get("kind") != "TOOL_CALL" or x.get("tool") in SKIP_TOOLS or x.get("call") in seen:
                continue
            o = x.get("observation")
            if not (isinstance(o, dict) and "error" not in o):
                continue
            n = n_scalars(o)
            if s + n > SCALAR_CAP_TARGETS:
                trimmed = True; break
            s += n; seen[x["call"]] = x
        calls = list(seen.values()); assert calls
        per[lv].append(s)
        first = t["prompts"][0]
        common = {"item_id": t["item_id"], "split": "train", "level": fr["depth"]["level"], "category": fr["category"], "panels": panels[t["item_id"]]}
        sel = selector_user(first)
        assert "REFERENCE" not in sel and "SUPERVISOR" not in sel and "Evidence acquired" not in sel
        rows.append({**common, "kind": "selector", "system": SYSTEM_SELECT, "prompt": sel,
                     "target": json.dumps({"action": "TOOL_BATCH", "calls": [{"tool": x["tool"], "args": x.get("args") or {}} for x in calls]}), "n_target_scalars": s})
        c["selector"] += 1
        if trimmed:
            c["answer_rows_dropped_cap"] += 1; c[f"capped_{lv}"] += 1; continue
        fin = [x for x in t["turns"] if x.get("kind") != "TOOL_CALL"][-1]
        ans = answer_user(first, [(x["call"], x["observation"]) for x in calls])
        assert "REFERENCE" not in ans and "Available tools" not in ans
        for r in range(2 if lv == "L3" else 1):
            rows.append({**common, "kind": "answer", "system": SYSTEM_REVEAL, "prompt": ans, "target": fin["raw_output"], "repeat": r > 0}); c["answer"] += 1
    text = "".join(json.dumps(r) + "\n" for r in rows)
    return text, c, per, len(tr)


def build(a, log):
    assert not DATA.exists(), f"{rel(DATA)} exists; `verify` checks it reproduces"
    text, c, per, n_items = build_rows()
    DATA.write_text(text); h = sha(DATA); DATA.with_suffix(".sha256").write_text(h + "\n")
    man = {"data": rel(DATA), "n": text.count("\n"), "sha256": h, "counts": dict(c), "items": n_items, "code_sha256": sha(Path(__file__)),
           "target_scalars_mean": {k: round(st.mean(v), 3) for k, v in per.items()}, "frozen_hashes_before": frozen_hashes()}
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    log.info(json.dumps({k: man[k] for k in ("n", "sha256", "counts", "target_scalars_mean")}))


def split_rows():
    exs = [json.loads(l) for l in DATA.open()]
    ids = sorted({e["item_id"] for e in exs})
    held = {i for i in ids if int(hashlib.sha256(f"pilot-mon|{i}".encode()).hexdigest()[:8], 16) % 100 < 5}
    mon = [e for e in exs if e["item_id"] in held]; fit = [e for e in exs if e["item_id"] not in held]
    seen = set(); mon = [e for e in mon if not (e["prompt"] in seen or seen.add(e["prompt"]))]
    random.Random(SEED).shuffle(fit)
    return fit, mon


_img = {}


def _images(names):
    from PIL import Image
    from v2.eval.frontier_baseline import _panel_path
    out = []
    for n in names:
        if n not in _img:
            _img[n] = Image.open(_panel_path(n)).convert("RGB")
        out.append(_img[n])
    return out


def collate_one(e, proc):
    """v2.paper.rev_train.collate_sys for one row, with cached panels (equality is asserted by
    `check`): same template, same MAX_LEN right truncation, same assistant-only masking."""
    from v2.paper.rev_train import MAX_LEN
    imgs = _images(e["panels"])
    msgs = [{"role": "system", "content": [{"type": "text", "text": e["system"]}]},
            {"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": e["prompt"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": e["target"]}]}]
    t = proc.apply_chat_template(msgs, tokenize=False)
    enc = proc(text=[t], images=imgs or None, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    labels = enc.input_ids.clone(); labels[enc.attention_mask == 0] = -100
    head = proc.tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    ids = enc.input_ids[0].tolist(); cut = None
    for i in range(len(ids) - len(head), -1, -1):
        if ids[i:i + len(head)] == head:
            cut = i + len(head); break
    labels[0, :(cut if cut is not None else labels.size(1))] = -100
    enc["labels"] = labels
    return dict(enc)


def load_base(device):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from v2.sft_utils import BASE, CACHE, REV
    proc = AutoProcessor.from_pretrained(BASE, revision=REV, cache_dir=CACHE)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE, revision=REV, cache_dir=CACHE, torch_dtype=torch.bfloat16, device_map=device)
    return proc, base


def train(a, log):
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    out = Path(a.out); resume = out / "resume.pt"
    assert not (out / "training_done.json").exists(), f"{rel(out)} is already trained"
    out.mkdir(parents=True, exist_ok=True)
    fit, mon = split_rows()
    if not resume.exists():
        cfg = {"arm": "ONESHOT", "init": "fresh LoRA on Qwen2.5-VL-3B-Instruct", "data": rel(DATA), "data_sha": sha(DATA), "n_fit": len(fit), "n_monitor": len(mon),
               "total_steps": a.steps, "grid": a.grid, "gradient_checkpointing": a.gc, "lora": LORA, **OPTIM, "trainer_sha256": sha(Path(__file__)), "test_public_used": False, "val_used": False}
        (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    torch.manual_seed(SEED)
    proc, base = load_base(a.device)
    if a.gc:
        base.gradient_checkpointing_enable(); base.enable_input_require_grads()
    else:
        base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=LORA["r"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"], bias="none", task_type="CAUSAL_LM", target_modules=LORA["targets"]))
    params = [q for n, q in model.named_parameters() if "lora_" in n]
    log.info(f"fit {len(fit)} monitor {len(mon)} trainable {sum(p.numel() for p in params)/1e6:.1f}M gc={a.gc} steps {a.steps} grid {a.grid}")
    opt = torch.optim.AdamW(params, lr=OPTIM["lr"])
    step = ep0 = i0 = skipped = 0
    if resume.exists():
        r = torch.load(resume, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, load_file(out / f"step{r['step']:04d}/adapter_model.safetensors"))
        opt.load_state_dict(r["opt"]); step, ep0, i0, skipped = r["step"], r["ep"], r["i"], r["skipped"]
        torch.set_rng_state(r["rng"]); torch.cuda.set_rng_state(r["crng"], torch.device(a.device))
        log.info(f"resumed at step {step}, epoch {ep0}, row {i0}")
    else:
        model.save_pretrained(out / "step0000")
    model.train(); t0 = time.time(); t_last = t0; s_last = step
    pool = ThreadPoolExecutor(1)
    for ep_i in range(ep0, 100):
        start = i0 if ep_i == ep0 else 0
        pend = collections.deque(); nxt = start
        for i in range(start, len(fit)):
            while nxt < len(fit) and len(pend) < 8:
                pend.append(pool.submit(collate_one, fit[nxt], proc)); nxt += 1
            b = {k: v.to(model.device) for k, v in pend.popleft().result().items()}
            if int((b["labels"] != -100).sum()) == 0:
                skipped += 1; continue
            loss = model(**b).loss / OPTIM["grad_accum"]
            if not torch.isfinite(loss):
                skipped += 1; continue
            loss.backward()
            if (i + 1) % OPTIM["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(params, OPTIM["clip"]); opt.step(); opt.zero_grad(); step += 1
                if step % 10 == 0:
                    now = time.time()
                    log.info(f"ep {ep_i} step {step} loss {float(loss)*16:.4f} {(now-t_last)/(step-s_last):.2f}s/step peak {torch.cuda.max_memory_allocated(a.device)/2**30:.1f}GB")
                    t_last, s_last = now, step
                if step % a.grid == 0 or step == a.steps:
                    model.save_pretrained(out / f"step{step:04d}")
                    torch.save({"step": step, "ep": ep_i, "i": i + 1, "skipped": skipped, "opt": opt.state_dict(), "rng": torch.get_rng_state(), "crng": torch.cuda.get_rng_state(torch.device(a.device))}, out / "resume.tmp")
                    os.replace(out / "resume.tmp", resume)
                if step >= a.steps:
                    break
        if step >= a.steps:
            break
    pool.shutdown(wait=False, cancel_futures=True)
    model.save_pretrained(out / "final")
    (out / "training_done.json").write_text(json.dumps({"final_step": step, "skipped_examples": skipped, "train_seconds": round(time.time() - t0)}) + "\n")
    log.info(f"training done at step {step}, skipped {skipped}, {time.time()-t0:.0f}s")


def f1(pred, gold):
    p, g = {key(*c) for c in pred}, {key(*c) for c in gold}
    if not p or not g:
        return float(p == g)
    tp = len(p & g)
    return 2 * tp / (len(p) + len(g))


def monitor(a, log):
    """M = A_valid + A_set_f1 + A_final on the item-disjoint TRAIN monitor (same hash as EVA, first 200 prompts)."""
    import torch
    from peft import PeftModel, set_peft_model_state_dict
    from safetensors.torch import load_file
    from v2.sft_utils import parse_action
    out = Path(a.out); _, mon = split_rows(); mon = mon[:a.monitor_n]
    proc, base = load_base(a.device)
    model = None; hp = out / "history.json"; md = out / "mon"; md.mkdir(exist_ok=True)

    def evaluate(step, path):
        nonlocal model
        if model is None:
            model = PeftModel.from_pretrained(base, str(path))
        else:
            set_peft_model_state_dict(model, load_file(path / "adapter_model.safetensors"))
        model.eval(); t0 = time.time(); tot = [0.0, 0]; val = sf = fin = ns = na = 0
        with torch.no_grad():
            for e in mon:
                b = {k: v.to(model.device) for k, v in collate_one(e, proc).items()}
                if int((b["labels"] != -100).sum()):
                    l = float(model(**b).loss)
                    if l == l:
                        tot[0] += l; tot[1] += 1
                imgs = _images(e["panels"])
                msgs = [{"role": "system", "content": [{"type": "text", "text": e["system"]}]}, {"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": e["prompt"]}]}]
                t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = proc(text=[t], images=imgs, padding=True, return_tensors="pt").to(model.device)
                gen = model.generate(**inp, max_new_tokens=256, do_sample=False)
                raw = proc.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
                if e["kind"] == "selector":
                    ns += 1; pc = parse_batch(raw); gc = parse_batch(e["target"])
                    val += pc is not None; sf += f1(pc or [], gc)
                else:
                    na += 1; pr = parse_action(raw); tg = parse_action(e["target"])
                    val += bool(pr) and pr.get("action") == "FINAL"
                    fin += bool(pr) and str(pr.get("answer")).strip().lower() == str(tg.get("answer")).strip().lower()
        n = ns + na
        return {"step": step, "loss": round(tot[0] / max(1, tot[1]), 4), "A_valid": round(val / max(1, n), 4), "A_set_f1": round(sf / max(1, ns), 4), "A_final": round(fin / max(1, na), 4), "n_selector": ns, "n_answer": na, "seconds": round(time.time() - t0)}
    while True:
        finished = (out / "training_done.json").exists(); did = False
        steps = sorted((int(p.name[4:]), p) for p in out.glob("step[0-9]*") if (p / "adapter_config.json").exists())
        for s, p in steps:
            try:
                os.mkdir(md / f"step{s:04d}.claim")
            except FileExistsError:
                continue
            h = evaluate(s, p); h["M"] = round(h["A_valid"] + h["A_set_f1"] + h["A_final"], 4)
            f = md / f"step{s:04d}.json"; tmp = md / f".{s}.{os.getpid()}.tmp"
            tmp.write_text(json.dumps(h) + "\n"); os.replace(tmp, f)
            hist = sorted((json.loads(x.read_text()) for x in md.glob("step*.json")), key=lambda x: x["step"])
            tmp.write_text(json.dumps(hist, indent=1) + "\n"); os.replace(tmp, hp)
            log.info(f"MON {h}"); did = True
        if finished and not did:
            break
        if not did:
            time.sleep(10)
    log.info("monitor done")


def finalize(a, log):
    """`best` by the frozen rule: strict improvement in M, in step order. Runs once."""
    out = Path(a.out)
    if (out / "best").exists():
        raise SystemExit("best already exists; selection runs once")
    done = json.loads((out / "training_done.json").read_text())
    hist = sorted((json.loads(x.read_text()) for x in (out / "mon").glob("step*.json")), key=lambda x: x["step"])
    assert [h["step"] for h in hist] == sorted(int(p.name[4:]) for p in out.glob("step[0-9]*")), "monitor has not scored every checkpoint"
    assert hist[-1]["step"] == done["final_step"], "monitor has not reached the final step"
    best = hist[0]
    for h in hist[1:]:
        if h["M"] > best["M"]:
            best = h
    shutil.copytree(out / f"step{best['step']:04d}", out / "best")
    cfg = json.loads((out / "config.json").read_text())
    cfg.update({"steps": done["final_step"], "best_step": best["step"], "best_monitor_score": best["M"], "skipped_examples": done["skipped_examples"], "train_seconds": done["train_seconds"],
                "adapter_sha": {"adapter_model.safetensors": sha(out / "best/adapter_model.safetensors")}})
    (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    log.info(f"best step {best['step']} M {best['M']} | adapter {cfg['adapter_sha']}")


def lock(a, log):
    """K is fixed at 7 and locked with the adapter hash before any answer run (the first point any accuracy exists)."""
    assert not LOCK.exists(), "lock exists"
    assert not any((BASE_DIR / f"{TAG}_{s}_{k}.jsonl").exists() for s in ("val", "test_public") for k in ("predictions", "trajectories")), "lock must come before any answer run"
    assert not (BASE_DIR / f"{TAG}_test_public_selector.jsonl").exists()
    RES.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps({"K": K, "rule": "fixed in advance", "written_utc": datetime.now(timezone.utc).isoformat(),
                                "adapter_sha256": sha(OUT / "best/adapter_model.safetensors"), "data_sha256": sha(DATA), "code_sha256": sha(Path(__file__)),
                                "frozen_hashes": frozen_hashes()}, indent=1) + "\n")
    log.info(f"LOCKED K={K}")


def selector_path(split):
    return BASE_DIR / f"{TAG}_{split}_selector.jsonl"


def run_select(a, log):
    from v2.paper.rev_eval import generate
    from v2.eval.frontier_baseline import _panel_path
    from v2.teacher.prompts import user_prompt
    from v2.episode.env import DEFAULT_MAX_TURNS
    from v2.router.semantic import RoutedEpisode
    adapter = OUT / "best"; ad_sha = sha(adapter / "adapter_model.safetensors")
    lk = json.loads(LOCK.read_text()); assert lk["adapter_sha256"] == ad_sha, "lock does not match best"
    p = selector_path(a.split); done = {json.loads(l)["item_id"] for l in p.open()} if p.exists() else set()
    items = closed_items(a.split); todo = [x for x in items if x[0].item_id not in done]
    log.info(f"selector {a.split}: {len(items)} closed items, {len(todo)} to run")
    with p.open("a", buffering=1) as fh:
        for it, fr in todo:
            panels = tuple(_panel_path(n) for n in fr["panels"])
            first = user_prompt(RoutedEpisode(it, max_turns=DEFAULT_MAX_TURNS).state)
            t = time.time(); raw = generate(SYSTEM_SELECT, selector_user(first), panels, a.device, str(adapter))
            fh.write(json.dumps({"item_id": it.item_id, "level": fr["depth"]["level"], "category": it.category, "raw": raw, "latency_s": round(time.time() - t, 3), "adapter_sha256": ad_sha}) + "\n")


def run_answer(a, log):
    from v2.eval.frontier_baseline import _panel_path
    from v2.paper.rev_eval import final_turn, pred_row
    from v2.paper.rev_openloop import SYSTEM_REVEAL
    lk = json.loads(LOCK.read_text()); adapter = OUT / "best"
    assert lk["adapter_sha256"] == sha(adapter / "adapter_model.safetensors") and lk["K"] == K
    if a.split == "test_public":
        assert (BASE_DIR / f"{TAG}_val_predictions.jsonl").exists(), "VAL report comes first"
    sel = {json.loads(l)["item_id"]: json.loads(l) for l in selector_path(a.split).open()}
    tp, pp = BASE_DIR / f"{TAG}_{a.split}_trajectories.jsonl", BASE_DIR / f"{TAG}_{a.split}_predictions.jsonl"
    done = {json.loads(l)["item_id"] for l in tp.open()} if tp.exists() else set()
    items = closed_items(a.split); assert all(it.item_id in sel for it, _ in items)
    todo = [x for x in items if x[0].item_id not in done]
    log.info(f"{TAG} {a.split}: K={K}, {len(items)} items, {len(todo)} to run")
    with tp.open("a", buffering=1) as ft, pp.open("a", buffering=1) as fp:
        for it, fr in todo:
            panels = tuple(_panel_path(n) for n in fr["panels"]); s = sel[it.item_id]; calls = parse_batch(s["raw"])
            t0 = time.time(); first, acquired, stats = run_batch(it, calls, K); backend = time.time() - t0
            prompt = answer_user(first, acquired)
            assert "Available tools" not in prompt
            t1 = time.time(); raw2, final, forced, stop = final_turn(SYSTEM_REVEAL, prompt, panels, a.device, str(adapter)); lat = time.time() - t1
            ft.write(json.dumps({"item_id": it.item_id, "baseline": TAG, "K": K, "selector_output": s["raw"], "valid_batch": calls is not None, "requested_calls": [list(c) for c in calls or []], "acquired": [{"call": c, "observation": o} for c, o in acquired],
                                 "budget": stats, "answer_prompt": prompt, "answer_output": raw2, "forced_final": forced, "final_answer": final, "stop_reason": stop,
                                 "telemetry": {"model_calls": 2 + bool(forced), "selector_latency_s": s["latency_s"], "answer_latency_s": round(lat, 3), "latency_s": round(s["latency_s"] + lat, 3), "backend_s": round(backend, 3)}}) + "\n")
            fp.write(json.dumps(pred_row(it, fr, TAG, "qwen_oneshot", final, {"n_tool_calls": stats["attempted"], "n_successful_calls": stats["ok_calls"], "n_values_revealed": stats["scalars"], "valid_batch": calls is not None, "stop_reason": stop, "forced_final": forced, "backend_failed": False, "n_backend_errors": 0})) + "\n")
    log.info(f"{TAG} {a.split}: done")


def _evidence(path, fr, oneshot):
    """Per level: tool calls, successful calls, values revealed, model calls, latency."""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in path.open():
        r = json.loads(l)
        if r["item_id"] not in fr:
            continue
        lv = fr[r["item_id"]]["depth"]["level"][:2]
        if oneshot:
            b_ = r["budget"]; vals = (b_["attempted"], b_["ok_calls"], b_["scalars"])
        else:
            cl = [c for c in r["turns"] if c.get("kind") == "TOOL_CALL"]; seen = {}
            for c in cl:
                o = c.get("observation")
                if isinstance(o, dict) and "error" not in o and c.get("call") not in seen:
                    seen[c["call"]] = n_scalars(o)
            vals = (len(cl), len(seen), sum(seen.values()))
        tel = r.get("telemetry") or {}
        for k in (lv, "all"):
            b = out[k]
            for name, v in zip(("calls", "ok", "scalars"), vals):
                b[name].append(v)
            b["latency"].append(tel.get("latency_s") or 0); b["model_calls"].append(tel.get("model_calls") or 0)
    s = lambda xs: (lambda y: {"mean": round(st.mean(y), 2), "median": y[len(y) // 2], "p95": y[int(.95 * len(y))], "max": y[-1]})(sorted(xs))
    return {lv: {k: s(v) for k, v in d.items()} for lv, d in out.items()}


def report(a, log):
    from v2.paper.rev_stats import compare, holm
    load = lambda p: {json.loads(l)["item_id"]: json.loads(l) for l in p.open()}
    lk = json.loads(LOCK.read_text()); unchanged = frozen_hashes() == lk["frozen_hashes"]
    items = closed_items("test_public"); subj = {it.item_id: it.subject_id for it, _ in items}
    fr = {it.item_id: f for it, f in items}; ids = sorted(subj)
    lv = lambda L: [i for i in ids if fr[i]["depth"]["level"].startswith(L)]
    groups = {"Overall": ids, "L1": lv("L1"), "L2": lv("L2"), "L3": lv("L3")}
    for f in ("Anatomy", "Reasoning", "Presence"):
        groups[f"{f} (L3)"] = [i for i in lv("L3") if fr[i]["category"] == f]
    P = {"One-Shot": load(BASE_DIR / f"{TAG}_test_public_predictions.jsonl"), "EVA-Reason": load(BASE_DIR / f"{EVA_TAG}_test_public_predictions.jsonl"),
         "Teacher-only EVA": load(BASE_DIR / f"{TO_TAG}_test_public_predictions.jsonl")}
    T = load(BASE_DIR / f"{TAG}_test_public_trajectories.jsonl")
    assert set(ids) <= set(P["One-Shot"]), "incomplete test run"
    res = {"K": lk["K"], "adapter_sha256": lk["adapter_sha256"], "frozen_hashes_unchanged": unchanged, "groups": {}}
    for g, m in groups.items():
        d = {"n": len(m), "correct": {k: sum(bool(p[i]["correct"]) for i in m) for k, p in P.items()}, "paired": {}}
        d["accuracy_pct"] = {k: round(100 * v / len(m), 1) for k, v in d["correct"].items()}
        cs = {o: compare(f"{g} vs {o}", m, P[o], P["One-Shot"], subj) for o in ("EVA-Reason", "Teacher-only EVA")}
        for (o, c), hp in zip(cs.items(), holm([c["subject_signflip_p"] for c in cs.values()])):
            d["paired"][f"{o} - One-Shot"] = {"delta_pp": c["delta_pp"], "subject_ci95": c["subject_boot_ci95"], "signflip_p": c["subject_signflip_p"],
                                              "mcnemar_p": c["item_mcnemar_p_exact"], "holm_p": hp, "discordant": [c["discordant_A_only"], c["discordant_B_only"]]}
        res["groups"][g] = d
    res["evidence"] = {"One-Shot": _evidence(BASE_DIR / f"{TAG}_test_public_trajectories.jsonl", fr, True),
                       "EVA-Reason": _evidence(BASE_DIR / f"{EVA_TAG}_test_public_trajectories.jsonl", fr, False),
                       "Teacher-only EVA": _evidence(BASE_DIR / f"{TO_TAG}_test_public_trajectories.jsonl", fr, False)}
    res["audit"] = {"invalid_batches": sum(not T[i]["valid_batch"] for i in ids), "forced_final": sum(bool(T[i]["forced_final"]) for i in ids),
                    "batches_hitting_cap": sum(T[i]["budget"]["withheld"] for i in ids), "rejected_requests": sum(T[i]["budget"]["errors"] for i in ids),
                    "no_evidence": sum(T[i]["budget"]["scalars"] == 0 for i in ids), "no_final": sum(T[i]["final_answer"] is None for i in ids)}
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "report.json").write_text(json.dumps(res, indent=1) + "\n")
    md = [f"# One-Shot Selector (test_public, K={lk['K']})", "", f"Adapter sha256 `{lk['adapter_sha256'][:16]}…`. Frozen artifacts unchanged: **{unchanged}**.", "",
          "| Group | n | One-Shot | EVA-Reason | Teacher-only EVA | EVA − OS pp [CI], Holm p | Teacher-only − OS pp [CI], Holm p |", "|---|---|---|---|---|---|---|"]
    for g, d in res["groups"].items():
        x = d["accuracy_pct"]; pe, pt = d["paired"]["EVA-Reason - One-Shot"], d["paired"]["Teacher-only EVA - One-Shot"]
        md.append(f"| {g} | {d['n']} | {x['One-Shot']} | {x['EVA-Reason']} | {x['Teacher-only EVA']} | {pe['delta_pp']:+.1f} {pe['subject_ci95']}, {pe['holm_p']:.3g} | {pt['delta_pp']:+.1f} {pt['subject_ci95']}, {pt['holm_p']:.3g} |")
    md += ["", "Holm p: within each row, over the two contrasts shown (subject sign-flip p).", "",
           "| Model | Level | tool calls | successful | values mean/p95/max | model calls | latency mean/median s |", "|---|---|---:|---:|---|---:|---:|"]
    for m_, ev in res["evidence"].items():
        for L in ("L3", "all"):
            d = ev[L]; md.append(f"| {m_} | {L} | {d['calls']['mean']} | {d['ok']['mean']} | {d['scalars']['mean']}/{d['scalars']['p95']}/{d['scalars']['max']} | {d['model_calls']['mean']} | {d['latency']['mean']}/{d['latency']['median']} |")
    md += ["", f"Audit: {json.dumps(res['audit'])}", ""]
    (REPORT / "report.md").write_text("\n".join(md))
    log.info("\n".join(md))


def check(a, log):
    """Pipeline integrity on TRAIN rows only; never touches val/test."""
    from v2.data.items import read_jsonl
    from v2.paper.rev_train import collate_sys
    from v2.eval.frontier_baseline import _panel_path
    from v2.paths import ITEMS
    from transformers import AutoProcessor
    from v2.sft_utils import BASE, CACHE, REV
    import torch
    proc = AutoProcessor.from_pretrained(BASE, revision=REV, cache_dir=CACHE)
    fit, _ = split_rows(); rng = random.Random(1); out = {}
    same = 0
    for e in rng.sample(fit, 8):
        x = collate_one(e, proc); y = collate_sys([e], proc, "cpu", _panel_path, e["system"])
        same += all(torch.equal(x[k].cpu(), y[k].cpu()) for k in y)
    out["collate_equal"] = f"{same}/8"; assert same == 8
    trunc = 0; maxl = 0
    for e in rng.sample(fit, 300):
        x = collate_one(e, proc); maxl = max(maxl, x["input_ids"].shape[1])
        trunc += int((x["labels"] != -100).sum()) < len(proc.tokenizer(e["target"], add_special_tokens=False).input_ids)
    out["sampled_rows_with_truncated_target"] = f"{trunc}/300"; out["max_len_sampled"] = maxl
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    frozen = {r["item_id"]: r for r in json.loads(FROZEN.read_text())["items"]}
    rows = [json.loads(l) for l in DATA.open()]; sel = [e for e in rows if e["kind"] == "selector"]; ans = {}
    for e in rows:
        if e["kind"] == "answer":
            ans.setdefault(e["item_id"], e)
    pe = pa = n = sc = aff = 0
    for e in rng.sample(sel, 400):
        it = items[e["item_id"]]; assert frozen[it.item_id]["split"] == "train"
        calls = parse_batch(e["target"]); assert calls
        first, acq, s = run_batch(it, calls, K)
        pe += selector_user(first) == e["prompt"]; n += 1; sc += s["scalars"] == e["n_target_scalars"]
        if it.item_id in ans:
            pa += answer_user(first, acq) == ans[it.item_id]["prompt"]; aff += 1
    out["selector_prompt_identical_to_inference"] = f"{pe}/{n}"; out["answer_prompt_identical_to_inference"] = f"{pa}/{aff}"; out["scalars_identical"] = f"{sc}/{n}"
    out["selector_prompts_with_privileged_markers"] = sum(1 for e in sel if "REFERENCE" in e["prompt"] or "SUPERVISOR" in e["prompt"] or "gold" in e["prompt"].lower())
    out["splits_in_data"] = dict(collections.Counter(frozen[e["item_id"]]["split"] for e in sel))
    log.info(json.dumps(out, indent=1))


def verify(a, log):
    """Stored artifacts reproduce from this file: training data, checkpoint/lock, inference replay, scores. CPU only."""
    from v2.eval.canonical import score_canonical
    out = {}
    text, c, _, _ = build_rows()
    out["training_data_identical"] = hashlib.sha256(text.encode()).hexdigest() == sha(DATA) == json.loads(MANIFEST.read_text())["sha256"]
    out["training_data_counts"] = dict(c)
    cfg = json.loads((OUT / "config.json").read_text()); lk = json.loads(LOCK.read_text())
    ad = sha(OUT / "best/adapter_model.safetensors")
    out["checkpoint_config_matches_this_file"] = (cfg["data_sha"] == sha(DATA) and cfg["lora"] == LORA and all(cfg[k] == v for k, v in OPTIM.items())
                                                  and cfg["steps"] == TOTAL_STEPS and cfg["grid"] == GRID and cfg["test_public_used"] is False and cfg["val_used"] is False)
    out["adapter_equals_config_and_lock"] = ad == cfg["adapter_sha"]["adapter_model.safetensors"] == lk["adapter_sha256"] and lk["K"] == K
    for split in ("val", "test_public"):
        pairs = closed_items(split); T = {json.loads(l)["item_id"]: json.loads(l) for l in (BASE_DIR / f"{TAG}_{split}_trajectories.jsonl").open()}
        P = {json.loads(l)["item_id"]: json.loads(l) for l in (BASE_DIR / f"{TAG}_{split}_predictions.jsonl").open()}
        rep = sc = 0
        for it, _ in pairs:
            t = T[it.item_id]; first, acq, s = run_batch(it, parse_batch(t["selector_output"]), K)
            rep += s == t["budget"] and answer_user(first, acq) == t["answer_prompt"]
            sc += bool(score_canonical(P[it.item_id].get("final_answer"), it.gold_answer, it.answer_space)) == bool(P[it.item_id]["correct"])
        out[f"{split}_replay_identical"] = f"{rep}/{len(pairs)}"; out[f"{split}_score_identical"] = f"{sc}/{len(pairs)}"
    log.info(json.dumps(out, indent=1))
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "verify.json").write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["build", "check", "train", "monitor", "finalize", "lock", "select", "answer", "report", "verify"])
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=str(OUT)); ap.add_argument("--steps", type=int, default=TOTAL_STEPS); ap.add_argument("--grid", type=int, default=GRID)
    ap.add_argument("--gc", action="store_true"); ap.add_argument("--monitor-n", type=int, default=MONITOR_N)
    a = ap.parse_args()
    with RunLogger(f"oneshot_{a.cmd}") as log:
        {"build": build, "check": check, "train": train, "monitor": monitor, "finalize": finalize, "lock": lock, "select": run_select,
         "answer": run_answer, "report": report, "verify": verify}[a.cmd](a, log)


if __name__ == "__main__":
    main()
