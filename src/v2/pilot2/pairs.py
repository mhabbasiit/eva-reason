#!/usr/bin/env python
"""ENTRY POINT -- reach-sufficiency pilot.

    PYTHONPATH=src python -m v2.pilot2.pairs --live --yes
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor

from v2.dagger.label import SYSTEM, parse, teacher_prompt
from v2.data.grounding import CONCEPTS
from v2.data.items import read_jsonl
from v2.data.sufficiency import normative_keys
from v2.episode.env import Episode
from v2.paths import ITEMS, RESULTS, rel
from v2.pilot2.availability import audit_text, candidate_calls, evidence_status, next_call
from v2.tools.executor import call_key, execute
from v2.tools.registry import available_tools
from v2.util.cache import ResponseCache
from v2.util.llm import make_backend
from v2.util.logging import RunLogger
from v2.util.provenance import sha256_obj

TEACHER = "claude-sonnet-4-6"
SEED = 20260914
OUT = RESULTS / "pilot2_pairs.jsonl"
NO = re.compile(r"\bnone\b|all within expected|all normal|no significant", re.I)
QUOTA = {"none_L3": 260, "anatomy_L3": 80, "reasoning_L3": 150, "presence_L3": 80}
SYNTH_QUOTA = 120
canon = lambda s: re.sub(r"[\s.,;:!?'\"()\[\]]+", " ", str(s or "").strip().lower()).strip()
_lock = threading.Lock()


def render_call(tool, args, thought):
    return json.dumps({"thought": thought, "action": "TOOL_CALL", "tool": tool, "args": args})


def render_final(answer, thought):
    return json.dumps({"thought": thought, "action": "FINAL", "answer": answer})


def turn_dict(tool, args, res):
    obs = res.observation()
    return {"kind": "TOOL_CALL", "tool": tool, "args": args, "call": call_key(tool, args),
            "observation": obs, "outcome": "error" if "error" in obs else "ok"}


def component(r):
    if r["none_gold"]:
        return "none_L3"
    return {"Anatomy": "anatomy_L3", "Reasoning": "reasoning_L3", "Presence": "presence_L3"}.get(r["category"])


def anchors(r, items):
    """-> list of (turn_index, reason) candidate anchors for one L3 episode."""
    it = items[r["item_id"]]; out = []
    turns = r["turns"]
    fin = next((i for i, t in enumerate(turns) if t["kind"] == "FINAL"), None)
    for i, t in enumerate(turns):
        if t["kind"] == "TOOL_CALL" and t.get("outcome") == "error":
            out.append((i, "unavailable_request"))
            if i + 1 < len(r["prompts"]):
                out.append((i + 1, "error_recovery"))
            break
    if fin is not None and not evidence_status(it, turns[:fin])["sufficient"]:
        out.append((fin, "premature_final"))
    if fin is None:
        for i, t in enumerate(turns):
            if t["kind"] == "TOOL_CALL" and t.get("outcome") in ("duplicate", "invalid", "error"):
                out.append((i, "unproductive")); break
    return out


def credit_raising(item, prefix, tool, args) -> bool:
    before = evidence_status(item, prefix)["S"]
    fake = prefix + [{"kind": "TOOL_CALL", "call": call_key(tool, args), "outcome": "ok"}]
    return evidence_status(item, fake)["S"] > before


def executable(item, tool, args) -> bool:
    return "error" not in execute(item, tool, args).observation()


def summarise(prefix) -> str:
    bits = []
    for t in prefix:
        if t.get("kind") == "TOOL_CALL" and t.get("outcome") == "ok":
            v = t["observation"].get("value")
            bits.append(f"{t['call']} = {json.dumps(v)[:40]}")
    return "; ".join(bits[-6:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true"); ap.add_argument("--yes", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    rng = random.Random(SEED)
    with RunLogger("pilot2_pairs") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        R = []
        for tag, rg in (("roll2", "results/v2/dagger2_rollouts.shard*.jsonl"),
                        ("roll1", "results/v2/dagger_rollouts.shard*.jsonl")):
            for f in sorted(glob.glob(rg)):
                for l in open(f):
                    r = json.loads(l); r["_src"] = tag; R.append(r)
        prio = {"error_recovery": 0, "unavailable_request": 1, "premature_final": 2, "unproductive": 3}
        cand = collections.defaultdict(list); seen_items = set()
        rng.shuffle(R); R.sort(key=lambda r: 0 if r["_src"] == "roll2" else 1)
        for r in R:
            if not r["level"].startswith("L3") or r["item_id"] in seen_items:
                continue
            it = items.get(r["item_id"]); comp = component(r)
            if it is None or comp is None or not evidence_status(it, [])["scorable"]:
                continue
            an = anchors(r, items)
            if not an:
                continue
            an.sort(key=lambda x: prio[x[1]])
            ti, why = an[0]
            if ti >= len(r["prompts"]):
                continue
            cand[comp].append((r, ti, why)); seen_items.add(r["item_id"])
        picked = []
        for comp, q in QUOTA.items():
            pool = cand[comp]; pool.sort(key=lambda x: prio[x[2]])
            picked += pool[:q]
            log.info(f"{comp}: candidates {len(pool)} -> picked {min(q, len(pool))} "
                     f"{dict(collections.Counter(x[2] for x in pool[:q]))}")
        synth = []
        for r, ti, why in picked:
            it = items[r["item_id"]]; st = evidence_status(it, r["turns"][:ti]); nk = normative_keys(it)
            for c, sc in st["concepts"].items():
                bad = [k for k in sc["descriptive_allowed"] if k not in nk]
                if sc["credit"] < 1.0 and bad and "normative_zscore" in available_tools(it):
                    synth.append((r, ti, bad[0])); break
        rng.shuffle(synth); synth = synth[:SYNTH_QUOTA]
        log.info(f"pairs to build {len(picked)} | synthesised recovery {len(synth)}")
        if not (a.live and a.yes):
            log.info("dry run"); return

        backend = make_backend("vertex", TEACHER, role="teacher")
        cache = ResponseCache("pilot2-nextaction")
        stats = collections.Counter()
        done = set()
        if OUT.exists():
            done = {(json.loads(l)["item_id"], json.loads(l)["anchor_turn"], json.loads(l)["kind"]) for l in OUT.open()}
        fh = OUT.open("a")

        def ask(item, prompt, prefix):
            user = (teacher_prompt(prompt, str(item.gold_answer), item.answer_space)
                    + "\n\n=== SUPERVISOR-ONLY COHORT AVAILABILITY AND EVIDENCE AUDIT ===\n"
                    + audit_text(item, prefix) + "\n=== END ===\n"
                    "Never request a measurement the cohort cannot return. Reply with the JSON object only.")
            req = {"m": TEACHER, "s": sha256_obj(SYSTEM), "u": user}
            hit = cache.get(req)
            if hit is not None:
                return parse(hit["text"])
            resp = None
            for _ in range(3):
                resp = backend.complete(SYSTEM, user)
                if resp.ok:
                    break
            if resp is None or not resp.ok:
                stats["backend_error"] += 1; return None
            cache.put(req, {"text": resp.text}); stats["called"] += 1
            return parse(resp.text)

        def acquire_target(item, prompt, prefix):
            """-> (tool, args, rendered, gate) or None."""
            got = ask(item, prompt, prefix)
            t = got["action"] if got else None
            if t and t.get("action") == "TOOL_CALL" and executable(item, t.get("tool"), t.get("args") or {}) \
                    and credit_raising(item, prefix, t.get("tool"), t.get("args") or {}):
                return t["tool"], t.get("args") or {}, render_call(t["tool"], t.get("args") or {}, t.get("thought", "")), "teacher"
            nc = next_call(item, prefix)
            if nc is None:
                return None
            tool, args, concept = nc
            th = (t or {}).get("thought") if t and t.get("action") == "TOOL_CALL" else None
            th = th or f"The evidence for {concept} is still incomplete for this cohort; acquire {json.dumps(args)} via {tool} before deciding."
            return tool, args, render_call(tool, args, th), ("planner_substituted" if t else "planner_no_teacher")

        def final_target(item, prompt, prefix):
            got = ask(item, prompt, prefix)
            t = got["action"] if got else None
            gold = str(item.gold_answer)
            if t and t.get("action") == "FINAL" and canon(t.get("answer")) == canon(gold):
                return render_final(gold, t.get("thought", "")), "teacher"
            th = (t or {}).get("thought") if t and t.get("action") == "FINAL" else None
            th = th or f"All required evidence is now in hand ({summarise(prefix)}); the answer is {gold}."
            return render_final(gold, th), ("gold_substituted" if t else "gold_no_teacher")

        def build(job):
            r, ti, why, inject = job
            it = items[r["item_id"]]
            kind = "synth_recovery" if inject else why
            if (r["item_id"], ti, kind) in done:
                return None
            ep = Episode(it)
            for i in range(ti):
                ep.step(r["model_outputs"][i])
            if ep.done or ep.user_text() != r["prompts"][ti]:
                stats["replay_mismatch"] += 1; return None
            prefix = list(r["turns"][:ti]); states = []
            if inject:
                raw = render_call("normative_zscore", {"measurement": inject}, "Check the normative deviation.")
                res = execute(it, "normative_zscore", {"measurement": inject})
                if "error" not in res.observation():
                    stats["synth_not_an_error"] += 1; return None
                ep.step(raw); prefix.append(turn_dict("normative_zscore", {"measurement": inject}, res))
            for hop in range(2):
                if ep.done:
                    stats["episode_ended"] += 1; return None
                prompt = ep.user_text()
                assert "REFERENCE (supervisor" not in prompt and "SUPERVISOR-ONLY" not in prompt
                st = evidence_status(it, prefix)
                if st["sufficient"]:
                    tgt, gate = final_target(it, prompt, prefix)
                    states.append({"state": "final", "prompt": prompt, "target": tgt, "target_kind": "FINAL",
                                   "gate": gate, "S_before": st["S"]})
                    break
                acq = acquire_target(it, prompt, prefix)
                if acq is None:
                    stats["no_attainable_call"] += 1; return None
                tool, args, rendered, gate = acq
                res = execute(it, tool, args)
                if "error" in res.observation():
                    stats["target_call_errored"] += 1; return None
                states.append({"state": f"acquire{hop+1}", "prompt": prompt, "target": rendered,
                               "target_kind": "TOOL_CALL", "gate": gate, "S_before": st["S"],
                               "call": call_key(tool, args)})
                ep.step(rendered); prefix.append(turn_dict(tool, args, res))
            else:
                if not evidence_status(it, prefix)["sufficient"]:
                    stats["not_sufficient_after_2_calls"] += 1; return None
                if ep.done:
                    stats["episode_ended"] += 1; return None
                prompt = ep.user_text(); st = evidence_status(it, prefix)
                tgt, gate = final_target(it, prompt, prefix)
                states.append({"state": "final", "prompt": prompt, "target": tgt, "target_kind": "FINAL",
                               "gate": gate, "S_before": st["S"]})
            if states[-1]["target_kind"] != "FINAL":
                stats["no_final"] += 1; return None
            stats["pairs_ok"] += 1; stats[f"kind_{kind}"] += 1
            for s in states:
                stats[f"gate_{s['state']}_{s['gate']}"] += 1
            return {"item_id": r["item_id"], "anchor_turn": ti, "kind": kind, "policy": r["_src"],
                    "level": r["level"], "category": r["category"], "none_gold": r["none_gold"],
                    "component": component(r), "injected_error_key": inject, "states": states,
                    "n_states": len(states)}

        jobs = [(r, ti, why, None) for r, ti, why in picked]
        jobs += [(r, ti, "synth", k) for r, ti, k in synth]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for out in ex.map(build, jobs):
                if out:
                    with _lock:
                        fh.write(json.dumps(out) + "\n"); fh.flush()
        fh.close()
        rows = [json.loads(l) for l in OUT.open()]
        man = {"n_pairs": len(rows), "seed": SEED, "quota": QUOTA, "synth_quota": SYNTH_QUOTA,
               "by_kind": dict(collections.Counter(x["kind"] for x in rows)),
               "by_component": dict(collections.Counter(x["component"] for x in rows)),
               "by_policy": dict(collections.Counter(x["policy"] for x in rows)),
               "states_per_pair": dict(collections.Counter(x["n_states"] for x in rows)),
               "targets": dict(collections.Counter(s["target_kind"] for x in rows for s in x["states"])),
               "gates": dict(collections.Counter(f"{s['state']}:{s['gate']}" for x in rows for s in x["states"])),
               "stats": dict(stats)}
        (RESULTS / "pilot2_pairs.manifest.json").write_text(json.dumps(man, indent=1) + "\n")
        for k, v in man.items():
            if k != "stats":
                log.info(f"  {k}: {v}")
        log.info(f"  stats: {dict(stats)}")
        log.info(f"wrote {rel(OUT)}")


if __name__ == "__main__":
    main()
