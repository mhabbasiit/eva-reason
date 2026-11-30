#!/usr/bin/env python
"""Open-loop (no-evidence-feedback) acquisition with the FROZEN EVA-Reason checkpoint.

    PYTHONPATH=src python -m v2.paper.rev_openloop --smoke 5 --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_openloop --shard 0/2 --device cuda:0
    PYTHONPATH=src python -m v2.paper.rev_openloop --merge
    PYTHONPATH=src python -m v2.paper.rev_openloop --report
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import statistics as st
import time

from v2.data.items import read_jsonl
from v2.data.sufficiency import analyse
from v2.episode.env import DEFAULT_MAX_TURNS
from v2.episode.parser import FINAL, ParseError, parse
from v2.eval.canonical import canonicalize_closed, score_canonical
from v2.eval.frontier_baseline import OUT, _panel_path, frozen_split, score
from v2.paper.rev_common import EVA_ADAPTER, EVA_TAG
from v2.paper.rev_eval import final_turn, generate
from v2.paper.rev_stats import cluster_boot, sign_flip
from v2.paper.tables import boot, lenient_ok, mcnemar
from v2.paths import ITEMS, rel
from v2.paper.rev_common import OUT_RES
from v2.router.semantic import RoutedEpisode
from v2.teacher.prompts import system_prompt, user_prompt
from v2.util.logging import RunLogger

TAG = "qwen_abl_raw_openloop"
ACK = "Request recorded; evidence value withheld until acquisition is complete."
SYSTEM_REVEAL = """You are an expert neuroimaging analyst answering one question about one subject's brain MRI.

The evidence you requested has now been retrieved and is given below. No further tool calls are possible in this setting.

Respond with a single valid JSON object and nothing else:
  {"thought": "<how the evidence supports this conclusion>", "action": "FINAL", "answer": "<your answer>"}

Guidance:
- A measurement is a measured quantity, never a judgement. Interpretation is yours.
- For a question with answer options, "answer" must be exactly one of the listed options, verbatim.
- Do not write any text outside the JSON object."""


def n_scalars(obs) -> int:
    if not isinstance(obs, dict) or "error" in obs:
        return 0
    v = obs.get("value")
    if isinstance(v, (int, float)):
        return 1
    if isinstance(v, dict):
        return sum(1 for x in v.values() if isinstance(x, (int, float))) or 1
    return 1


def render_evidence(acquired) -> str:
    if not acquired:
        return "Evidence retrieved for the requests you made: none of your requests returned a value."
    lines = [f"  {c} -> {json.dumps(o)}" for c, o in acquired]
    return "Evidence retrieved for the requests you made (all at once, in the order requested):\n" + "\n".join(lines)


def reveal_user(state_text: str, acquired) -> str:
    """The original first-turn user text minus the tool schema and turn counter, plus the revealed evidence block."""
    keep = []
    for block in state_text.split("\n\n"):
        if block.startswith("Available tools:") or block.startswith("Evidence acquired so far:") or block.startswith("Turns used:") or block.startswith("Call one tool"):
            continue
        keep.append(block)
    return "\n\n".join(keep) + "\n\n" + render_evidence(acquired) + "\n\nGive your final answer. Return the single JSON object now."


def run_item(it, fr, device, verbose=False):
    panels = tuple(_panel_path(p) for p in fr["panels"])
    ep = RoutedEpisode(it, max_turns=DEFAULT_MAX_TURNS)
    sysp = system_prompt()
    acquired, requested, raw_outputs, prompts = [], [], [], []
    t0 = time.time(); n_calls = n_ok = 0; final_in_acq = None
    while not ep.done:
        usr = user_prompt(ep.state); prompts.append(usr)
        raw = generate(sysp, usr, panels, device, str(EVA_ADAPTER))
        raw_outputs.append(raw)
        p = parse(raw)
        if not isinstance(p, ParseError) and p.kind == FINAL:
            final_in_acq = p.answer
            break
        turn = ep.step(raw)                      # routed + executed exactly as usual
        if turn.kind == "TOOL_CALL":
            n_calls += 1
            real = turn.observation
            if turn.outcome == "ok":
                n_ok += 1; acquired.append((turn.call, real))
            requested.append(turn.call)
            turn.observation = {"note": ACK, "request": turn.call} if turn.outcome == "ok" else real
        if verbose:
            print(f"  turn {len(ep.state.turns)}: {raw.strip()[:160]}\n    -> shown back: {json.dumps(turn.observation)[:160]}")
    ru = reveal_user(prompts[0], acquired)
    assert "Available tools" not in ru and "Turns used" not in ru
    raw2, final, forced, stop = final_turn(SYSTEM_REVEAL, ru, panels, device, str(EVA_ADAPTER))
    if verbose:
        print("  --- REVEAL PROMPT ---\n" + ru + "\n  --- MODEL FINAL ---\n  " + raw2.strip()[:400])
    resolved, rule = canonicalize_closed(final, it.answer_space)
    tr = {"item_id": it.item_id, "baseline": TAG, "panels": [p.name for p in panels], "condition": "open_loop_no_evidence_feedback",
          "acquisition_prompts": prompts, "acquisition_outputs": raw_outputs, "requested_calls": requested,
          "acquired": [{"call": c, "observation": o} for c, o in acquired], "final_in_acquisition_phase": final_in_acq,
          "reveal_prompt": ru, "reveal_output": raw2, "forced_final": forced, "final_answer": final, "stop_reason": stop,
          "turns": [t.to_dict() for t in ep.state.turns], "acquisition_stop_reason": ep.state.stop_reason or "final_emitted",
          "routing": ep.routing_events, "telemetry": {"model_calls": len(raw_outputs) + (2 if forced else 1), "latency_s": round(time.time() - t0, 2)},
          "backend_failed": False, "backend_errors": []}
    pred = {"item_id": it.item_id, "baseline": TAG, "cohort": it.cohort, "category": it.category, "question_type": it.question_type,
            "level": fr["depth"]["level"], "final_answer": final, "raw_final_answer": final, "canonical_final_answer": resolved, "canon_rule": rule,
            "gold_answer": it.gold_answer, "correct_raw": score(final, it.gold_answer, it.answer_space),
            "correct": score_canonical(final, it.gold_answer, it.answer_space), "correct_lenient": lenient_ok(final, it.gold_answer, it.answer_space),
            "scored_objectively": True, "n_tool_calls": n_calls, "n_successful_calls": n_ok, "n_values_revealed": sum(n_scalars(o) for _, o in acquired),
            "distinct_calls": len(set(requested)), "stop_reason": stop, "forced_final": forced, "backend_failed": False, "n_backend_errors": 0,
            "final_before_any_request": bool(final_in_acq is not None and n_calls == 0)}
    return tr, pred


def l3_items():
    pairs, bad = frozen_split("test_public"); assert not bad
    return [(it, fr) for it, fr in pairs if it.answer_space and fr["depth"]["level"].startswith("L3")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--smoke", type=int, default=0); ap.add_argument("--merge", action="store_true"); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    shard = tuple(int(x) for x in a.shard.split("/"))
    with RunLogger(f"rev_openloop_{a.shard.replace('/', '_')}") as log:
        if a.merge:
            for kind in ("predictions", "trajectories"):
                base = OUT / f"{TAG}_test_public_{kind}.jsonl"; rows = {}
                for f in [base] + sorted(OUT.glob(f"{TAG}_test_public_{kind}.shard*.jsonl")):
                    if f.exists():
                        for l in f.open():
                            r = json.loads(l); rows[r["item_id"]] = l
                base.write_text("".join(rows[k] for k in sorted(rows))); log.info(f"merged {len(rows)} -> {rel(base)}")
            return
        if a.report:
            return report(log)
        pairs = l3_items()
        if a.smoke:
            for it, fr in pairs[:a.smoke]:
                print("=" * 100); print("ITEM", it.item_id, "|", it.asked()); print("OPTIONS:", it.answer_space)
                tr, pred = run_item(it, fr, a.device, verbose=True)
                print("  gold:", it.gold_answer, "| final:", pred["final_answer"], "| correct:", pred["correct"],
                      "| calls:", pred["n_tool_calls"], "ok:", pred["n_successful_calls"], "values revealed:", pred["n_values_revealed"], "| forced:", pred["forced_final"])
            return
        tp = OUT / f"{TAG}_test_public_trajectories.jsonl"; pp = OUT / f"{TAG}_test_public_predictions.jsonl"
        done = {json.loads(l)["item_id"] for l in tp.open()} if tp.exists() else set()
        todo = [(it, fr) for it, fr in pairs if it.item_id not in done]
        if shard[1] > 1:
            todo = [x for i, x in enumerate(todo) if i % shard[1] == shard[0]]
            tp = tp.with_suffix(f".shard{shard[0]}.jsonl"); pp = pp.with_suffix(f".shard{shard[0]}.jsonl")
        log.info(f"{TAG}: {len(pairs)} L3 items, {len(todo)} to run")
        tf, pf = tp.open("a"), pp.open("a"); t0 = time.time()
        for n, (it, fr) in enumerate(todo, 1):
            tr, pred = run_item(it, fr, a.device)
            tf.write(json.dumps(tr, default=str) + "\n"); tf.flush(); pf.write(json.dumps(pred, default=str) + "\n"); pf.flush()
            if n % 25 == 0:
                el = time.time() - t0; log.info(f"{n}/{len(todo)} in {el:.0f}s (eta {el/n*(len(todo)-n):.0f}s)")
        tf.close(); pf.close(); log.info("done")


def _ident(call: str) -> str:
    """measurement identity of a bound call."""
    return call


def _extra(have, O, OT, E, ET, subj):
    """K-O."""
    unprod = [i for i in have if OT[i]["acquisition_stop_reason"] == "unproductive"]
    final_acq = [i for i in have if OT[i]["final_in_acquisition_phase"] is not None]
    other = [i for i in have if i not in set(unprod) | set(final_acq)]
    uniq = [len({d["call"] for d in OT[i]["acquired"]}) for i in have]
    dup = []
    for i in have:
        req = OT[i]["requested_calls"]; seen = set(); d = 0
        for c in req:
            if c in seen:
                d += 1
            seen.add(c)
        dup.append((d, len(req)))
    acc = lambda ids: {"n": len(ids), "correct": sum(1 for i in ids if O[i]["correct"]), "acc": round(100 * sum(1 for i in ids if O[i]["correct"]) / len(ids), 1)} if ids else {"n": 0}
    matched = [i for i in have if {d["call"] for d in OT[i]["acquired"]} == {t["call"] for t in ET[i]["turns"] if t["kind"] == "TOOL_CALL" and t.get("outcome") == "ok"}]
    a = {i: int(bool(E[i]["correct"])) for i in matched}; b = {i: int(bool(O[i]["correct"])) for i in matched}
    x = sum(1 for i in matched if a[i] and not b[i]); y = sum(1 for i in matched if b[i] and not a[i])
    out_m = {"n": len(matched), "pct_of_all": round(100 * len(matched) / len(have), 1)}
    if matched:
        lo, hi = boot(matched, a, b); cci, ns = cluster_boot(matched, a, b, subj); pf_, _, _ = sign_flip(matched, a, b, subj)
        out_m.update({"eva_acc": round(100 * sum(a.values()) / len(matched), 1), "openloop_acc": round(100 * sum(b.values()) / len(matched), 1),
                      "delta_pp": round(100 * (sum(a.values()) - sum(b.values())) / len(matched), 1), "discordant_eva_only_openloop_only": [x, y],
                      "item_mcnemar_p_exact": mcnemar(x, y), "item_boot_ci95": [round(lo, 1), round(hi, 1)], "subject_ci95": cci, "subject_signflip_p": pf_,
                      "answer_changed": sum(1 for i in matched if O[i]["final_answer"] != E[i]["final_answer"]),
                      "answer_changed_pct": round(100 * sum(1 for i in matched if O[i]["final_answer"] != E[i]["final_answer"]) / len(matched), 1)})
    return {"K_unproductive_termination": {"n": len(unprod), "pct": round(100 * len(unprod) / len(have), 1)},
            "K_other_termination": {"final_during_acquisition": len(final_acq), "turn_cap_or_other": len(other)},
            "L_mean_unique_successful_identities": round(st.mean(uniq), 2),
            "M_duplicate_request_fraction": round(sum(d for d, _ in dup) / max(1, sum(t for _, t in dup)), 3),
            "N_accuracy_by_termination": {"FINAL during acquisition": acc(final_acq), "unproductive rule": acc(unprod), "turn cap / other": acc(other)},
            "O_matched_acquisition_set": out_m}


def report(log):
    items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
    pairs = l3_items(); ids = sorted(it.item_id for it, _ in pairs)
    frz = {it.item_id: fr for it, fr in pairs}; subj = {i: frz[i]["subject_hash"] for i in ids}
    O = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{TAG}_test_public_predictions.jsonl").open()}
    OT = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{TAG}_test_public_trajectories.jsonl").open()}
    E = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{EVA_TAG}_test_public_predictions.canon.jsonl").open()}
    ET = {json.loads(l)["item_id"]: json.loads(l) for l in (OUT / f"{EVA_TAG}_test_public_trajectories.jsonl").open()}
    have = [i for i in ids if i in O]
    a = {i: int(bool(E[i]["correct"])) for i in have}; b = {i: int(bool(O[i]["correct"])) for i in have}
    x = sum(1 for i in have if a[i] and not b[i]); y = sum(1 for i in have if b[i] and not a[i])
    lo, hi = boot(have, a, b); cci, ns = cluster_boot(have, a, b, subj); pf_, kind, _ = sign_flip(have, a, b, subj)
    jac, diff, same = [], [], 0
    for i in have:
        oo = set(OT[i]["requested_calls"]); ee = {t["call"] for t in ET[i]["turns"] if t["kind"] == "TOOL_CALL" and t.get("call")}
        same += oo == ee
        jac.append(len(oo & ee) / len(oo | ee) if (oo | ee) else 1.0); diff.append(len(oo ^ ee))
    reach = nsx = 0
    for i in have:
        an = analyse(items[i], {"turns": OT[i]["turns"]})
        if an["scorable"]:
            nsx += 1; reach += an["sufficiency_turn"] is not None
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "n": len(have), "condition": "open-loop: no returned value is visible during acquisition; all values revealed once, then one FINAL, no tools",
           "checkpoint": "data/v2/checkpoints/eva-reason-abl-raw/best (frozen, identical to the normal run)",
           "A_accuracy": {"EVA normal": {"correct": sum(a.values()), "n": len(have), "acc": round(100 * sum(a.values()) / len(have), 1)},
                          "open-loop": {"correct": sum(b.values()), "n": len(have), "acc": round(100 * sum(b.values()) / len(have), 1)}},
           "B_paired_delta_pp": round(100 * (sum(a.values()) - sum(b.values())) / len(have), 1),
           "C_subject_cluster_ci95": cci, "C_subject_signflip_p": pf_, "C_n_subjects": ns, "C_signflip_method": kind,
           "D_item_mcnemar_p_exact": mcnemar(x, y), "D_discordant_eva_only_openloop_only": [x, y], "D_item_boot_ci95": [round(lo, 1), round(hi, 1)],
           "E_answer_rate": round(100 * sum(1 for i in have if O[i]["final_answer"] is not None) / len(have), 1),
           "F_mean_tool_calls_attempted": round(st.mean(O[i]["n_tool_calls"] for i in have), 2),
           "G_mean_successful_calls": round(st.mean(O[i]["n_successful_calls"] for i in have), 2),
           "H_mean_scalar_values_revealed": round(st.mean(O[i]["n_values_revealed"] for i in have), 2),
           "I_answer_changed_vs_normal": {"n": sum(1 for i in have if O[i]["final_answer"] != E[i]["final_answer"]),
                                          "pct": round(100 * sum(1 for i in have if O[i]["final_answer"] != E[i]["final_answer"]) / len(have), 1)},
           "J_acquisition_overlap": {"exact_same_request_set": same, "exact_same_pct": round(100 * same / len(have), 1),
                                     "mean_jaccard": round(st.mean(jac), 3), "mean_differing_requests": round(st.mean(diff), 2)},
           "final_before_any_request": sum(1 for i in have if O[i]["final_before_any_request"]),
           "forced_final": sum(1 for i in have if O[i]["forced_final"]),
           "reach_sufficiency_L3": {"reached": reach, "n_scorable": nsx, "rate": round(100 * reach / nsx, 1) if nsx else None},
           "eva_reference": {"mean_tool_calls": round(st.mean(E[i]["n_tool_calls"] for i in have), 2)},
           **_extra(have, O, OT, E, ET, subj),
           "artifacts": {rel(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT / f"{TAG}_test_public_predictions.jsonl", OUT / f"{TAG}_test_public_trajectories.jsonl")}}
    OUT_RES.mkdir(parents=True, exist_ok=True)
    (OUT_RES / "openloop.json").write_text(json.dumps(out, indent=1) + "\n")
    md = ["# Open-loop (no evidence feedback) acquisition — frozen EVA-Reason checkpoint, L3 test_public", "",
          f"n = {out['n']} | {out['condition']}", "",
          "| Metric | EVA normal | Open-loop |", "|---|---:|---:|",
          "| L3 accuracy | %.1f (%d/%d) | %.1f (%d/%d) |" % (out["A_accuracy"]["EVA normal"]["acc"], out["A_accuracy"]["EVA normal"]["correct"], out["n"], out["A_accuracy"]["open-loop"]["acc"], out["A_accuracy"]["open-loop"]["correct"], out["n"]),
          "| Answer rate | 100.0 | %.1f |" % out["E_answer_rate"],
          "| Mean tool calls attempted | %.2f | %.2f |" % (out["eva_reference"]["mean_tool_calls"], out["F_mean_tool_calls_attempted"]),
          "| Mean successful calls | — | %.2f |" % out["G_mean_successful_calls"],
          "| Mean scalar values revealed | — | %.2f |" % out["H_mean_scalar_values_revealed"], "",
          "Paired EVA − open-loop: **%+.1f pp**; subject-cluster 95%% CI [%+.1f, %+.1f], subject sign-flip p = %.4g; exact McNemar p = %.4g (discordant %d / %d), item CI [%+.1f, %+.1f]." % (
              out["B_paired_delta_pp"], *out["C_subject_cluster_ci95"], out["C_subject_signflip_p"], out["D_item_mcnemar_p_exact"], *out["D_discordant_eva_only_openloop_only"], *out["D_item_boot_ci95"]), "",
          "K-O: unproductive-rule terminations %d (%.1f%%); FINAL during acquisition %d; turn-cap/other %d. Mean UNIQUE successful identities %.2f. Duplicate share of attempted calls %.3f. "
          "Accuracy by termination: FINAL-during-acquisition %s, unproductive %s, turn-cap/other %s. Matched-acquisition-set subset: %s." % (
              out["K_unproductive_termination"]["n"], out["K_unproductive_termination"]["pct"], out["K_other_termination"]["final_during_acquisition"], out["K_other_termination"]["turn_cap_or_other"],
              out["L_mean_unique_successful_identities"], out["M_duplicate_request_fraction"],
              json.dumps(out["N_accuracy_by_termination"]["FINAL during acquisition"]), json.dumps(out["N_accuracy_by_termination"]["unproductive rule"]), json.dumps(out["N_accuracy_by_termination"]["turn cap / other"]),
              json.dumps(out["O_matched_acquisition_set"])), "",
          "Final answer differs from the normal run on %d/%d items (%.1f%%). Acquisition overlap with the normal run: identical request set on %d items (%.1f%%), mean Jaccard %.3f, mean differing requests %.2f. "
          "FINAL emitted before any request: %d. Forced FINAL at reveal: %d. Reach-sufficiency (v6) of the open-loop request set: %s." % (
              out["I_answer_changed_vs_normal"]["n"], out["n"], out["I_answer_changed_vs_normal"]["pct"], out["J_acquisition_overlap"]["exact_same_request_set"], out["J_acquisition_overlap"]["exact_same_pct"],
              out["J_acquisition_overlap"]["mean_jaccard"], out["J_acquisition_overlap"]["mean_differing_requests"], out["final_before_any_request"], out["forced_final"],
              f"{out['reach_sufficiency_L3']['reached']}/{out['reach_sufficiency_L3']['n_scorable']} = {out['reach_sufficiency_L3']['rate']}%"), ""]
    (OUT_RES / "openloop.md").write_text("\n".join(md) + "\n"); log.info("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
