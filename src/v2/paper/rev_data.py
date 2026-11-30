#!/usr/bin/env python
"""Build the training sets / fixed inputs for the ablations.

    PYTHONPATH=src python -m v2.paper.rev_data
"""
from __future__ import annotations

import collections
import json

from v2.data.items import read_jsonl
from v2.episode.env import Episode
from v2.paper.rev_common import (FROZEN, HOLDOUT_COHORT, OUT_DATA, SEED, blank_panel,
                                 direct_user, exhaustive_evidence, exhaustive_user, gold_final_target, sha, template_of)
from v2.paper.tables import NO
from v2.paths import ITEMS, ROOT, rel
from v2.util.logging import RunLogger


def write(name, rows, log):
    p = OUT_DATA / f"{name}.jsonl"
    with p.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    h = sha(p); (OUT_DATA / f"{name}.sha256").write_text(h + "\n")
    log.info(f"wrote {rel(p)}: {len(rows)} rows, sha256 {h[:16]}")
    return {"path": rel(p), "n": len(rows), "sha256": h}


def main() -> None:
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    with RunLogger("rev_data") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        frozen = {r["item_id"]: r for r in json.loads(FROZEN.read_text())["items"]}
        train = sorted(i for i, fr in frozen.items() if fr["split"] == "train")
        assert len(train) == 9437, len(train)
        man = {"seed": SEED, "frozen_manifest_sha256": sha(FROZEN), "items_sha256": sha(ITEMS / "items_v1.jsonl"), "files": {}}

        direct, exh, ev_stats = [], [], []
        for iid in train:
            it, fr = items[iid], frozen[iid]
            state = Episode(it).state.model_facing()
            assert not state["history"]
            base = {"item_id": iid, "split": "train", "level": fr["depth"]["level"], "category": fr["category"],
                    "none_gold": bool(NO.search(str(it.gold_answer))), "target": gold_final_target(it), "target_kind": "FINAL",
                    "panels": list(fr["panels"]), "closed": bool(it.answer_space)}
            u = direct_user(state)
            assert "REFERENCE (supervisor" not in u and "Available tools" not in u and "Evidence acquired" not in u
            direct.append({**base, "source": "direct_gold", "prompt": u})
            blk, stt = exhaustive_evidence(it)
            ue = exhaustive_user(state, blk)
            exh.append({**base, "source": "exhaustive_gold", "prompt": ue, "evidence_stats": stt})
            ev_stats.append(stt)
        man["files"]["direct_train"] = write("direct_train", direct, log)
        man["files"]["exhaustive_train"] = write("exhaustive_train", exh, log)
        man["exhaustive_evidence_train_stats"] = {k: round(sum(s[k] for s in ev_stats) / len(ev_stats), 2) for k in ("n_calls", "n_ok", "n_unavailable", "n_values")}
        man["level_counts_train"] = dict(collections.Counter(fr["depth"]["level"] for fr in (frozen[i] for i in train)))
        man["closed_train"] = sum(1 for i in train if items[i].answer_space)

        raw_p = ROOT / "data/v2/ablation/raw.jsonl"
        raw = [json.loads(l) for l in raw_p.open()]
        man["raw_source"] = {"path": rel(raw_p), "sha256": sha(raw_p), "n": len(raw)}
        teacher = [e for e in raw if e["source"] == "teacher_raw"]
        man["recipe_ablation"] = {"conditions": {"recipe1_teacher": {"sources": ["teacher_raw"], "n": len(teacher),
                                                                     "unique_items": len({e["item_id"] for e in teacher})}}}
        man["files"]["recipe1_teacher"] = write("recipe1_teacher", teacher, log)
        keep_c = [e for e in raw if frozen[e["item_id"]]["cohort"] != HOLDOUT_COHORT]
        assert all(frozen[e["item_id"]]["cohort"] != HOLDOUT_COHORT for e in keep_c)
        man["holdout_cohort"] = {"name": HOLDOUT_COHORT, "criterion": "most closed L3 test_public items (fixed a priori)",
                                 "items_by_split": dict(collections.Counter(fr["split"] for fr in frozen.values() if fr["cohort"] == HOLDOUT_COHORT)),
                                 "closed_L3_items_by_split": dict(collections.Counter(fr["split"] for i, fr in frozen.items() if fr["cohort"] == HOLDOUT_COHORT and items[i].answer_space and fr["depth"]["level"].startswith("L3"))),
                                 "subjects_by_split": {s: len({fr["subject_hash"] for fr in frozen.values() if fr["cohort"] == HOLDOUT_COHORT and fr["split"] == s}) for s in ("train", "val", "test_public")},
                                 "raw_examples_removed": len(raw) - len(keep_c), "raw_examples_kept": len(keep_c)}
        man["files"]["raw_holdout_cohort"] = write("raw_holdout_cohort", keep_c, log)

        bp = blank_panel(); man["files"]["blank_panel"] = {"path": rel(bp), "sha256": sha(bp), "size": [768, 256], "mode": "RGB", "value": [0, 0, 0]}
        (OUT_DATA / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
        log.info(json.dumps({k: v for k, v in man.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
