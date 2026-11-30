#!/usr/bin/env python
"""Per-family L3 breakdown of the 3-shot sensitivity run."""
from __future__ import annotations

import csv
import datetime as dt
import json

from v2.data.items import read_jsonl
from v2.eval.frontier_baseline import OUT, frozen_split
from v2.paper.rev_common import OUT_RES, sha
from v2.paper.rev_fewshot import ARMS
from v2.paper.rev_report import load
from v2.paper.tables import mcnemar
from v2.paths import ITEMS, rel
from v2.util.logging import RunLogger

FAMS = ("Anatomy", "Reasoning", "Presence")
EXPECT = {"Anatomy": 57, "Reasoning": 93, "Presence": 75}


def main() -> None:
    with RunLogger("rev_fewshot_families") as log:
        items = {i.item_id: i for i in read_jsonl(ITEMS / "items_v1.jsonl")}
        pairs, bad = frozen_split("test_public"); assert not bad
        frz = {it.item_id: fr for it, fr in pairs}
        l3 = sorted(it.item_id for it, fr in pairs if it.answer_space and fr["depth"]["level"].startswith("L3"))
        cells = {f: [i for i in l3 if items[i].category == f] for f in FAMS}
        assert {f: len(v) for f, v in cells.items()} == EXPECT, {f: len(v) for f, v in cells.items()}
        assert sum(len(v) for v in cells.values()) == len(l3) == 225

        out = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
               "scope": "frozen test_public L3 (225 closed items), canonical strict exact match",
               "method": __doc__.strip(), "cells_n": {f: len(v) for f, v in cells.items()},
               "models": {}, "artifacts": {}}
        rows = []
        for arm, name in ARMS.items():
            p0 = OUT / f"{arm}_test_public_predictions.canon.jsonl"
            p3 = OUT / f"{arm}_fs3_test_public_predictions.canon.jsonl"
            if not p3.exists():
                log.info(f"[absent] {arm}"); continue
            Z, F = load(p0), load(p3)
            m = {"arm": arm, "families": {}, "L3_total": {}}
            for f in FAMS:
                ids = [i for i in cells[f] if i in Z and i in F]
                z = sum(int(bool(Z[i]["correct"])) for i in ids); t = sum(int(bool(F[i]["correct"])) for i in ids)
                a = sum(1 for i in ids if F[i]["correct"] and not Z[i]["correct"])
                b = sum(1 for i in ids if Z[i]["correct"] and not F[i]["correct"])
                m["families"][f] = {"n": len(ids), "zero_shot_correct": z, "three_shot_correct": t,
                                    "zero_shot_acc": round(100 * z / len(ids), 1), "three_shot_acc": round(100 * t / len(ids), 1),
                                    "delta_pp": round(100 * (t - z) / len(ids), 1),
                                    "gained_3shot_only": a, "lost_zeroshot_only": b,
                                    "mcnemar_p_exact_two_sided": round(mcnemar(a, b), 4)}
                rows.append({"model": name, "family": f, **m["families"][f]})
            ids = [i for i in l3 if i in Z and i in F]
            z = sum(int(bool(Z[i]["correct"])) for i in ids); t = sum(int(bool(F[i]["correct"])) for i in ids)
            m["L3_total"] = {"n": len(ids), "zero_shot_correct": z, "three_shot_correct": t,
                             "zero_shot_acc": round(100 * z / len(ids), 1), "three_shot_acc": round(100 * t / len(ids), 1),
                             "delta_pp": round(100 * (t - z) / len(ids), 1)}
            rows.append({"model": name, "family": "L3 total", **m["L3_total"], "gained_3shot_only": None,
                         "lost_zeroshot_only": None, "mcnemar_p_exact_two_sided": None})
            out["models"][name] = m
            out["artifacts"][rel(p0)] = sha(p0); out["artifacts"][rel(p3)] = sha(p3)

        with (OUT_RES / "fewshot_families.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        (OUT_RES / "fewshot_families.json").write_text(json.dumps(out, indent=1) + "\n")

        md = ["# 3-shot vs zero-shot by L3 family — frozen test_public, canonical strict exact match", "",
              "Anatomy n=%d, Reasoning n=%d, Presence n=%d (225 L3 items in total). No new model calls: both columns are read "
              "from the canonical prediction files. `gained` / `lost` are the discordant item counts (3-shot correct where "
              "zero-shot was wrong, and the reverse)." % (EXPECT["Anatomy"], EXPECT["Reasoning"], EXPECT["Presence"]), "",
              "| Model | Family | n | zero-shot | 3-shot | Δ (pp) | gained | lost | McNemar p |", "|---|---|---:|---|---|---:|---:|---:|---:|"]
        for name, m in out["models"].items():
            for f in FAMS:
                r = m["families"][f]
                md.append("| %s | %s | %d | %.1f%% (%d/%d) | %.1f%% (%d/%d) | %+.1f | %d | %d | %.4f |" %
                          (name, f, r["n"], r["zero_shot_acc"], r["zero_shot_correct"], r["n"],
                           r["three_shot_acc"], r["three_shot_correct"], r["n"], r["delta_pp"],
                           r["gained_3shot_only"], r["lost_zeroshot_only"], r["mcnemar_p_exact_two_sided"]))
            r = m["L3_total"]
            md.append("| %s | **L3 total** | %d | **%.1f%% (%d/%d)** | **%.1f%% (%d/%d)** | **%+.1f** | | | |" %
                      (name, r["n"], r["zero_shot_acc"], r["zero_shot_correct"], r["n"],
                       r["three_shot_acc"], r["three_shot_correct"], r["n"], r["delta_pp"]))
        md += ["", "Artifacts (sha256): " + ", ".join(f"`{k}` {v[:12]}" for k, v in out["artifacts"].items()), ""]
        (OUT_RES / "fewshot_families.md").write_text("\n".join(md) + "\n"); log.info("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
