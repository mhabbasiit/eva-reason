#!/usr/bin/env python
"""Run-scoped logging."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from v2.paths import LOGS
from v2.util.provenance import utc_now


def run_id(stage: str) -> str:
    return f"{stage}-{time.strftime('%Y%m%d-%H%M%S')}"


class RunLogger:
    """Append-only JSONL event log for one run."""

    def __init__(self, stage: str, rid: str | None = None, echo: bool = True):
        self.stage = stage
        self.run_id = rid or run_id(stage)
        self.echo = echo
        self.t0 = time.time()
        LOGS.mkdir(parents=True, exist_ok=True)
        self.path = LOGS / f"{self.run_id}.jsonl"
        self._fh = open(self.path, "a", buffering=1)
        self.event("run_start", stage=stage, run_id=self.run_id, utc=utc_now())

    def event(self, kind: str, **fields: Any) -> None:
        rec = {"t": round(time.time() - self.t0, 3), "kind": kind, **fields}
        self._fh.write(json.dumps(rec, default=str) + "\n")

    def info(self, msg: str, **fields: Any) -> None:
        self.event("info", msg=msg, **fields)
        if self.echo:
            print(msg, flush=True)

    def warn(self, msg: str, **fields: Any) -> None:
        self.event("warn", msg=msg, **fields)
        if self.echo:
            print(f"WARNING: {msg}", file=sys.stderr, flush=True)

    def table(self, title: str, rows: list[dict]) -> None:
        """Log a small table and print it aligned."""
        self.event("table", title=title, rows=rows)
        if not self.echo or not rows:
            return
        cols = list(rows[0].keys())
        w = {c: max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
        print(f"\n{title}")
        print("  " + "  ".join(str(c).ljust(w[c]) for c in cols))
        for r in rows:
            print("  " + "  ".join(str(r.get(c, "")).ljust(w[c]) for c in cols))
        print(flush=True)

    def close(self, **fields: Any) -> None:
        self.event("run_end", seconds=round(time.time() - self.t0, 1), **fields)
        self._fh.close()
        if self.echo:
            print(f"\nlog: {self.path}", flush=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close(ok=exc[0] is None)
        return False
