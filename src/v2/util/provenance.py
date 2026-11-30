#!/usr/bin/env python
"""Hashing, config freezing and manifest writing."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from v2.paths import ROOT, rel


def sha256_file(path: str | Path, _chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(_chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_obj(obj: Any) -> str:
    """Stable hash of a JSON-serialisable object (sorted keys, compact separators)."""
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                   default=str).encode())


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_head() -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=15)
        return r.stdout.strip() or None
    except Exception:
        return None


def environment() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "executable": sys.executable, "root": str(ROOT), "git_head": _git_head()}


def input_record(paths: list[str | Path]) -> list[dict]:
    """One record per input file."""
    out = []
    for p in paths:
        p = Path(p)
        out.append({"path": rel(p), "exists": p.exists(),
                    "bytes": p.stat().st_size if p.exists() else None,
                    "sha256": sha256_file(p) if p.exists() else None})
    return out


def write_manifest(path: str | Path, *, produced_by: str, inputs: list[str | Path],
                   config: dict | None = None, outputs: list[str | Path] | None = None,
                   **extra) -> Path:
    """Write a provenance manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"produced_by": produced_by, "written_utc": utc_now(),
           "environment": environment(), "inputs": input_record(inputs),
           "config": config, "outputs": input_record(outputs or []), **extra}
    path.write_text(json.dumps(doc, indent=1, sort_keys=False, default=str) + "\n")
    return path


def hash_gate(expect: dict[str, str | None], *, label: str = "HASH GATE") -> bool:
    """Verify input hashes before an expensive or irreversible step."""
    print(f"=== {label} ===")
    ok = True
    for f, exp in expect.items():
        p = ROOT / f
        if not p.exists():
            print(f"  MISSING  {f}")
            ok = False
            continue
        got = sha256_file(p)
        if exp is None:
            print(f"  RECORD   {f}\n           {got[:48]}")
        else:
            m = got.startswith(exp)
            ok &= m
            print(f"  {'MATCH   ' if m else 'MISMATCH'} {f}\n           {got[:48]}")
    print(f"  gate {'PASS' if ok else 'FAIL'}\n", flush=True)
    return ok
