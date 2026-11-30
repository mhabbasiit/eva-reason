#!/usr/bin/env python
"""Content-addressed cache for model responses."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from v2.paths import CACHE
from v2.util.provenance import sha256_obj, utc_now


class ResponseCache:
    """Sharded JSON file cache."""

    def __init__(self, namespace: str, root: Path | None = None):
        self.namespace = namespace
        self.root = (root or CACHE) / namespace
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self.corrupt = 0

    @staticmethod
    def key(request: dict[str, Any]) -> str:
        return sha256_obj(request)

    def _path(self, k: str) -> Path:
        return self.root / k[:2] / k[2:4] / f"{k}.json"

    def get(self, request: dict[str, Any]) -> dict | None:
        """Miss on absent OR unreadable."""
        p = self._path(self.key(request))
        if not p.exists():
            self.misses += 1
            return None
        try:
            payload = json.loads(p.read_text())["response"]
        except (json.JSONDecodeError, KeyError, OSError):
            self.misses += 1
            self.corrupt += 1
            return None
        self.hits += 1
        return payload

    def put(self, request: dict[str, Any], response: dict[str, Any]) -> str:
        """Atomic."""
        k = self.key(request)
        p = self._path(k)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():                           # entries are immutable once written
            return k
        body = json.dumps({"key": k, "namespace": self.namespace,
                           "written_utc": utc_now(), "request": request,
                           "response": response}, indent=1, default=str)
        fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                fh.write(body)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, p)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return k

    def stats(self) -> dict:
        n = self.hits + self.misses
        return {"namespace": self.namespace, "hits": self.hits, "misses": self.misses,
                "corrupt_entries_skipped": self.corrupt,
                "hit_rate": round(self.hits / n, 4) if n else None}
