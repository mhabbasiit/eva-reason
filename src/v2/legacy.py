"""Loaders for the shared transport and rendering modules under src/naturalqa and src/imagefirst."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from v2.paths import ROOT

SRC = ROOT / "src"
_CACHE: dict[str, ModuleType] = {}


def _load(alias: str, relpath: str) -> ModuleType:
    if alias in _CACHE:
        return _CACHE[alias]
    path = SRC / relpath
    if not path.exists():
        raise FileNotFoundError(f"module not found: {path}")
    name = f"_ext_{alias}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _CACHE[alias] = mod
    return mod


def transport() -> ModuleType:
    """naturalqa/h1_models.py."""
    return _load("transport", "naturalqa/h1_models.py")


def image_transport() -> ModuleType:
    """naturalqa/image_transport.py."""
    return _load("image_transport", "naturalqa/image_transport.py")


def roi_renderer() -> ModuleType:
    """imagefirst/render_roi_v2.py."""
    return _load("roi_renderer", "imagefirst/render_roi_v2.py")
