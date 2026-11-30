#!/usr/bin/env python
"""Tool contract."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ToolArg:
    name: str
    description: str
    choices: tuple[str, ...] | None = None   # closed vocabulary, when there is one
    required: bool = True

    def schema(self) -> dict:
        d: dict[str, Any] = {"name": self.name, "description": self.description,
                             "required": self.required}
        if self.choices:
            d["choices"] = list(self.choices)
        return d


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: tuple[ToolArg, ...]
    returns: str
    handler: Callable[..., "ToolResult"] = field(repr=False, default=None)

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description,
                "arguments": [a.schema() for a in self.args], "returns": self.returns}

    def validate(self, args: dict, choices: dict[str, list] | None = None) -> str | None:
        """None if the call is well-formed, else a human-readable reason."""
        if not isinstance(args, dict):
            return "arguments must be an object"
        known = {a.name for a in self.args}
        unknown = sorted(set(args) - known)
        if unknown:
            return (f"unknown argument(s) {unknown} for tool '{self.name}'; "
                    f"expected {sorted(known)}")
        choices = choices or {}
        for a in self.args:
            if a.name not in args:
                if a.required:
                    return f"missing required argument '{a.name}' for tool '{self.name}'"
                continue
            v = args[a.name]
            allowed = choices.get(a.name, a.choices)
            if allowed is not None and v not in allowed:
                return (f"'{v}' is not a valid value for '{a.name}'; "
                        f"choose one of {list(allowed)}")
        return None


@dataclass(frozen=True)
class ToolResult:
    """A tool's answer."""
    ok: bool
    value: Any = None
    unit: str | None = None
    detail: str | None = None
    error: str | None = None

    def observation(self) -> dict:
        """The JSON the model sees."""
        if not self.ok:
            return {"error": self.error}
        o: dict[str, Any] = {"value": self.value}
        if self.unit:
            o["unit"] = self.unit
        if self.detail:
            o["note"] = self.detail
        return o


def err(msg: str) -> ToolResult:
    return ToolResult(ok=False, error=msg)


def ok(value, unit: str | None = None, detail: str | None = None) -> ToolResult:
    return ToolResult(ok=True, value=value, unit=unit, detail=detail)
