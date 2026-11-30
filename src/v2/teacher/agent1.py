#!/usr/bin/env python
"""Agent 1."""
from __future__ import annotations

import collections
import time

from v2.episode.env import DEFAULT_MAX_TURNS, Episode
from v2.episode.trajectory import from_episode
from v2.teacher.prompts import system_prompt, user_prompt
from v2.tools.registry import available_tools
from v2.util.llm import Backend

MAX_BACKEND_RETRIES = 3
RETRY_BACKOFF_S = (2, 8, 20)


def run_episode(backend: Backend, item, max_turns: int = DEFAULT_MAX_TURNS,
                candidate_index: int = 0, sleep=time.sleep,
                system: str | None = None, episode_cls=Episode) -> dict:
    """One candidate pathway."""
    ep = episode_cls(item, max_turns=max_turns)          # Episode, or a routed execution layer
    sys_p = system or system_prompt()
    prompts, backend_errors = [], []
    api_calls, api_latency, api_usage = 0, 0.0, collections.Counter()

    while not ep.done:
        usr_p = user_prompt(ep.state)
        prompts.append(usr_p)
        resp = None
        for attempt in range(MAX_BACKEND_RETRIES):
            resp = backend.complete(sys_p, usr_p)
            if resp.ok:
                break
            backend_errors.append({"turn": len(ep.state.turns) + 1, "attempt": attempt + 1,
                                   "error": resp.error, "http": resp.http})
            if attempt < MAX_BACKEND_RETRIES - 1:
                sleep(RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)])
        if resp is None or not resp.ok:
            ep.state.done = True
            ep.state.stop_reason = "backend_failure"
            break
        api_calls += 1
        api_latency += float(resp.latency_s or 0.0)
        for k, v in (resp.usage or {}).items():
            if isinstance(v, (int, float)):
                api_usage[k] += v
        ep.step(resp.text)

    tr = from_episode(ep, generator=backend.name, prompts=prompts,
                      system_prompt=sys_p)
    d = tr.to_dict()
    d["candidate_index"] = candidate_index
    d["tools_offered"] = available_tools(item)
    d["backend_errors"] = backend_errors
    d["backend_failed"] = ep.state.stop_reason == "backend_failure"
    d["dry_run"] = not backend.is_live
    d["system_prompt_overridden"] = system is not None
    d["telemetry"] = {"model_calls": api_calls, "latency_s": round(api_latency, 3), "usage": dict(api_usage)}
    if getattr(ep, "routing_events", None) is not None:
        d["routing"] = ep.routing_events
    return d
