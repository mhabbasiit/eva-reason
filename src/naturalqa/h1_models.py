#!/usr/bin/env python
"""Model registry and text transport for the frontier models (Vertex AI and an OpenAI-compatible API gateway)."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJ = os.environ.get("GCP_PROJECT", "")
GW = os.environ.get("LLM_GATEWAY_URL", "") + "/v1/chat/completions"
GW_MODELS = os.environ.get("LLM_GATEWAY_URL", "") + "/v1/models"
G = next((str(p) for p in (Path.home() / "google-cloud-sdk" / "bin" / "gcloud",)
           if p.exists()), "gcloud")


REGISTRY = {
    "claude-sonnet-4-6": dict(provider="vertex", family="anthropic", model_id="claude-sonnet-4-6",
                              location="us-east5", surface="rawPredict",
                              decoding=dict(temperature=1, max_tokens=4096, thinking_budget=2048)),
    "claude-sonnet-5": dict(provider="api-gateway", family="anthropic-gw", model_id="claude-sonnet-5",
                            location=GW, surface="openai-compatible chat/completions",
                            decoding=dict(max_tokens=4096, temperature=0)),
    "claude-opus-5": dict(provider="api-gateway", family="anthropic-gw", model_id="claude-opus-5",
                          location=GW, surface="openai-compatible chat/completions",
                          decoding=dict(max_tokens=4096, temperature=0)),
    "gemini-2.5-pro": dict(provider="vertex", family="google", model_id="gemini-2.5-pro",
                           location="us-central1", surface="generateContent",
                           decoding=dict(temperature=0, maxOutputTokens=4096,
                                         thinkingConfig=dict(thinkingBudget=2048, includeThoughts=False))),
    "gemini-2.5-flash": dict(provider="vertex", family="google", model_id="gemini-2.5-flash",
                             location="us-central1", surface="generateContent",
                             decoding=dict(temperature=0, maxOutputTokens=4096,
                                           thinkingConfig=dict(thinkingBudget=2048, includeThoughts=False))),
    "gpt-4o": dict(provider="api-gateway", family="openai", model_id="gpt-4o",
                   location=GW, surface="openai-compatible chat/completions",
                   decoding=dict(max_tokens=4096, temperature=0)),
    "gpt-5.5": dict(provider="api-gateway", family="openai", model_id="gpt-5.5",
                    location=GW, surface="openai-compatible chat/completions",
                    decoding=dict(max_tokens=4096)),
    "llama-4-maverick": dict(provider="vertex", family="meta",
                             model_id="meta/llama-4-maverick-17b-128e-instruct-maas",
                             location="us-east5", surface="openai-compatible chat/completions",
                             decoding=dict(temperature=0, max_tokens=4096)),
}


def _gw_key() -> str:
    p = Path.home() / ".config" / "llm-gateway" / "credentials.env"
    for line in p.read_text().splitlines():
        if line.startswith("LLM_GATEWAY_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("gateway key not found")


_TOKEN = {"value": None, "at": 0.0}
_TOKEN_LOCK = threading.Lock()


def _gcloud_token(force: bool = False) -> str:
    """gcloud access token, cached for 10 minutes."""
    with _TOKEN_LOCK:
        if not force and _TOKEN["value"] and (time.time() - _TOKEN["at"]) < 600:
            return _TOKEN["value"]
        _TOKEN["value"] = subprocess.run([G, "auth", "print-access-token"],
                                         capture_output=True, text=True).stdout.strip()
        _TOKEN["at"] = time.time()
        return _TOKEN["value"]


def _post_auth(url, body, headers, timeout=300):
    """POST."""
    code, r, err, lat = _post(url, body, headers, timeout)
    if code == 401:
        headers = {**headers, "Authorization": f"Bearer {_gcloud_token(force=True)}"}
        code, r, err, lat = _post(url, body, headers, timeout)
    return code, r, err, lat


def _post(url, body, headers, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={**headers, "Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), None, round(time.time() - t0, 2)
    except urllib.error.HTTPError as e:
        return e.code, None, f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}",\
            round(time.time() - t0, 2)
    except Exception as e:
        return 0, None, f"{type(e).__name__}: {e}"[:300], round(time.time() - t0, 2)


def call(key: str, system: str, user: str, timeout: int = 300):
    """One text-only turn."""
    m = REGISTRY[key]
    d = dict(m["decoding"] or {})
    if m["provider"] == "api-gateway":
        body = {"model": m["model_id"],
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "max_tokens": d.get("max_tokens", 4096)}
        if "temperature" in d:
            body["temperature"] = d["temperature"]
        code, r, err, lat = _post(GW, body, {"Authorization": f"Bearer {_gw_key()}"}, timeout)
        if code != 200:
            return code, None, None, err, lat
        txt = (r["choices"][0]["message"].get("content") or "").strip()
        return code, txt, r.get("usage"), None, lat

    tok = _gcloud_token()
    hdr = {"Authorization": f"Bearer {tok}", "x-goog-user-project": PROJ}
    loc, mid = m["location"], m["model_id"]
    if m["family"] == "google":
        url = (f"https://{loc}-aiplatform.googleapis.com/v1/projects/{PROJ}/locations/{loc}"
               f"/publishers/google/models/{mid}:generateContent")
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {k: v for k, v in d.items()}}
        code, r, err, lat = _post_auth(url, body, hdr, timeout)
        if code != 200:
            return code, None, None, err, lat
        parts = r["candidates"][0].get("content", {}).get("parts", []) or []
        txt = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        return code, txt, r.get("usageMetadata"), None, lat
    if m["family"] == "anthropic":
        url = (f"https://{loc}-aiplatform.googleapis.com/v1/projects/{PROJ}/locations/{loc}"
               f"/publishers/anthropic/models/{mid}:rawPredict")
        body = {"anthropic_version": "vertex-2023-10-16", "system": system,
                "messages": [{"role": "user", "content": user}],
                "max_tokens": d.get("max_tokens", 4096),
                "temperature": d.get("temperature", 1),
                "thinking": {"type": "enabled", "budget_tokens": d.get("thinking_budget", 2048)}}
        code, r, err, lat = _post_auth(url, body, hdr, timeout)
        if code != 200:
            return code, None, None, err, lat
        txt = "".join(b.get("text", "") for b in r.get("content", [])
                      if b.get("type") == "text").strip()
        return code, txt, r.get("usage"), None, lat
    host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
    url = (f"https://{host}/v1beta1/projects/{PROJ}/locations/{loc}"
           f"/endpoints/openapi/chat/completions")
    body = {"model": mid,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": d.get("max_tokens", 4096), "temperature": d.get("temperature", 0)}
    code, r, err, lat = _post_auth(url, body, hdr, timeout)
    if code != 200:
        return code, None, None, err, lat
    txt = (r["choices"][0]["message"].get("content") or "").strip()
    return code, txt, r.get("usage"), None, lat

