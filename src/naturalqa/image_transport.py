#!/usr/bin/env python
"""Thread-safe image + text transport for the evaluated models (prompts are passed as arguments)."""
from __future__ import annotations
import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "naturalqa"))
import h1_models as M


def b64(p: Path) -> str:
    return base64.b64encode(Path(p).read_bytes()).decode()


def call_with_images(key: str, system: str, user: str, paths: list, timeout: int = 300):
    """One turn carrying `paths` images plus `user` text."""
    m = M.REGISTRY[key]
    d = dict(m["decoding"] or {})
    imgs = [b64(p) for p in paths]

    if m["provider"] == "api-gateway":
        content = ([{"type": "text", "text": user}] +
                   [{"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{b}"}} for b in imgs])
        body = {"model": m["model_id"],
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": content}],
                "max_tokens": d.get("max_tokens", 4096)}
        if "temperature" in d:
            body["temperature"] = d["temperature"]
        code, r, err, lat = M._post(M.GW, body,
                                    {"Authorization": f"Bearer {M._gw_key()}"}, timeout)
        if code != 200:
            return code, None, None, err, lat
        return code, (r["choices"][0]["message"].get("content") or "").strip(),\
            r.get("usage"), None, lat

    hdr = {"Authorization": f"Bearer {M._gcloud_token()}", "x-goog-user-project": M.PROJ}

    def _post_auth(url, body, timeout):
        """POST."""
        code, r, err, lat = M._post(url, body, hdr, timeout)
        if code == 401:
            hdr["Authorization"] = f"Bearer {M._gcloud_token(force=True)}"
            code, r, err, lat = M._post(url, body, hdr, timeout)
        return code, r, err, lat
    loc, mid = m["location"], m["model_id"]

    if m["family"] == "google":
        ghost = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
        url = (f"https://{ghost}/v1/projects/{M.PROJ}/locations/{loc}"
               f"/publishers/google/models/{mid}:generateContent")
        parts = [{"text": user}] + [{"inlineData": {"mimeType": "image/png", "data": b}}
                                    for b in imgs]
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {k: v for k, v in d.items()}}
        code, r, err, lat = _post_auth(url, body, timeout)
        if code != 200:
            return code, None, None, err, lat
        ps = r["candidates"][0].get("content", {}).get("parts", []) or []
        txt = "".join(p.get("text", "") for p in ps if not p.get("thought")).strip()
        return code, txt, r.get("usageMetadata"), None, lat

    if m["family"] == "anthropic":
        url = (f"https://{loc}-aiplatform.googleapis.com/v1/projects/{M.PROJ}/locations/{loc}"
               f"/publishers/anthropic/models/{mid}:rawPredict")
        content = ([{"type": "image",
                     "source": {"type": "base64", "media_type": "image/png", "data": b}}
                    for b in imgs] + [{"type": "text", "text": user}])
        body = {"anthropic_version": "vertex-2023-10-16", "system": system,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": d.get("max_tokens", 4096),
                "temperature": d.get("temperature", 1),
                "thinking": {"type": "enabled", "budget_tokens": d.get("thinking_budget", 2048)}}
        code, r, err, lat = _post_auth(url, body, timeout)
        if code != 200:
            return code, None, None, err, lat
        txt = "".join(b.get("text", "") for b in r.get("content", [])
                      if b.get("type") == "text").strip()
        return code, txt, r.get("usage"), None, lat

    host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
    url = (f"https://{host}/v1beta1/projects/{M.PROJ}/locations/{loc}"
           f"/endpoints/openapi/chat/completions")
    content = ([{"type": "text", "text": user}] +
               [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}}
                for b in imgs])
    body = {"model": mid,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": content}],
            "max_tokens": d.get("max_tokens", 4096), "temperature": d.get("temperature", 0)}
    code, r, err, lat = M._post(url, body, hdr, timeout)
    if code != 200:
        return code, None, None, err, lat
    return code, (r["choices"][0]["message"].get("content") or "").strip(),\
        r.get("usage"), None, lat


def call_text(key: str, system: str, user: str, timeout: int = 300):
    """Text-only turn."""
    return M.call(key, system, user, timeout=timeout)
