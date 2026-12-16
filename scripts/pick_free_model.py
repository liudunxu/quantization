#!/usr/bin/env python3
"""Pick a working free OpenRouter model at run time.

Free availability changes constantly, so nothing is hardcoded: fetch /models,
keep the zero-priced ones, rank them, then probe the top candidates and return
the first that actually answers.

Usage:
    OPENROUTER_API_KEY=... python scripts/pick_free_model.py
    # in Actions: appends OPENROUTER_MODEL=<id> to $GITHUB_ENV
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_providers.api_cache import cached_json

API = "https://openrouter.ai/api/v1"
CANDIDATE_LIMIT = 3
# Families that have been strong when free; only a tie-breaker, not a whitelist.
PREFERRED = ("nemotron-3.5-super", "nemotron-3.5-lightning", "glm-5", "nemotron-3-ultra",
             "gemma-4-31b", "gemma-4-26b", "qwen3", "deepseek", "glm", "kimi", "minimax",
             "llama-4")


def _get(path, key, timeout=60):
    req = urllib.request.Request(f"{API}{path}", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"), strict=False)


def _free_models(key):
    data = _get("/models", key).get("data", [])
    out = []
    for m in data:
        p = m.get("pricing") or {}
        try:
            free = bool(p) and all(float(value or 0) == 0 for value in p.values())
        except (TypeError, ValueError):
            free = False
        outputs = (m.get("architecture") or {}).get("output_modalities") or []
        if free and outputs == ["text"] and m.get("id"):
            out.append({"id": m["id"], "ctx": int(m.get("context_length") or 0),
                        "created": int(m.get("created") or 0),
                        "reasoning": m.get("reasoning") or {}})
    return out


def free_models(key):
    return cached_json("openrouter", "free-text-models-v1", 3600,
                       lambda: _free_models(key))


def rank(models):
    def score(m):
        pref = next((i for i, f in enumerate(PREFERRED) if f in m["id"]), len(PREFERRED))
        return (pref, -m.get("created", 0), -m["ctx"], m["id"])
    return sorted(models, key=score)


def candidate_models(key, limit=CANDIDATE_LIMIT):
    models = (m for m in rank(free_models(key)) if not m["reasoning"].get("mandatory"))
    return [m["id"] for m in list(models)[:limit]]


def remaining_free_requests(key):
    data = _get("/key", key, timeout=15).get("data", {})
    quota = data.get("free_model_daily_requests") or {}
    remaining = quota.get("remaining")
    return int(remaining) if remaining is not None else None


def configured_keys():
    keys = [os.environ.get(name, "").strip()
            for name in ("OPENROUTER_API_KEY", "OPENROUTER_API_KEY_2")]
    return list(dict.fromkeys(key for key in keys if key))


def probe(model_id, key, timeout=30):
    body = json.dumps({"model": model_id, "max_tokens": 16,
                       "messages": [{"role": "user", "content": "只回复 OK"}]}).encode()
    req = urllib.request.Request(
        f"{API}/chat/completions", data=body, method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", "replace"), strict=False)
        msg = (d.get("choices") or [{}])[0].get("message", {})
        return bool(msg.get("content") or msg.get("reasoning"))
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError):
        return False


def main():
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        print("OPENROUTER_API_KEY not set", file=sys.stderr)
        return 2
    try:
        models = rank(free_models(key))
    except (urllib.error.URLError, ValueError) as e:
        print(f"cannot list models: {e}", file=sys.stderr)
        return 2
    if not models:
        print("no free model available", file=sys.stderr)
        return 2
    print(f"{len(models)} free models; probing top candidates...", file=sys.stderr)
    for m in models[:CANDIDATE_LIMIT]:  # bounded: worst case ~2 min
        if probe(m["id"], key):
            print(m["id"])
            env = os.environ.get("GITHUB_ENV")
            if env:
                with open(env, "a", encoding="utf-8") as f:
                    f.write(f"OPENROUTER_MODEL={m['id']}\n")
            return 0
        print(f"  skip {m['id']}", file=sys.stderr)
    print("no free model answered the probe", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
