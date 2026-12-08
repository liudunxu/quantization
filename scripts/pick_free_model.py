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

API = "https://openrouter.ai/api/v1"
# Families that have been strong when free; only a tie-breaker, not a whitelist.
PREFERRED = ("nemotron-3-ultra", "nemotron-3.5-super", "gemma-4-31b", "gemma-4-26b",
             "qwen3", "deepseek", "glm", "kimi", "minimax", "llama-4")


def _get(path, key, timeout=60):
    req = urllib.request.Request(f"{API}{path}", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"), strict=False)


def free_models(key):
    data = _get("/models", key).get("data", [])
    out = []
    for m in data:
        p = m.get("pricing") or {}
        try:
            free = float(p.get("prompt", 1)) == 0 and float(p.get("completion", 1)) == 0
        except (TypeError, ValueError):
            free = False
        if free and m.get("id"):
            out.append({"id": m["id"], "ctx": int(m.get("context_length") or 0)})
    return out


def rank(models):
    def score(m):
        pref = next((i for i, f in enumerate(PREFERRED) if f in m["id"]), len(PREFERRED))
        return (pref, -m["ctx"], m["id"])
    return sorted(models, key=score)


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
    for m in models[:4]:  # bounded: worst case ~2 min, never stalls the daily run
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
