#!/usr/bin/env python3
"""OpenAI-compatible chat providers for the optional LLM steps, tried in order.

Failover chain: DeepSeek-Flash hosted on MiniMax (subscription quota first) ->
DeepSeek's own API (pay-as-you-go) -> the free OpenRouter model the callers
fall back to. A provider is used only when its key is set in the environment;
keys never go into the repo, configs or logs.

Note on MiniMax: an M Plan key (`sk-cp-...`) is meant for interactive coding
tools and is rate-limited on 5-hour/weekly windows, so its quota can run out;
that is exactly when the next provider takes over.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

RETRYABLE = (429, 500, 502, 503, 504)

PROVIDERS = (
    {
        "name": "minimax", "env": "MINIMAX_API_KEY", "model": "DeepSeek-Flash",
        "url": "https://api.minimax.io/v1/chat/completions",
        "extra": {},
    },
    {
        "name": "deepseek", "env": "DEEPSEEK_API_KEY", "model": "deepseek-flash",
        "url": "https://api.deepseek.com/chat/completions",
        # Flash reasons by default; the thinking tokens can eat the whole budget
        # and leave content empty, and a one-step judgement needs none.
        "extra": {"thinking": {"type": "disabled"}},
    },
)


def configured():
    return [p for p in PROVIDERS if os.environ.get(p["env"], "").strip()]


def label(provider):
    return f"{provider['name']}:{provider['model']}"


def _chat_once(provider, prompt, max_tokens, temperature, json_mode, timeout):
    payload = {
        "model": provider["model"], "max_tokens": max_tokens, "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    # DeepSeek reasons by default and can spend the whole budget on thinking,
    # which returns empty content; MiniMax gets no such switch, so callers
    # must leave room for reasoning in max_tokens.
    payload.update(provider["extra"])
    req = urllib.request.Request(
        provider["url"], data=json.dumps(payload, ensure_ascii=False).encode(), method="POST",
        headers={"Authorization": f"Bearer {os.environ[provider['env']].strip()}",
                 "Content-Type": "application/json"})
    # One bounded retry for transient faults (rate limit, 5xx, network) before
    # failing over: a single blip should not move the call to a paid provider.
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8", "replace"), strict=False)
            break
        except urllib.error.HTTPError as e:
            if e.code not in RETRYABLE or attempt:
                raise
            retry_after = 0.0
            try:
                retry_after = float(e.headers.get("Retry-After") or 0)
            except (TypeError, ValueError):
                pass
            delay = min(retry_after, 10.0) or 1.5 * (attempt + 1)
            print(f"  {provider['name']} HTTP {e.code}; retry in {delay:.1f}s", file=sys.stderr)
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError):
            if attempt:
                raise
            time.sleep(1.5)
    choice = (data.get("choices") or [{}])[0]
    content = ((choice.get("message") or {}).get("content") or "").strip()
    if not content:
        raise ValueError(f"{provider['name']} returned no content "
                         f"(finish_reason={choice.get('finish_reason')})")
    return content


def chat(prompt, max_tokens=700, temperature=0.3, json_mode=False, timeout=120):
    """Try each configured provider in order; returns (content, "name:model")."""
    providers = configured()
    if not providers:
        raise ValueError("no provider key set (DEEPSEEK_API_KEY / MINIMAX_API_KEY)")
    error = None
    for provider in providers:
        try:
            return _chat_once(provider, prompt, max_tokens, temperature, json_mode, timeout), \
                label(provider)
        except Exception as e:
            error = e
            print(f"  {provider['name']} failed: {type(e).__name__}: {str(e)[:80]}",
                  file=sys.stderr)
    raise error
