#!/usr/bin/env python3
"""OpenAI-compatible chat providers for the optional LLM steps, tried in order.

Failover chain: DeepSeek (primary) -> MiniMax -> the free OpenRouter model the
callers fall back to. A provider is used only when its key is set in the
environment; keys never go into the repo, configs or logs.

Note on MiniMax: an M Plan key (`sk-cp-...`) is meant for interactive coding
tools and is rate-limited on 5-hour/weekly windows, so do not put one in the
daily job. Use a pay-as-you-go key there.
"""

import json
import os
import sys
import urllib.request

PROVIDERS = (
    {
        "name": "deepseek", "env": "DEEPSEEK_API_KEY", "model": "deepseek-flash",
        "url": "https://api.deepseek.com/chat/completions",
        # Flash reasons by default; the thinking tokens can eat the whole budget
        # and leave content empty, and a one-step judgement needs none.
        "json_extra": {"thinking": {"type": "disabled"}},
    },
    {
        "name": "minimax", "env": "MINIMAX_API_KEY", "model": "MiniMax-M3.1-Flash",
        "url": "https://api.minimax.io/v1/chat/completions",
        "json_extra": {},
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
        payload.update(provider["json_extra"])
    req = urllib.request.Request(
        provider["url"], data=json.dumps(payload, ensure_ascii=False).encode(), method="POST",
        headers={"Authorization": f"Bearer {os.environ[provider['env']].strip()}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8", "replace"), strict=False)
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
