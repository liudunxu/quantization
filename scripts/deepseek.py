#!/usr/bin/env python3
"""DeepSeek fallback for the optional LLM steps (OpenAI-compatible chat API).

Only used when no free OpenRouter key/model/quota is available, so the paid
call stays the exception. The key comes from DEEPSEEK_API_KEY (Actions secret
or .env) and is never written into the repo, configs or logs.
"""

import json
import os
import urllib.request

API = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"


def key():
    return os.environ.get("DEEPSEEK_API_KEY", "").strip()


def chat(prompt, max_tokens=700, temperature=0.3, json_mode=False, timeout=120):
    """One completion; raises on transport/API error so callers can count failures."""
    if not key():
        raise ValueError("DEEPSEEK_API_KEY not set")
    payload = {
        "model": MODEL, "max_tokens": max_tokens, "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
        # Flash/V4 reason by default; the thinking tokens can eat the whole
        # budget and leave content empty, and a one-step judgement needs none.
        payload["thinking"] = {"type": "disabled"}
    req = urllib.request.Request(
        API, data=json.dumps(payload, ensure_ascii=False).encode(), method="POST",
        headers={"Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8", "replace"), strict=False)
    choice = (data.get("choices") or [{}])[0]
    content = ((choice.get("message") or {}).get("content") or "").strip()
    if not content:
        raise ValueError(f"deepseek returned no content (finish_reason={choice.get('finish_reason')})")
    return content
