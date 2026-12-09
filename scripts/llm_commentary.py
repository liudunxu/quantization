#!/usr/bin/env python3
"""Optional AI market commentary for the daily report.

Reads the day's scan output + market regime, asks an OpenRouter model for a
short descriptive summary, writes commentary.json for build_report.py.

Never blocks the report: no key / no free model / API error / empty answer all
exit 0 without writing a file.

Usage:
    OPENROUTER_API_KEY=... [OPENROUTER_MODEL=...] python scripts/llm_commentary.py \
        --signals signals.json --regime market_regime.json --out commentary.json
"""

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.build_report import load_rows  # noqa: E402

API = "https://openrouter.ai/api/v1/chat/completions"
MAX_CHARS = 600


def build_prompt(rows, regime):
    lines = ["以下是今日量化扫描结果（等权篮子趋势 + 个股趋势强度）：", ""]
    # Optional real news for grounding; failure to fetch it must not change the report
    try:
        from src.data_providers.supabase_store import get_rows
        news = get_rows("news", "?order=date.desc&limit=3")
        if news:
            lines.append("当日相关新闻（供参考，勿过度解读）：")
            for n in news:
                lines.append(f"- {n.get('title') or ''}")
            lines.append("")
    except Exception:
        pass
    for g, m in (regime or {}).get("markets", {}).items():
        parts = [f"- {g}：{m.get('regime')}，建议仓位 {m.get('suggested_exposure', 0):.0%}"]
        if m.get("gap50") is not None:
            parts.append(f"MA50 {m['gap50']:+.1%}")
        parts.append(f"{m.get('trend_strength', 0)}/3 均线上方")
        if m.get("vol20") is not None:
            parts.append(f"波动率 {m['vol20']:.0%}")
        lines.append("，".join(parts))
    ranked = sorted(rows, key=lambda r: r.get("trend_gap") if r.get("trend_gap") is not None else -9,
                    reverse=True)
    for title, pick in (("趋势最强", ranked[:5]), ("趋势最弱", ranked[-5:])):
        lines.append(f"\n{title}：")
        for r in pick:
            parts = [f"- {r.get('stock_code')} {r.get('stock_name')}"]
            if r.get("trend_gap") is not None:
                parts.append(f"趋势 {r['trend_gap']:+.1%}")
            if r.get("momentum_20d") is not None:
                parts.append(f"20日动量 {r['momentum_20d']:+.1%}")
            lines.append("，".join(parts))
    lines += [
        "",
        "请用 150–250 字中文写一段「今日市场点评」，要求：",
        "1) 只描述上面数据呈现的事实（趋势分布、强弱结构、风险点）；",
        "2) 不预测涨跌、不给买卖建议、不编造数据里没有的信息；",
        "3) 结尾不要加任何免责声明（页面会统一标注）。",
    ]
    return "\n".join(lines)


def ask(model, key, prompt, timeout=120):
    body = json.dumps({
        "model": model, "max_tokens": 700, "temperature": 0.3,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(API, data=body, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8", "replace"), strict=False)
    msg = (d.get("choices") or [{}])[0].get("message", {})
    return (msg.get("content") or "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals", required=True)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    model = os.environ.get("OPENROUTER_MODEL", "").strip()
    if not key or not model:
        print("skip commentary: OPENROUTER_API_KEY / OPENROUTER_MODEL not set", file=sys.stderr)
        return 0
    try:
        rows = load_rows(args.signals)
        regime = json.loads(Path(args.regime).read_text(encoding="utf-8"))
        if not rows:
            print("skip commentary: no signals", file=sys.stderr)
            return 0
        text = ask(model, key, build_prompt(rows, regime))
    except Exception as e:  # never block the daily report on the LLM
        print(f"skip commentary: {type(e).__name__}: {e}", file=sys.stderr)
        return 0
    if len(text) < 40:
        print("skip commentary: model returned nothing usable", file=sys.stderr)
        return 0
    cst = timezone(timedelta(hours=8))
    Path(args.out).write_text(json.dumps({
        "model": model, "text": text[:MAX_CHARS],
        "generated": datetime.now(cst).strftime("%Y-%m-%d %H:%M"),
    }, ensure_ascii=False), encoding="utf-8")
    print(f"commentary written: {args.out} ({model}, {len(text)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
