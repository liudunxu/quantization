#!/usr/bin/env python3
"""Build the shared, timestamped event / sentiment-proxy / macro LLM context."""

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import llm_decisions  # noqa: E402


def _market(code):
    if str(code).endswith((".SH", ".SZ")):
        return "A股"
    return "港股" if str(code).endswith(".HK") else "美股"


def _mean(values):
    values = [value for value in values if isinstance(value, (int, float))]
    return sum(values) / len(values) if values else None


def sentiment_proxies(rows):
    grouped = {}
    for row in rows:
        code = row.get("stock_code")
        if not code or code.startswith(("_", "000001.SH", "399001.SZ", "399006.SZ")):
            continue
        grouped.setdefault(_market(code), []).append(row)
    output = {}
    for market, items in grouped.items():
        gaps = [row.get("trend_gap") for row in items if isinstance(row.get("trend_gap"), (int, float))]
        momentum = [row.get("momentum_20d") for row in items
                    if isinstance(row.get("momentum_20d"), (int, float))]
        breadth = _mean([row.get("trend_ma50") == "up" for row in items])
        high_vol = _mean([isinstance(row.get("atr_pct"), (int, float)) and row["atr_pct"] > 0.05
                          for row in items])
        risk_share = _mean([any(flag.get("category") != "volatility"
                                for flag in row.get("risk_flags") or []) for row in items])
        median_gap = statistics.median(gaps) if gaps else None
        median_momentum = statistics.median(momentum) if momentum else None
        if breadth is not None and breadth >= 0.6 and (median_momentum or 0) > 0 and (risk_share or 0) < 0.3:
            label = "偏积极"
        elif ((breadth is not None and breadth <= 0.4 and (median_momentum or 0) < 0)
              or (risk_share is not None and risk_share >= 0.5)):
            label = "偏谨慎"
        else:
            label = "分化"
        output[market] = {
            "n": len(items), "proxy_label": label,
            "trend_breadth_up": round(breadth, 4) if breadth is not None else None,
            "median_ma50_gap": round(median_gap, 4) if median_gap is not None else None,
            "median_momentum_20d": round(median_momentum, 4) if median_momentum is not None else None,
            "high_volatility_share": round(high_vol, 4) if high_vol is not None else None,
            "risk_event_share": round(risk_share, 4) if risk_share is not None else None,
        }
    return output


def event_rows(news_rows, context_date, limit=12):
    try:
        current = datetime.strptime(context_date, "%Y-%m-%d").date()
    except ValueError:
        return [], []
    clean = []
    for row in news_rows:
        try:
            date = datetime.strptime(str(row.get("date") or "")[:10], "%Y-%m-%d").date()
        except ValueError:
            continue
        if date > current or not row.get("title"):
            continue
        clean.append({
            "date": date.isoformat(), "code": row.get("code"), "title": row.get("title"),
            "summary": (row.get("summary") or "")[:400], "source": row.get("source"),
            "url": row.get("url"),
            "citation": f"{date.isoformat()}｜{row.get('source') or ''}｜{row.get('title')}",
        })
    clean.sort(key=lambda row: (row["date"], row["code"] or "", row["title"]), reverse=True)
    same_day = [row for row in clean if row["date"] == context_date][:limit]
    cutoff = (current - timedelta(days=3)).isoformat()
    recent = [row for row in clean if cutoff <= row["date"] < context_date][:limit]
    return same_day, recent


def macro_context(regime, calendar):
    markets = {}
    for name, values in ((regime or {}).get("markets") or {}).items():
        markets[name] = {
            key: values.get(key) for key in (
                "regime", "gap50", "vol20", "trend_strength", "data_date", "liquidity",
            ) if values.get(key) is not None
        }
    return {
        "markets": markets,
        "calendar": (calendar or {}).get("today") or {},
        "coverage": {
            "point_in_time_global_macro_series": False,
            "note": "宏观数值仅覆盖现有篮子趋势/波动、HKMA流动性与交易日历；未接入点时CPI、利率和汇率序列。",
        },
    }


def build_context(rows, regime, news_rows, calendar=None, generated=None, external_markets=None,
                  official_macro=None):
    generated = generated or llm_decisions._generated()
    context_date = generated[:10]
    same_day, recent = event_rows(news_rows, context_date)
    macro = macro_context(regime, calendar)
    external_markets = external_markets or []
    official_macro = official_macro or []
    macro["official_indicators"] = official_macro
    if official_macro:
        macro["coverage"]["note"] = ("FRED为当前序列现值，观察期不等于发布日期且非历史vintage；"
                                     "每日前向快照保存模型当时所见，禁止用现值回填历史。")
    elif external_markets:
        macro["coverage"]["note"] = ("外部指数与宏观资产价格按各市场最近完成交易日计算；"
                                     "官方点时CPI和政策利率序列仍未接入。")
    return {
        "schema_version": "market-context-v1",
        "as_of": generated, "context_date": context_date,
        "same_day_events": same_day, "recent_events": recent,
        "event_coverage": "ingested" if same_day else "no_same_day_events_ingested",
        "sentiment_proxies": sentiment_proxies(rows),
        "sentiment_method": "趋势宽度、MA50/20日中位数、高波动与风险事件占比；不是投资者情绪调查。",
        "external_markets": external_markets,
        "macro": macro,
    }


def stock_context(context, market, code):
    if not context:
        return {}
    events = [{
        "date": event.get("date"), "code": event.get("code"), "title": event.get("title"),
        "summary": (event.get("summary") or "")[:200], "source": event.get("source"),
        "citation": event.get("citation"),
    } for event in context.get("same_day_events") or []
            if event.get("code") in (code, "_market")][:4]
    external = [{
        "symbol": item.get("symbol"), "name": item.get("name"), "kind": item.get("kind"),
        "data_date": item.get("data_date"), "stale": item.get("stale"),
        "return_1d": item.get("return_1d"), "return_5d": item.get("return_5d"),
        "return_20d": item.get("return_20d"),
    } for item in context.get("external_markets") or []]
    official = [{
        "series_id": item.get("series_id"), "name": item.get("name"),
        "observation_date": item.get("observation_date"), "value": item.get("value"),
        "unit": item.get("unit"), "change": item.get("change"), "yoy_pct": item.get("yoy_pct"),
        "vintage": item.get("vintage"),
    } for item in (context.get("macro") or {}).get("official_indicators") or []]
    return {
        "as_of": context.get("as_of"), "same_day_events": events,
        "sentiment_proxy": (context.get("sentiment_proxies") or {}).get(market),
        "sentiment_method": context.get("sentiment_method"),
        "external_markets": external, "official_macro": official,
        "macro": ((context.get("macro") or {}).get("markets") or {}).get(market),
        "calendar": (context.get("macro") or {}).get("calendar"),
        "macro_coverage": (context.get("macro") or {}).get("coverage"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signals", required=True)
    parser.add_argument("--regime", required=True)
    parser.add_argument("--news")
    parser.add_argument("--calendar")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        from scripts.build_report import load_rows
        rows = load_rows(args.signals)
        regime = json.loads(Path(args.regime).read_text(encoding="utf-8"))
        news = []
        if args.news and Path(args.news).exists():
            news = json.loads(Path(args.news).read_text(encoding="utf-8"))
        elif os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY"):
            from src.data_providers.supabase_store import get_rows
            news = get_rows("news", "?order=date.desc&limit=200")
        calendar = {}
        if args.calendar and Path(args.calendar).exists():
            calendar = json.loads(Path(args.calendar).read_text(encoding="utf-8"))
        external = []
        try:
            from src.data_providers.external_market_provider import (
                fetch_external_performance,
            )
            external = fetch_external_performance()
        except Exception as error:
            print(f"external markets skipped: {type(error).__name__}", file=sys.stderr)
        official_macro = []
        try:
            from src.data_providers.fred_provider import fetch_macro_indicators
            official_macro = fetch_macro_indicators()
        except Exception as error:
            print(f"FRED macro skipped: {type(error).__name__}", file=sys.stderr)
        payload = build_context(rows, regime, news, calendar, external_markets=external,
                                official_macro=official_macro)
        from src.utils.config import get_config
        config = get_config()
        payload["data_coverage"] = {
            "external_markets": {
                "expected": len((config.get("external_markets", {}) or {}).get("symbols") or []),
                "returned": len(external),
            },
            "fred_macro": {
                "expected": len((config.get("fred_macro", {}) or {}).get("series") or []),
                "returned": len(official_macro),
            },
            "same_day_events": len(payload["same_day_events"]),
        }
        llm_decisions._write(args.out, payload, "market_context")
        print(f"market context written: events={len(payload['same_day_events'])}, "
              f"sentiment={list(payload['sentiment_proxies'])}")
    except Exception as error:
        print(f"skip market context: {type(error).__name__}: {error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
