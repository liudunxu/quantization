"""Completed-session external index and macro-asset performance from Yahoo Finance."""

import hashlib
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

from src.data_providers.api_cache import cached_json
from src.utils.config import get_config

_CST = timezone(timedelta(hours=8))


def latest_completed_session(calendar_name, now=None):
    import exchange_calendars as xcals

    now_utc = pd.Timestamp(now or datetime.now(timezone.utc))
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize("UTC")
    else:
        now_utc = now_utc.tz_convert("UTC")
    calendar = xcals.get_calendar(calendar_name)
    window = calendar.schedule.loc[
        now_utc.tz_localize(None) - pd.Timedelta(days=20):
        now_utc.tz_localize(None) + pd.Timedelta(days=2)
    ]
    completed = []
    for session, row in window.iterrows():
        close = pd.Timestamp(row["close"])
        if close.tzinfo is None:
            close = close.tz_localize("UTC")
        if close <= now_utc:
            completed.append(pd.Timestamp(session).normalize())
    if not completed:
        raise ValueError(f"no completed session for {calendar_name}")
    return max(completed)


def _download(symbols):
    tickers = [item["symbol"] for item in symbols]
    frame = yf.download(tickers, period="3mo", interval="1d", auto_adjust=True,
                        group_by="ticker", threads=True, progress=False, timeout=15)
    output = []
    for item in symbols:
        symbol = item["symbol"]
        try:
            data = frame[symbol] if len(tickers) > 1 else frame
            close = data["Close"].dropna().astype(float)
            close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
            expected = latest_completed_session(item["calendar"])
            close = close[close.index <= expected]
            if len(close) < 2:
                continue
            latest = close.iloc[-1]
            result = {
                "symbol": symbol, "name": item["name"], "market": item["market"],
                "kind": item["kind"], "data_date": close.index[-1].strftime("%Y-%m-%d"),
                "expected_data_date": expected.strftime("%Y-%m-%d"),
                "stale": bool(close.index[-1] < expected),
                "close": round(float(latest), 4), "source": "yfinance",
            }
            for horizon in (1, 5, 20):
                if len(close) > horizon:
                    result[f"return_{horizon}d"] = round(float(latest / close.iloc[-1-horizon] - 1), 6)
            if item["kind"] in ("yield", "fx", "commodity"):
                result["change_1d"] = round(float(latest - close.iloc[-2]), 4)
            output.append(result)
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return output


def _refresh_staleness(rows):
    config = get_config().get("external_markets", {}) or {}
    calendars = {item["symbol"]: item["calendar"] for item in config.get("symbols") or []}
    expected_by_calendar = {}
    output = []
    for row in rows or []:
        item = dict(row)
        calendar = calendars.get(item.get("symbol"))
        try:
            if calendar not in expected_by_calendar:
                expected_by_calendar[calendar] = latest_completed_session(calendar)
            expected = expected_by_calendar[calendar]
            item["expected_data_date"] = expected.strftime("%Y-%m-%d")
            item["stale"] = pd.Timestamp(item["data_date"]) < expected
            item["freshness_checked"] = True
        except Exception:
            item["freshness_checked"] = False
        output.append(item)
    return output


def fetch_external_performance():
    config = get_config().get("external_markets", {}) or {}
    symbols = config.get("symbols") or []
    if not symbols:
        return []
    day = datetime.now(_CST)
    config_hash = hashlib.sha256(
        json.dumps(symbols, sort_keys=True).encode(),
    ).hexdigest()[:12]
    bucket = f"{day:%Y-%m-%d}:{day.hour // 6}:{config_hash}"
    rows = cached_json(
        "external-markets", bucket, 6 * 3600, lambda: _download(symbols),
        cache_when=lambda payload: bool(payload),
    )
    return _refresh_staleness(rows)
