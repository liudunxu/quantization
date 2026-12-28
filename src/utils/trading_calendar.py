"""Trading-calendar helpers for A-shares, Hong Kong and US markets.

`target_date` and `reference_date` must use the exchange's own holiday schedule:
CN sessions close at 15:00 CST, HK sessions at 16:00 CST (12:00 on half-days such
as Christmas Eve), and US sessions close at 21:00/22:00 UTC (next calendar morning
in Beijing, with DST handled by the calendar).

Primary source is `exchange_calendars` (offline, deterministic); if it is missing
or raises, A-shares fall back to akshare's CN calendar and other markets to business
days (previous behavior, degraded).
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import pandas as pd

logger = logging.getLogger(__name__)

_CST = timezone(timedelta(hours=8))
_MARKET_CALENDAR_NAMES = {
    "a_share": "XSHG",
    "cn": "XSHG",
    "hk": "XHKG",
    "us": "XNYS",
}

# Protects both exchange_calendars lookups and the akshare fallback: akshare
# decodes its calendar with py_mini_racer, whose global V8 address pool aborts
# the process if two threads initialize their first context concurrently.
_CALENDAR_LOCK = threading.Lock()


def market_from_code(stock_code: str) -> str:
    """Canonical market key (`a_share` / `hk` / `us`) from a stock code suffix."""
    code = str(stock_code or "").strip().upper()
    if code.endswith(".HK"):
        return "hk"
    if code.endswith((".SH", ".SZ")):
        return "a_share"
    return "us"


def _normalize_market(market: str | None) -> str:
    m = (market or "a_share").strip().lower()
    if m in ("a_share", "cn", "hk", "us"):
        return "a_share" if m == "cn" else m
    return "a_share"


@lru_cache(maxsize=4)
def _exchange_calendar(market: str):
    try:
        import exchange_calendars as xcals

        name = _MARKET_CALENDAR_NAMES.get(market, "XSHG")
        return xcals.get_calendar(name)
    except Exception as e:
        logger.warning("exchange_calendars unavailable (%s); using fallback calendar", e)
        return None


def _fallback_cn_calendar() -> pd.DatetimeIndex:
    try:
        import akshare as ak

        df = ak.calendar_trade_date_hist_sina()
        cal = pd.DatetimeIndex(sorted(pd.to_datetime(df["trade_date"])))
        if len(cal):
            return cal
    except Exception as e:
        logger.warning("akshare CN calendar unavailable (%s); using business days", e)
    return pd.bdate_range("2015-01-01", pd.Timestamp.today() + pd.Timedelta(days=400))


@lru_cache(maxsize=4)
def _sessions_cached(market: str) -> pd.DatetimeIndex:
    cal = _exchange_calendar(market)
    if cal is not None:
        try:
            return pd.DatetimeIndex(cal.sessions).tz_localize(None).normalize()
        except Exception as e:
            logger.warning("exchange_calendars sessions failed (%s)", e)
    if market == "a_share":
        return _fallback_cn_calendar()
    return pd.bdate_range("2015-01-01", pd.Timestamp.today() + pd.Timedelta(days=400))


def _calendar(market: str = "a_share") -> pd.DatetimeIndex:
    """Trading calendar dates (tz-naive midnight) for `market`."""
    with _CALENDAR_LOCK:
        return _sessions_cached(_normalize_market(market))


@lru_cache(maxsize=16)
def _schedule_close_utc(market: str, day_key: str) -> tuple:
    """(session_date_str, close_utc_iso) pairs near `day_key` (YYYY-MM-DD).

    Cached by a coarse window key so parallel scans share one schedule lookup.
    """
    cal = _exchange_calendar(market)
    if cal is None:
        return ()
    anchor = pd.Timestamp(day_key)
    try:
        window = cal.schedule.loc[anchor - pd.Timedelta(days=20):anchor + pd.Timedelta(days=20)]
        out = []
        for session_label, row in window.iterrows():
            close_utc = pd.Timestamp(row["close"])
            if close_utc.tzinfo is None:
                close_utc = close_utc.tz_localize("UTC")
            out.append((pd.Timestamp(session_label).strftime("%Y-%m-%d"),
                        close_utc.isoformat()))
        return tuple(out)
    except Exception as e:
        logger.warning("exchange_calendars schedule failed (%s)", e)
        return ()


def reference_session(market: str, now=None) -> pd.Timestamp:
    """Latest COMPLETED session date for `market` (timezone-aware `now`).

    A session counts only once its official exchange close (including half-day
    closes and US DST shifts) is in the past. `now` without tzinfo is read as CST.
    """
    market = _normalize_market(market)
    now_dt = now or datetime.now(_CST)
    ts = pd.Timestamp(now_dt)
    if ts.tzinfo is None:
        ts = ts.tz_localize(_CST)
    now_utc = ts.tz_convert("UTC")
    window_key = (now_utc - pd.Timedelta(days=now_utc.day % 10)).strftime("%Y-%m-%d")
    pairs = _schedule_close_utc(market, window_key)
    completed = [pd.Timestamp(d) for d, iso in pairs
                 if pd.Timestamp(iso) <= now_utc]
    if completed:
        return max(completed)
    # Fallback / past exchange_calendars horizon: BDay relative to Beijing clock.
    cst_now = ts.tz_convert(_CST)
    close_hour = 15 if market == "a_share" else (16 if market == "hk" else 4)
    d = pd.Timestamp(cst_now.date())
    if market == "us":
        # US close is next calendar morning in Beijing (~04:00/05:00 CST).
        if cst_now.hour < 5:
            d -= pd.tseries.offsets.BDay(1)
        elif cst_now.hour < 21:
            # US session for today's date has not opened yet.
            d -= pd.tseries.offsets.BDay(1)
    elif cst_now.hour < close_hour:
        d -= pd.tseries.offsets.BDay(1)
    return d.normalize()


def trading_dates(market: str = "a_share", start=None, end=None) -> pd.DatetimeIndex:
    """Trading sessions of `market` within optional inclusive [start, end]."""
    cal = _calendar(market)
    if start is not None:
        cal = cal[cal >= pd.Timestamp(start).normalize()]
    if end is not None:
        cal = cal[cal <= pd.Timestamp(end).normalize()]
    return cal


def shift_trading_days(last_date, n: int = 1, market: str = "a_share") -> pd.Timestamp:
    """The n-th trading day of `market` strictly after `last_date`."""
    d = pd.Timestamp(last_date).normalize()
    if n <= 0:
        return d
    cal = _calendar(market)
    pos = cal.searchsorted(d, side="right")
    if pos + n - 1 < len(cal):
        return pd.Timestamp(cal[pos + n - 1])
    # Past the published calendar: fall back to business days.
    return (d + pd.tseries.offsets.BDay(n)).normalize()
