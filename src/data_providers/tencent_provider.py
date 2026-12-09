"""Tencent kline provider — dependency-free backup source for A-shares / HK.

baostock lags and gets blacklisted; akshare is rate-limited from overseas IPs;
yfinance A-share coverage fails on some CI runners. Tencent's public kline
endpoint is plain HTTP, usually reachable globally, and carries the current
session, so it makes the freshness-aware fallback chain actually work in CI.
"""

import json
import logging
import urllib.request

import pandas as pd

from .base import BaseDataProvider

logger = logging.getLogger(__name__)

URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,,,{days},qfq"


def _symbol(stock_code: str) -> str:
    code = stock_code.upper()
    if code.endswith(".SH"):
        return "sh" + code[:-3]
    if code.endswith(".SZ"):
        return "sz" + code[:-3]
    if code.endswith(".HK"):
        return "hk" + code[:-3].zfill(5)
    return ""


class TencentProvider(BaseDataProvider):
    """Daily kline from Tencent's public quote endpoint."""

    @property
    def name(self) -> str:
        return "tencent"

    def fetch(self, stock_code: str, days: int = 120, retry_count: int = 3,
              retry_delay: float = 1.0) -> pd.DataFrame:
        sym = _symbol(stock_code)
        if not sym:
            return pd.DataFrame()
        for attempt in range(max(1, retry_count)):
            try:
                req = urllib.request.Request(
                    URL.format(sym=sym, days=max(days, 30)),
                    headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    payload = json.loads(r.read().decode("utf-8", "replace"))
                node = (payload.get("data") or {}).get(sym) or {}
                rows = node.get("qfqday") or node.get("day") or []
                if not rows:
                    return pd.DataFrame()
                df = pd.DataFrame([r[:6] for r in rows],
                                  columns=["date", "open", "close", "high", "low", "volume"])
                df["date"] = pd.to_datetime(df["date"])
                for c in ("open", "close", "high", "low", "volume"):
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                # Tencent reports A-share volume in lots (手); normalise to shares
                if stock_code.upper().endswith((".SH", ".SZ")):
                    df["volume"] = df["volume"] * 100
                df = df.dropna(subset=["close"]).sort_values("date")
                return df.tail(days).reset_index(drop=True)
            except Exception as e:
                logger.warning(f"[tencent] {stock_code} attempt {attempt + 1}: {str(e)[:60]}")
        return pd.DataFrame()
