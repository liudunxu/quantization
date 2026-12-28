#!/usr/bin/env python3
"""HK open-gap direction estimate from the overnight ADR move.

Measured hit rate ~67% (see docs §8) — the one signal in this project clearly
above 55%. BUT the information arrives after HK's previous close (US close is
~05:00 Beijing) and the gap is realized at the 09:30 open, so it CANNOT be used
to enter a position that day. It is shown for context / existing holdings only.

Usage:
    python scripts/hk_gap.py --out hk_gap.json
"""

import argparse
import json
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

from src.data_providers import fetch_stock_data  # noqa: E402
from src.data_providers.api_cache import cached_json  # noqa: E402
from src.data_providers.fetch_stock_data import reference_date  # noqa: E402
from src.utils.stock_info import STOCK_NAMES  # noqa: E402

# HK stocks with a liquid US ADR; the ADR's overnight move leads the HK open.
ADR = {"0700.HK": "TCEHY", "9988.HK": "BABA", "3690.HK": "MPNGY", "1810.HK": "XIACY",
       "9868.HK": "XPEV", "2015.HK": "LI", "9987.HK": "YUMC", "3896.HK": "KC",
       "9961.HK": "TCOM", "2020.HK": "ANPDY", "0522.HK": "ASMVY", "0388.HK": "HKXCY"}

CAVEAT = ("信号在美股收盘后（北京约 05:00）才产生，跳空在 09:30 开盘即发生："
          "无法用于当日建仓，仅供持仓与开盘预期参考。命中率不含交易成本。")


def _us_returns(ticker):
    def fetch():
        df = yf.download(ticker, start="2021-01-01", progress=False, auto_adjust=True)
        if df is None or df.empty:
            return None
        idx = pd.to_datetime(df.index)
        if idx.tz is not None:
            idx = idx.tz_convert(None)
        s = pd.Series(np.ravel(df["Close"].values), index=idx.normalize())
        s = s[~s.index.duplicated(keep="last")].pct_change().dropna()
        if s.empty:
            return None
        return {"index": [d.strftime("%Y-%m-%d") for d in s.index],
                "values": [float(v) for v in s.values]}

    # Keyed without a date so a rate-limited run can serve yesterday's ADR;
    # gap_stats' freshness gate then refuses to forecast today's open from it.
    payload = cached_json("yfinance-adr", f"adr-returns:{ticker}", 12 * 3600,
                          fetch, cache_when=lambda p: bool(p and p.get("values")))
    if not payload:
        return None
    return pd.Series(payload["values"], index=pd.to_datetime(payload["index"]))


def gap_stats(hk_close, hk_open, adr_ret):
    """Historical hit rate, plus the current overnight forecast when fresh.

    An ADR session only leads the FIRST HK session after its US close. When US
    markets are shut (e.g. Thanksgiving) while HK trades, the prior ADR return was
    already reflected in the previous HK open — reusing it scored ~50% (coin flip)
    in backtests, so those repeated mappings are excluded from historical stats.
    """
    gap = hk_open / hk_close.shift(1) - 1
    adr_dates = adr_ret.index

    def prior_adr_date(t):
        prior = adr_dates[adr_dates < t]
        return prior[-1] if len(prior) else pd.NaT

    prev_dates = pd.Series([prior_adr_date(t) for t in hk_close.index],
                           index=hk_close.index)
    prev = pd.Series([float(adr_ret.loc[d]) if pd.notna(d) else np.nan
                      for d in prev_dates], index=hk_close.index)
    first_after_adr = prev_dates.notna() & (prev_dates != prev_dates.shift(1))
    m = gap.notna() & prev.notna() & (gap != 0) & (prev != 0) & first_after_adr
    g, p = gap[m], prev[m]
    if len(g) < 60:
        return None
    hit = int((np.sign(g) == np.sign(p)).sum())
    completed = adr_ret.dropna()
    hk_is_current = hk_close.index[-1] == pd.Timestamp(reference_date("0700.HK"))
    # Both histories can be stale by the same amount. Require the last HK bar
    # to be the latest completed HK session as well as a same/newer ADR date.
    latest = (float(completed.iloc[-1])
              if (hk_is_current and len(completed)
                  and completed.index[-1] >= hk_close.index[-1]) else None)
    return {"n": len(g), "hits": hit, "hit_rate": round(hit / len(g), 4),
            "adr_ret": latest,
            "direction": (1 if latest > 0 else -1) if latest else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=400)
    args = ap.parse_args()

    rows = []
    for hk, tk in ADR.items():
        try:
            adr = _us_returns(tk)
            df = fetch_stock_data(hk, days=args.days)
            if adr is None or df is None or df.empty:
                continue
            d = df.set_index(pd.to_datetime(df["date"]))
            d = d[~d.index.duplicated(keep="last")].sort_index()
            st = gap_stats(d["close"].astype(float), d["open"].astype(float), adr)
            if not st or not st["direction"]:
                continue
            rows.append({"code": hk, "name": STOCK_NAMES.get(hk, hk), "adr": tk, **st})
        except Exception as e:
            print(f"  skip {hk}: {str(e)[:60]}", file=sys.stderr)
    rows.sort(key=lambda r: -r["hit_rate"])
    total_n = sum(r["n"] for r in rows)
    total_hit = sum(r["hits"] for r in rows)
    cst = timezone(timedelta(hours=8))
    payload = {
        "generated": datetime.now(cst).strftime("%Y-%m-%d %H:%M"),
        "n": total_n, "hits": total_hit,
        "hit_rate": round(total_hit / total_n, 4) if total_n else None,
        "caveat": CAVEAT, "rows": rows,
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"hk gap written: {len(rows)} stocks, pooled hit rate "
          f"{payload['hit_rate']:.1%} (n={total_n})" if total_n else "hk gap: no data")


if __name__ == "__main__":
    main()
