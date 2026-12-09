#!/usr/bin/env python3
"""Calendar / key-date signal: month-end, month-start, pre-holiday drift.

Measured A-share anomalies (docs §8): the last trading day of a month rises
~56% of the time (+46bp), month-start days lean down (~46% up, -32bp), and the
3 sessions before a long holiday drift up (~53%, +49bp; ~58% / +105bp when the
trend is also up). Stats are recomputed live from one broad ETF so they do not
go stale; today's flags are pure date math.

Usage:
    python scripts/calendar_signal.py --out calendar.json
"""

import argparse
import json
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from src.data_providers import fetch_stock_data  # noqa: E402

PROXIES = ("510300.SH", "510500.SH", "159915.SZ")
# first days of major CN holidays (approx); pre-holiday window = 3 sessions before
HOLIDAYS = pd.to_datetime([
    "2022-01-31", "2022-04-03", "2022-04-30", "2022-06-03", "2022-09-10", "2022-10-01",
    "2023-01-21", "2023-04-05", "2023-04-29", "2023-06-22", "2023-09-29", "2023-10-01",
    "2024-02-10", "2024-04-04", "2024-05-01", "2024-06-10", "2024-09-15", "2024-10-01",
    "2025-01-28", "2025-04-04", "2025-05-01", "2025-05-31", "2025-10-01", "2025-10-06",
    "2026-02-17", "2026-04-05", "2026-05-01", "2026-06-19", "2026-09-25", "2026-10-01",
    "2027-02-06", "2027-04-05", "2027-05-01", "2027-06-09", "2027-09-15", "2027-10-01",
])
CAVEAT = ("日历异象会随时间衰减，样本为单只宽基 ETF 的历史交易日；"
          "仅作仓位倾斜参考，不构成投资建议。")


def flags(idx):
    # calendar math, not series position: the last row of an incomplete month is
    # NOT month-end, and a holiday beyond the series must not mark the tail
    nxt = idx + pd.tseries.offsets.BDay(1)
    prv = idx - pd.tseries.offsets.BDay(1)
    is_last = pd.Series(idx.month != nxt.month, index=idx)
    is_first = pd.Series(idx.month != prv.month, index=idx)
    pre = pd.Series(False, index=idx)
    for h in HOLIDAYS:
        p = idx.searchsorted(h)
        if p >= len(idx):
            continue  # holiday not reached yet in this series
        for k in range(max(0, p - 3), p):
            pre.iloc[k] = True
    return is_last, is_first, pre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=1200)
    args = ap.parse_args()

    cst = timezone(timedelta(hours=8))
    today = pd.Timestamp(datetime.now(cst).date())
    payload = {"generated": datetime.now(cst).strftime("%Y-%m-%d %H:%M"),
               "caveat": CAVEAT, "today": {}}
    # today's flags from calendar math (works pre-open, before today's bar exists)
    cal = pd.bdate_range(today - pd.tseries.offsets.BDay(5),
                         today + pd.tseries.offsets.BDay(5))
    tl, tf, tp = flags(cal)
    payload["today"] = {"date": str(today.date()),
                        "month_end": bool(tl.get(today, False)),
                        "month_start": bool(tf.get(today, False)),
                        "pre_holiday": bool(tp.get(today, False))}
    # pooled stats across broad ETFs so the sample is not a single instrument
    pooled = []
    for code in PROXIES:
        try:
            df = fetch_stock_data(code, days=args.days)
            if df is None or df.empty:
                continue
            d = df.set_index(pd.to_datetime(df["date"]))["close"].astype(float)
            d = d[~d.index.duplicated(keep="last")].sort_index()
            fwd = d.shift(-1) / d - 1
            il, iff, ip = flags(d.index)
            trend = d > d.rolling(50).mean()
            m = fwd.notna() & (fwd != 0)
            for name, sel in (("month_end", il), ("month_start", iff),
                              ("pre_holiday", ip), ("pre_holiday_uptrend", ip & trend)):
                r = fwd[m & sel]
                pooled += [(name, float(x)) for x in r]
        except Exception as e:
            print(f"calendar: {code} failed: {str(e)[:50]}", file=sys.stderr)
    stats = {}
    for name in ("month_end", "month_start", "pre_holiday", "pre_holiday_uptrend"):
        vals = [v for n, v in pooled if n == name]
        if len(vals) >= 30:
            stats[name] = {"n": len(vals),
                           "p_up": round(sum(v > 0 for v in vals) / len(vals), 4),
                           "mean_bp": round(sum(vals) / len(vals) * 1e4, 1)}
    payload["stats"] = stats
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"calendar written: today={payload['today']} stats_n="
          f"{ {k: v['n'] for k, v in stats.items()} }")


if __name__ == "__main__":
    main()
