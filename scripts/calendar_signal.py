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
PRE_HOLIDAY_GAP_DAYS = 4  # >=4 calendar days to the next session = long holiday
CAVEAT = ("日历异象会随时间衰减，样本为 3 只宽基 ETF 的历史收盘到收盘数据；"
          "日期为信号生成日而非预测日，仅作研究，不作为开仓依据。")


def trading_calendar():
    """Real CN trading calendar; falls back to business days if akshare fails."""
    try:
        import akshare as ak
        df = ak.calendar_trade_date_hist_sina()
        return pd.DatetimeIndex(sorted(pd.to_datetime(df["trade_date"])))
    except Exception as e:
        print(f"calendar: akshare calendar failed ({str(e)[:40]}), using business days",
              file=sys.stderr)
        return pd.bdate_range("2015-01-01", pd.Timestamp.today() + pd.Timedelta(days=400))


def build_flags(cal):
    """month-end / month-start / pre- and post-long-holiday flags from the calendar."""
    cal = pd.DatetimeIndex(sorted(cal))
    is_last = pd.Series(False, index=cal)
    is_first = pd.Series(False, index=cal)
    pre = pd.Series(False, index=cal)
    post = pd.Series(False, index=cal)
    for i in range(len(cal) - 1):
        if cal[i].month != cal[i + 1].month:
            is_last.iloc[i] = True
        if i > 0 and cal[i].month != cal[i - 1].month:
            is_first.iloc[i] = True
        if (cal[i + 1] - cal[i]).days >= PRE_HOLIDAY_GAP_DAYS:
            # measured optimum is ~5 sessions before, and ~10 after the long gap
            for k in range(max(0, i - 4), i + 1):
                pre.iloc[k] = True
            for k in range(i + 1, min(len(cal), i + 11)):
                post.iloc[k] = True
    return is_last, is_first, pre, post


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=1200)
    args = ap.parse_args()

    cst = timezone(timedelta(hours=8))
    today = pd.Timestamp(datetime.now(cst).date())
    cal = trading_calendar()
    is_last, is_first, pre, post = build_flags(cal)
    payload = {"generated": datetime.now(cst).strftime("%Y-%m-%d %H:%M"),
               "caveat": CAVEAT, "today": {}}
    ref = today if today in cal else cal[cal.searchsorted(today)]
    payload["today"] = {"date": str(ref.date()),
                        "month": int(ref.month),
                        "month_end": bool(is_last.get(ref, False)),
                        "month_start": bool(is_first.get(ref, False)),
                        "pre_holiday": bool(pre.get(ref, False)),
                        "post_holiday": bool(post.get(ref, False))}
    pooled = []
    for code in PROXIES:
        try:
            df = fetch_stock_data(code, days=args.days, min_rows=300)
            if df is None or df.empty:
                continue
            d = df.set_index(pd.to_datetime(df["date"]))["close"].astype(float)
            d = d[~d.index.duplicated(keep="last")].sort_index()
            fwd = d.shift(-1) / d - 1
            il = is_last.reindex(d.index).fillna(False)
            iff = is_first.reindex(d.index).fillna(False)
            ip = pre.reindex(d.index).fillna(False)
            ipo = post.reindex(d.index).fillna(False)
            trend = d > d.rolling(50).mean()
            m = fwd.notna() & (fwd != 0)
            for name, sel in (("month_end", il), ("month_start", iff),
                              ("pre_holiday", ip), ("pre_holiday_uptrend", ip & trend),
                              ("post_holiday", ipo),
                              ("this_month", pd.Series(d.index.month == today.month,
                                                       index=d.index))):
                pooled += [(name, float(x)) for x in fwd[m & sel]]
        except Exception as e:
            print(f"calendar: {code} failed: {str(e)[:50]}", file=sys.stderr)
    stats = {}
    for name in ("month_end", "month_start", "pre_holiday", "pre_holiday_uptrend",
                 "post_holiday", "this_month"):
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
