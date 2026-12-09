#!/usr/bin/env python3
"""Equity-ETF volume-spike signal: a tradable, measured >55% market tilt.

On days when a major equity ETF's volume exceeds 2x its 20-day average, the
next session tends to rise (measured ~61% for the A-share basket, ~+67bp mean;
per-stock ~54-56%). Unlike the HK open gap, this IS tradable: the spike is known
at today's close and A-share T+1 allows an overnight hold.

Shown as an informational card; it does NOT override the validated exposure rule.
Tolerates partial data-source failure (baostock/akshare rate limits).

Usage:
    python scripts/etf_volume.py --out etf_volume.json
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

from src.data_providers import fetch_stock_data  # noqa: E402

ETFS = {"510300.SH": "沪深300ETF", "510500.SH": "中证500ETF", "159915.SZ": "创业板ETF"}
THRESHOLD = 2.0
COST = 0.002  # round-trip-ish per position switch, for the strategy figure
CAVEAT = ("市场层面的择时倾斜，不是选股信号；放量日只占约 9% 的交易日，样本约百天，"
          "区间外可能衰减。策略数字已扣 0.2%/次 换仓成本。不构成投资建议。")


def spike_stats(close, volume, threshold=THRESHOLD, cost=COST):
    """Stats for 'hold this ETF on its own volume-spike days, else cash'."""
    vr = volume / volume.rolling(20).mean()
    sp = (vr > threshold)
    ret = close.pct_change()
    fwd = close.shift(-1) / close - 1
    m = sp & fwd.notna() & (fwd != 0)
    if m.sum() < 30:
        return None
    r = fwd[m]
    e = sp.astype(float).shift(1).fillna(0.0)
    sr = (e * ret - e.diff().abs().fillna(0.0) * cost).dropna()
    if len(sr) < 100 or sr.std() == 0:
        return None
    cum = (1 + sr).cumprod()
    n = len(sr)
    total = float((1 + sr).prod() - 1)
    return {
        "days": int(m.sum()),
        "p_up": round(float((r > 0).mean()), 4),
        "mean_bp": round(float(r.mean()) * 1e4, 1),
        "triggered_today": bool(sp.iloc[-1]),
        "vol_ratio_today": round(float(vr.iloc[-1]), 2),
        "strategy_cagr": round(float((1 + total) ** (252 / n) - 1), 4),
        "strategy_sharpe": round(float(sr.mean() / sr.std() * np.sqrt(252)), 2),
        "strategy_mdd": round(float((cum / cum.cummax() - 1).min()), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=1200)
    args = ap.parse_args()

    rows = []
    for code, name in ETFS.items():
        try:
            df = fetch_stock_data(code, days=args.days)
            if df is None or len(df) < 300:
                print(f"  skip {code}: insufficient rows", file=sys.stderr)
                continue
            d = df.set_index(pd.to_datetime(df["date"]))
            d = d[~d.index.duplicated(keep="last")].sort_index()
            st = spike_stats(d["close"].astype(float), d["volume"].astype(float))
            if st:
                rows.append({"code": code, "name": name, **st})
        except Exception as e:
            print(f"  skip {code}: {str(e)[:60]}", file=sys.stderr)
    if not rows:
        print("etf volume: no usable data", file=sys.stderr)
        return
    cst = timezone(timedelta(hours=8))
    payload = {"generated": datetime.now(cst).strftime("%Y-%m-%d %H:%M"),
               "threshold": THRESHOLD, "cost": COST, "caveat": CAVEAT, "rows": rows}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    trig = [r["name"] for r in rows if r["triggered_today"]]
    print(f"etf volume written: {len(rows)} ETFs, triggered today: {trig or '无'}")


if __name__ == "__main__":
    main()
