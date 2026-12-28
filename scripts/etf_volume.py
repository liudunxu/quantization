#!/usr/bin/env python3
"""Equity-ETF volume-spike research signal.

Historical close-to-close measurements found stronger next-session returns after
large volume. Those figures are not next-open executable performance: entry
fills, A-share T+1, and actual exposure-change costs require separate scoring.

Shown as an informational card. market_regime.py also records `spike_today` /
`spike_etfs` on fresh matching bars, but since 2026-12-28 volume spikes are
information-only and never override `suggested_exposure` (see docs §8 recheck).
Tolerates partial data-source failure (baostock/akshare rate limits).

Usage:
    python scripts/etf_volume.py --out etf_volume.json
"""

import argparse
import json
import os
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data_providers import fetch_stock_data  # noqa: E402
from src.data_providers.fetch_stock_data import reference_date  # noqa: E402

ETFS = {"510300.SH": "沪深300ETF", "510500.SH": "中证500ETF", "159915.SZ": "创业板ETF"}
THRESHOLD = 2.0
COST = 0.002  # round-trip-ish per position switch, for the strategy figure
CAVEAT = ("市场层面的历史收盘到收盘研究，不是选股信号或可成交业绩；放量日样本有限，"
          "区间外可能衰减。策略数字仅扣 0.2%/次 假设换仓成本，未校正开盘成交与 T+1。")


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

    rows, skipped = [], []
    for code, name in ETFS.items():
        try:
            df = fetch_stock_data(code, days=args.days, min_rows=300)
            if df is None or len(df) < 300:
                n_rows = 0 if df is None else len(df)
                skipped.append({"code": code, "name": name,
                                "reason": f"历史 K 线 {n_rows} 根，不足 300 根"})
                print(f"  skip {code}: insufficient rows", file=sys.stderr)
                continue
            data_date = pd.to_datetime(df["date"]).max().strftime("%Y-%m-%d")
            expected = os.environ.get("SUPABASE_AS_OF_A_SHARE") or reference_date(code)
            if data_date != expected:
                skipped.append({"code": code, "name": name,
                                "reason": f"行情停在 {data_date}（应为 {expected}）"})
                print(f"  skip {code}: stale bar {data_date} != {expected}", file=sys.stderr)
                continue
            d = df.set_index(pd.to_datetime(df["date"]))
            d = d[~d.index.duplicated(keep="last")].sort_index()
            volume = d["volume"].astype(float)
            st = spike_stats(d["close"].astype(float), volume)
            if st:
                rows.append({"code": code, "name": name, "data_date": data_date, **st})
            else:
                n_sp = int(((volume / volume.rolling(20).mean()) > THRESHOLD).sum())
                reason = (f"量比 >{THRESHOLD:.0f} 仅 {n_sp} 次，不足 30 次" if n_sp < 30
                          else "有效收益序列不足")
                skipped.append({"code": code, "name": name, "reason": reason})
                print(f"  skip {code}: insufficient spike samples ({n_sp})", file=sys.stderr)
        except Exception as e:
            skipped.append({"code": code, "name": name,
                            "reason": f"数据获取失败（{type(e).__name__}）"})
            print(f"  skip {code}: {str(e)[:60]}", file=sys.stderr)
    if not rows:
        print("etf volume: no usable data", file=sys.stderr)
        return
    cst = timezone(timedelta(hours=8))
    payload = {"generated": datetime.now(cst).strftime("%Y-%m-%d %H:%M"),
               "threshold": THRESHOLD, "cost": COST, "caveat": CAVEAT, "rows": rows,
               "skipped": skipped}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    trig = [r["name"] for r in rows if r["triggered_today"]]
    print(f"etf volume written: {len(rows)} ETFs, triggered today: {trig or '无'}")


if __name__ == "__main__":
    main()
