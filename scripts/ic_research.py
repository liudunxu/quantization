#!/usr/bin/env python3
"""Cross-sectional RankIC research: can a score rank stocks instead of calling directions?

Qlib-style evaluation. Per signal date, rank every stock's score against its
forward return. Per-stock direction accuracy hides exactly what a ranking model
is good at, which is why the published hit rate says so little.

Read-only research: no ledger writes, no change to published signals.

Usage:
    python scripts/ic_research.py --days 250 --max-stocks 30
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

HORIZONS = (1, 5, 20)
MA_WINDOW = 50
MIN_NAMES = 5


def build_panel(bars, horizons=HORIZONS):
    """One row per (date, code): MA50 gap score plus forward returns."""
    frames = []
    for code, df in bars.items():
        df = df.sort_values("date").reset_index(drop=True)
        close = df["close"].astype(float)
        frame = pd.DataFrame({
            "date": pd.to_datetime(df["date"]),
            "code": code,
            "score": close / close.rolling(MA_WINDOW).mean() - 1.0,
        })
        for h in horizons:
            frame[f"ret_{h}"] = close.shift(-h) / close - 1.0
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize(panel, horizon, min_names=MIN_NAMES):
    """Per-date Spearman RankIC and top-vs-bottom quintile spread."""
    ret = f"ret_{horizon}"
    ics, spreads = [], []
    for _, day in panel.groupby("date"):
        day = day.dropna(subset=["score", ret])
        if len(day) < min_names:
            continue
        ic = day["score"].corr(day[ret], method="spearman")
        if pd.isna(ic):
            continue
        ics.append(ic)
        ranked = day.sort_values("score")
        k = max(1, len(ranked) // 5)
        spreads.append(ranked[ret].tail(k).mean() - ranked[ret].head(k).mean())
    if not ics:
        return None
    series = pd.Series(ics)
    return {
        "dates": len(series),
        "rank_ic": round(float(series.mean()), 4),
        "icir": round(float(series.mean() / series.std()), 3) if series.std() > 0 else None,
        "positive_share": round(float((series > 0).mean()), 3),
        "top_bottom_per_session": round(float(pd.Series(spreads).mean()), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=250)
    ap.add_argument("--max-stocks", type=int, default=30)
    args = ap.parse_args()

    from scripts.scan import load_watchlist
    from src.data_providers import fetch_stock_data

    bars = {}
    for code in load_watchlist()[:args.max_stocks]:
        try:
            df = fetch_stock_data(code, days=args.days + MA_WINDOW + max(HORIZONS))
            if df is not None and not df.empty and len(df) > MA_WINDOW + max(HORIZONS):
                bars[code] = df
        except Exception as e:
            print(f"  skip {code}: {type(e).__name__}: {str(e)[:60]}", file=sys.stderr)
    if len(bars) < MIN_NAMES:
        print("not enough histories for a cross-section", file=sys.stderr)
        return 1
    print(f"universe: {len(bars)} stocks")
    panel = build_panel(bars)
    for h in HORIZONS:
        result = summarize(panel, h)
        print(f"h{h}: {result}")
    print("口径：当前 watchlist（有幸存者偏差），收盘到收盘，不含成本，非可执行业绩。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
