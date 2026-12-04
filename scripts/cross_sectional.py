#!/usr/bin/env python3
"""Cross-sectional portfolio backtest over the watchlist.

Ranks the universe each rebalance and holds the top N equal-weighted,
vs an equal-weight buy & hold benchmark of the same universe.

Usage:
    python scripts/cross_sectional.py --max-stocks 30 --sweep
    python scripts/cross_sectional.py --top-n 5 --rebalance 5 --max-stocks 64
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from src.backtest.cross_sectional import (  # noqa: E402
    cross_sectional_backtest,
    train_universe_models,
)
from src.features import get_feature_combinator  # noqa: E402
from src.utils import get_cache, get_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--rebalance", type=int, default=5)
    ap.add_argument("--holdout", type=int, default=120)
    ap.add_argument("--days", type=int, default=500)
    ap.add_argument("--max-stocks", type=int, default=30)
    ap.add_argument("--codes", type=str, default=None)
    ap.add_argument("--sweep", action="store_true", help="test several top_n/rebalance combos")
    args = ap.parse_args()

    from scripts.scan import load_watchlist

    codes = args.codes.split(",") if args.codes else load_watchlist()[: args.max_stocks]
    cfg = get_config()
    comb = get_feature_combinator(get_cache(cfg.get("data.cache_dir", "cache")))

    dfs = {}
    for c in codes:
        c = c.strip()
        try:
            df = comb.get_combined_features(c, days=args.days)
            if len(df) >= 150:
                dfs[c] = df.reset_index(drop=True)
        except Exception as e:
            print(f"  skip {c}: {str(e)[:60]}")

    # Group by market: never mix currencies or trading calendars in one book
    groups = {"A股": {}, "港股": {}, "美股": {}}
    for c, df in dfs.items():
        if c.endswith((".SH", ".SZ")):
            groups["A股"][c] = df
        elif c.endswith(".HK"):
            groups["港股"][c] = df
        else:
            groups["美股"][c] = df

    combos = [(3, 5), (5, 5), (8, 5), (5, 10), (10, 10)] if args.sweep \
        else [(args.top_n, args.rebalance)]

    for gname, gdfs in groups.items():
        if len(gdfs) < 3:
            continue
        print(f"\n===== {gname} ({len(gdfs)} stocks) =====")
        all_dates = sorted(set().union(*[set(pd.to_datetime(d["date"])) for d in gdfs.values()]))
        if len(all_dates) < args.holdout + 60:
            print("  not enough common history")
            continue
        test_start = all_dates[-args.holdout]
        print(f"  test: {test_start.date()} -> {all_dates[-1].date()}")
        models = train_universe_models(gdfs, test_start, forward_days=5, threshold=0.01)
        print(f"  trained {len(models)} models")
        print(f"  {'topN/reb':<10}{'return':>9}{'annual':>9}{'sharpe':>8}{'maxDD':>8}"
              f"{'turnover':>10}{'vs B&H':>9}")
        bench = 0.0
        for n, r in combos:
            if len(models) < n:
                continue
            res = cross_sectional_backtest(gdfs, models, test_start, top_n=n, rebalance=r)
            bench = res.benchmark_return
            print(f"  {n}/{r:<8}{res.total_return:>+8.2%}{res.annual_return:>+8.2%}"
                  f"{res.sharpe:>8.2f}{res.max_drawdown:>7.1%}{res.turnover:>9.1%}"
                  f"{res.total_return - res.benchmark_return:>+8.2%}")
        print(f"  equal-weight buy & hold: {bench:+.2%}")


if __name__ == "__main__":
    main()
