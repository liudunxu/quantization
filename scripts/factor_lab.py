#!/usr/bin/env python3
"""Out-of-sample factor composite experiment.

1. On a SELECTION window, measure each feature's cross-sectional IC and
   pick the top K by |ICIR| (with sign).
2. Build a composite = sum(sign_i * cross-sectional zscore(feature_i)).
3. On a separate HOLDOUT window, measure the composite's IC and run a
   top-N long-only backtest (reusing the honest cross-sectional engine).

Feature selection never sees the holdout -> honest generalization test.

Usage:
    python scripts/factor_lab.py --max-stocks 35 --horizons 10,20 --top-k 8
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.feature_ic import (  # noqa: E402
    DROP,
    build_panels,
    feature_panel,
    ic_series,
)
from src.backtest.cross_sectional import cross_sectional_backtest  # noqa: E402
from src.features import get_feature_combinator  # noqa: E402
from src.utils import get_cache, get_config  # noqa: E402

HOLDOUT = 120


class FactorModel:
    """Wraps a precomputed cross-sectional composite score per stock."""

    def __init__(self, series):
        self.series = series

    def predict_scores(self, df):
        idx = pd.to_datetime(df["date"])
        return np.array([float(self.series.get(d, 0.0)) for d in idx])


def zscore(panel):
    mu = panel.mean(axis=1)
    sd = panel.std(axis=1).replace(0, np.nan)
    return panel.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stocks", type=int, default=35)
    ap.add_argument("--horizons", type=str, default="10,20")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--codes", type=str, default=None)
    args = ap.parse_args()

    from scripts.scan import load_watchlist
    codes = args.codes.split(",") if args.codes else load_watchlist()[: args.max_stocks]
    cfg = get_config()
    comb = get_feature_combinator(get_cache(cfg.get("data.cache_dir", "cache")))

    # A-share universe (strongest signal found there); keep single market
    dfs = {}
    for c in codes:
        c = c.strip()
        if not c.endswith((".SH", ".SZ")):
            continue
        try:
            df = comb.get_combined_features(c, days=500)
            if len(df) >= 250:
                dfs[c] = df.reset_index(drop=True)
        except Exception as e:
            print(f"  skip {c}: {str(e)[:40]}")
    print(f"A-share universe: {len(dfs)} stocks")
    if len(dfs) < 8:
        print("not enough stocks")
        return

    dates, close = build_panels(dfs)
    dates = dates[-370:]
    close = close.reindex(dates)
    sel_dates = dates[:-HOLDOUT]
    test_start = dates[-HOLDOUT]
    print(f"selection: {sel_dates[0].date()}..{sel_dates[-1].date()} | "
          f"holdout: {test_start.date()}..{dates[-1].date()}")

    sample = next(iter(dfs.values()))
    feats = [f for f in sorted(set().union(*[set(d.columns) for d in dfs.values()]) - DROP)
             if f in sample.columns and pd.api.types.is_numeric_dtype(sample[f])]
    panels = {f: feature_panel(dfs, dates, f) for f in feats}

    for h in [int(x) for x in args.horizons.split(",")]:
        fwd = close.shift(-h) / close - 1
        # 1) select features on SELECTION window only
        scores = []
        for f in feats:
            ic = ic_series(panels[f].reindex(sel_dates), fwd.reindex(sel_dates))
            if len(ic) < 30:
                continue
            ir = ic.mean() / ic.std() if ic.std() > 0 else 0
            scores.append((f, ic.mean(), ir))
        scores.sort(key=lambda x: abs(x[2]), reverse=True)
        selected = scores[: args.top_k]
        print(f"\n=== horizon {h}d | top {args.top_k} factors (selection-window ICIR) ===")
        for f, ic, ir in selected:
            print(f"  {f:<28} IC={ic:+.3f} ICIR={ir:+.2f}")

        # 2) composite = sum(sign * cross-sectional zscore)
        comp = pd.DataFrame(0.0, index=dates, columns=close.columns)
        for f, ic, ir in selected:
            sign = 1.0 if ic >= 0 else -1.0
            comp = comp.add(sign * zscore(panels[f]), fill_value=0.0)

        # 3) holdout IC (out-of-sample)
        hold_ic = ic_series(comp.reindex(dates[-HOLDOUT:]), fwd.reindex(dates[-HOLDOUT:]))
        ic_mean = hold_ic.mean()
        icir = ic_mean / hold_ic.std() if hold_ic.std() > 0 else 0
        print(f"  HOLDOUT composite IC={ic_mean:+.3f} ICIR={icir:+.2f} (n={len(hold_ic)})")

        # Regime-conditional IC: split holdout by TRAILING market state
        # (universe median trailing 20d return — known at each date, no look-ahead)
        regime = close.pct_change(20).median(axis=1).reindex(hold_ic.index)
        ic_up = hold_ic[regime > 0]
        ic_dn = hold_ic[regime <= 0]
        print(f"  IC by regime: UP={ic_up.mean():+.3f} (n={len(ic_up)}) | "
              f"DOWN={ic_dn.mean():+.3f} (n={len(ic_dn)})")

        # 4) top-N backtest on holdout (reuse honest engine)
        models = {c: FactorModel(comp[c]) for c in dfs}
        try:
            res = cross_sectional_backtest(
                dfs, models, test_start, top_n=args.top_n, rebalance=h,
                rank_buffer=2, bear_cash=False,
            )
            print(f"  top{args.top_n}/{h}d backtest: ret={res.total_return:+.2%} "
                  f"sharpe={res.sharpe:.2f} maxDD={res.max_drawdown:.1%} "
                  f"turnover={res.turnover:.1%} | B&H={res.benchmark_return:+.2%} "
                  f"| excess={res.total_return - res.benchmark_return:+.2%}")
        except Exception as e:
            print(f"  backtest failed: {str(e)[:60]}")


if __name__ == "__main__":
    main()
