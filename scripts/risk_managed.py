#!/usr/bin/env python3
"""Risk-managed core: passive equal-weight basket + regime de-risking.

Synthesis of the experiments: the ML strategies miss beta (underperform
buy & hold in bulls); the only stable edge is reducing exposure in bear
regimes. So: hold the basket passively, cut exposure when the market
trend is down. Tested over the FULL history (not one window) to avoid
overfitting the regime rule.

Regime signals (all trailing, known at each date; applied with 1-day lag):
  - basket close vs its MA(L)
  - trailing L-day basket return > 0

Usage:
    python scripts/risk_managed.py --max-stocks 40 --days 700
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from scripts.feature_ic import build_panels  # noqa: E402
from src.features import get_feature_combinator  # noqa: E402
from src.utils import get_cache, get_config  # noqa: E402

COST = 0.002  # round-trip cost approximation on exposure change


def basket_index(close):
    norm = close.div(close.iloc[0])
    return norm.mean(axis=1)


def metrics(eq):
    ret = eq.iloc[-1] / eq.iloc[0] - 1
    dd = (eq / eq.cummax() - 1).min()
    daily = eq.pct_change().dropna()
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0
    n = len(eq)
    annual = (1 + ret) ** (252 / max(n, 1)) - 1
    return ret, annual, dd, sharpe


def simulate(basket, exposure, cost=COST):
    """exposure applied with 1-day lag; cost on exposure changes."""
    exp = exposure.shift(1).fillna(0)
    bret = basket.pct_change().fillna(0)
    turnover = exp.diff().abs().fillna(0)
    strat_ret = exp * bret - turnover * cost
    eq = (1 + strat_ret).cumprod()
    return eq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stocks", type=int, default=40)
    ap.add_argument("--days", type=int, default=700)
    ap.add_argument("--codes", type=str, default=None)
    args = ap.parse_args()

    from scripts.scan import load_watchlist
    codes = args.codes.split(",") if args.codes else load_watchlist()[: args.max_stocks]
    cfg = get_config()
    comb = get_feature_combinator(get_cache(cfg.get("data.cache_dir", "cache")))

    groups = {"A股": {}, "港股": {}, "美股": {}}
    for c in codes:
        c = c.strip()
        try:
            df = comb.get_combined_features(c, days=args.days)
            if len(df) >= 200:
                g = "A股" if c.endswith((".SH", ".SZ")) else "港股" if c.endswith(".HK") else "美股"
                groups[g][c] = df.reset_index(drop=True)
        except Exception as e:
            print(f"  skip {c}: {str(e)[:40]}")

    for gname, dfs in groups.items():
        if len(dfs) < 5:
            continue
        dates, close = build_panels(dfs)
        close = close.ffill()
        basket = basket_index(close).dropna()
        if len(basket) < 250:
            continue
        bh_eq = basket / basket.iloc[0]
        br, ba, bdd, bs = metrics(bh_eq)
        print(f"\n===== {gname} ({len(dfs)} stocks, {len(basket)} days) =====")
        print(f"  buy&hold:        ret={br:+.1%} annual={ba:+.1%} maxDD={bdd:.1%} sharpe={bs:.2f}")
        print(f"  {'signal':<18}{'ret':>9}{'annual':>9}{'maxDD':>9}{'sharpe':>8}{'exposure':>10}")
        for L in (50, 100, 200):
            ma = basket.rolling(L).mean()
            exp_ma = (basket > ma).astype(float)
            exp_ret = (basket.pct_change(L) > 0).astype(float)
            for name, exp in ((f"close>MA{L}", exp_ma), (f"ret{L}>0", exp_ret)):
                eq = simulate(basket, exp)
                r, a, dd, s = metrics(eq)
                avg_exp = exp.shift(1).mean()
                print(f"  {name:<18}{r:>+8.1%}{a:>+8.1%}{dd:>8.1%}{s:>8.2f}{avg_exp:>9.0%}")


if __name__ == "__main__":
    main()
