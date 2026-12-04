#!/usr/bin/env python3
"""Validate the trend-following strategy's actual P&L (not just accuracy).

Backtests TrendMAStrategy (enter on cross above MA, exit on cross below)
through the honest engine (next-open fills, costs, stamp duty, T+1) over
full history, aggregated per market vs buy & hold.

Usage:
    python scripts/trend_backtest.py --max-stocks 50 --days 700
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from src.backtest.engine import BacktestEngine  # noqa: E402
from src.backtest.rule_strategies import TrendMAStrategy  # noqa: E402
from src.data_providers import fetch_stock_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stocks", type=int, default=50)
    ap.add_argument("--days", type=int, default=700)
    ap.add_argument("--codes", type=str, default=None)
    args = ap.parse_args()

    from scripts.scan import load_watchlist
    codes = args.codes.split(",") if args.codes else load_watchlist()[: args.max_stocks]

    groups = {"A股": [], "港股": [], "美股": []}
    for c in codes:
        c = c.strip()
        try:
            df = fetch_stock_data(c, days=args.days)
            if df is None or len(df) < 250:
                continue
            df = df.reset_index(drop=True)
            g = "A股" if c.endswith((".SH", ".SZ")) else "港股" if c.endswith(".HK") else "美股"
            groups[g].append((c, df))
        except Exception as e:
            print(f"  skip {c}: {str(e)[:40]}")

    mas = (50, 100, 200)
    for gname, stocks in groups.items():
        if len(stocks) < 5:
            continue
        print(f"\n===== {gname} ({len(stocks)} stocks, ~{args.days}d) =====")
        print(f"  {'MA':<6}{'avgRet':>9}{'avgDD':>8}{'Sharpe':>8}{'trades':>8}{'beatB&H':>9}")
        for ma in mas:
            rets, dds, sharpes, trades, beats, bhs = [], [], [], [], 0, []
            for c, df in stocks:
                a_share = c.endswith((".SH", ".SZ"))
                eng = BacktestEngine(
                    initial_cash=100000, commission=0.001, slippage=0.001,
                    lot_size=1 if not (a_share or c.endswith(".HK")) else 100,
                    t_plus_one=a_share,
                    sell_tax=0.0005 if a_share else 0.0,
                )
                try:
                    res = eng.run(df, TrendMAStrategy(ma))
                except Exception:
                    continue
                rets.append(res.total_return)
                dds.append(res.max_drawdown)
                sharpes.append(res.sharpe_ratio)
                trades.append(res.total_trades)
                bhs.append(res.buy_hold_return)
                if res.total_return > res.buy_hold_return:
                    beats += 1
            if not rets:
                continue
            n = len(rets)
            print(f"  MA{ma:<4}{np.mean(rets):>+8.1%}{np.mean(dds):>7.1%}"
                  f"{np.mean(sharpes):>8.2f}{np.mean(trades):>8.1f}"
                  f"{beats}/{n:>6}")
        print(f"  buy&hold avg: {np.mean(bhs):+.1%}")


if __name__ == "__main__":
    main()
