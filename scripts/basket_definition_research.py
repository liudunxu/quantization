#!/usr/bin/env python3
"""Basket-definition robustness for the exposure rule (read-only research).

The published basket is the mean of each constituent's price normalized at its own
first valid close: equal share counts at inception, so weights drift toward prior
winners and late entrants start underweight. This script re-runs the same rule
(MA50 ramp + volatility target + A-share ETF-spike overlay, next-open fills,
turnover cost) on alternative definitions to see which conclusions survive:

  weighting:  drift (published) / equal weight rebalanced daily / every 20 / 60 sessions
  universe:   all watchlist A codes / A-share equities only / indices only /
              the investable 3-ETF research basket

No ledger writes, no change to published signals.

Usage:
    python scripts/basket_definition_research.py --days 400
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from scripts.market_regime import (  # noqa: E402
    _basket_prices,
    etf_spike_dates,
    execution_stats_from_series,
    exposure_from_gap,
    suggested_exposure,
)
from scripts.scan import load_watchlist  # noqa: E402
from src.data_providers import fetch_stock_data  # noqa: E402

A_INDICES = ("000001.SH", "399001.SZ", "399006.SZ")
A_ETFS = ("513310.SH", "588080.SH", "518880.SH", "159302.SZ", "159567.SZ",
          "159632.SZ", "513500.SH", "513050.SH", "159305.SZ", "159870.SZ")
ETF_BASKET = ("510300.SH", "510500.SH", "159915.SZ")
COST = 0.002
MIN_ROWS = 120


def equity_only(dfs):
    """Drop indices and ETFs: what is left is single-name A-share equity."""
    return {c: d for c, d in dfs.items() if c not in A_INDICES and c not in A_ETFS}


def drift_basket(dfs, column="close"):
    """Published definition: mean of prices normalized at each own first valid bar."""
    return _basket_prices(dfs, column)[0]


def equal_weight_basket(dfs, column="close"):
    """Rebalanced every session: mean of constituent returns, compounded."""
    _, norm = _basket_prices(dfs, column)
    return (1 + (norm / norm.shift(1) - 1).mean(axis=1)).cumprod()


def rebalanced_basket(dfs, column="close", period=20, cost=COST):
    """Equal weight from the first session, restored every `period` sessions.

    Constituent turnover is charged at each rebalance, so the benchmark is not
    flattered by free daily rebalancing. A missing bar counts as a held position
    (zero return that session). Returns (gross, costed, turnover).
    """
    _, norm = _basket_prices(dfs, column)
    rets = (norm / norm.shift(1) - 1).fillna(0.0)
    port = [0.0] * len(norm)
    turnover = [0.0] * len(norm)
    w = pd.Series(0.0, index=norm.columns)
    eligible = norm.iloc[0].notna()
    w[eligible] = 1.0 / int(eligible.sum())
    for i in range(1, len(norm)):
        port[i] = float((w * rets.iloc[i]).sum())
        drifted = w * (1 + rets.iloc[i])
        total = drifted.sum()
        w = drifted / total if total > 0 else drifted
        if period and i % period == 0:
            ok = norm.iloc[i].notna()
            target = pd.Series(0.0, index=norm.columns)
            if ok.any():
                target[ok] = 1.0 / int(ok.sum())
            turnover[i] = float((target - w).abs().sum())
            w = target
    gross = pd.Series(port, index=norm.index)
    turn = pd.Series(turnover, index=norm.index)
    return (1 + gross).cumprod(), (1 + gross - turn * cost).cumprod(), turn


def regime_from_series(close):
    """Today's gap / vol / exposure for an arbitrary basket series."""
    last = close.iloc[-1]
    out = {"data_date": close.index[-1].strftime("%Y-%m-%d")}
    for window in (50, 100, 200):
        ma = close.rolling(window).mean()
        out[f"gap{window}"] = float(last / ma.iloc[-1] - 1) if pd.notna(ma.iloc[-1]) else None
    vol20 = float(close.pct_change().rolling(20).std().iloc[-1] * 252 ** 0.5)
    out["vol20"] = vol20 if vol20 == vol20 else None
    gap50 = out["gap50"]
    out["trend_exposure"] = exposure_from_gap(gap50) if gap50 is not None else None
    out["suggested_exposure"] = (suggested_exposure(gap50, vol20)
                                 if gap50 is not None else None)
    return out


def _fetch(codes, days):
    out = {}
    for code in codes:
        try:
            df = fetch_stock_data(code, days=days)
            if df is not None and len(df) >= MIN_ROWS:
                out[code] = df.reset_index(drop=True)
            else:
                print(f"  skip {code}: {0 if df is None else len(df)} rows", file=sys.stderr)
        except Exception as e:  # a single dead code must not stop the study
            print(f"  skip {code}: {type(e).__name__} {str(e)[:50]}", file=sys.stderr)
    return out


def _variants(dfs):
    """(label, close series, open series, constituent turnover) for each definition."""
    yield "漂移加权(现行)", drift_basket(dfs), drift_basket(dfs, "open"), 0.0
    yield "日频再平衡等权", equal_weight_basket(dfs), equal_weight_basket(dfs, "open"), 0.0
    for period in (20, 60):
        gross, _, turn = rebalanced_basket(dfs, "close", period=period)
        _, costed, _ = rebalanced_basket(dfs, "open", period=period)
        yield f"每{period}日再平衡等权", gross, costed, float(turn.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=400)
    args = ap.parse_args()

    bars = _fetch(load_watchlist(), args.days)
    a_all = {c: d for c, d in bars.items() if c.endswith((".SH", ".SZ"))}
    hk = {c: d for c, d in bars.items() if c.endswith(".HK")}
    etf = _fetch(ETF_BASKET, args.days)
    spikes = etf_spike_dates(days=args.days)

    cases = [
        ("A股 全部成分", a_all, spikes),
        ("A股 仅权益", equity_only(a_all), spikes),
        ("港股 全部成分", hk, ()),
        ("A股宽基ETF（研究篮子）", etf, spikes),
    ]
    summary = {}
    for name, dfs, case_spikes in cases:
        if len(dfs) < 3:
            print(f"\n### {name}: 成分不足 ({len(dfs)})")
            continue
        print(f"\n### {name}（{len(dfs)} 只）")
        excess, dd_ok = [], True
        for label, close, opens, turn in _variants(dfs):
            stats = execution_stats_from_series(close, opens, cost=COST, spike_dates=case_spikes)
            snap = regime_from_series(close)
            if not stats:
                print(f"  {label}: 样本不足")
                continue
            s, b = stats["strategy"], stats["buy_hold"]
            excess.append(stats["excess_total_return"])
            dd_ok &= s["max_drawdown"] > b["max_drawdown"]
            halves = " | ".join(f"{p['start_date']}~{p['end_date']} {p['excess_total_return']:+.1%}"
                                for p in stats["subperiods"])
            print(f"  {label}: 策略 {s['total_return']:+.1%} Sharpe {s['sharpe']:.2f} "
                  f"回撤 {s['max_drawdown']:.1%} | 持有 {b['total_return']:+.1%} "
                  f"Sharpe {b['sharpe']:.2f} 回撤 {b['max_drawdown']:.1%} | "
                  f"超额 {stats['excess_total_return']:+.1%} | {stats['sessions']} 区间 "
                  f"{stats['start_date']}~{stats['end_date']} | 换仓 {s['rebalances']}"
                  + (f" | 成分换手 {turn:.1f}" if turn else ""))
            print(f"      今日 gap50 {snap['gap50']:+.2%} vol20 {snap['vol20']:.1%} -> "
                  f"趋势 {snap['trend_exposure']:.0%} / 建议 {snap['suggested_exposure']:.0%}")
            print(f"      半段超额 {halves}")
        if excess:
            summary[name] = (min(excess), max(excess), dd_ok)

    if a_all:
        _, norm = _basket_prices(a_all)
        w = norm.div(norm.sum(axis=1), axis=0)
        non_equity = [c for c in w.columns if c in A_INDICES or c in A_ETFS]
        # the first sessions only hold a handful of constituents; a share computed
        # there says nothing about the basket, so measure on full sessions only
        present = norm.notna().sum(axis=1) * 2 >= len(norm.columns)
        share = w[non_equity].sum(axis=1)[present]
        print(f"\n### A股漂移篮子集中度（{len(w.columns)} 只）")
        print(f"  非 A 股权益权重占比: 均值 {share.mean():.1%} 最大 {share.max():.1%} "
              f"今日 {share.iloc[-1]:.1%}")
        print(f"  有效成分数 1/Σw²: 均值 {(1 / (w ** 2).sum(axis=1)).mean():.1f} "
              f"今日 {(1 / (w ** 2).sum(axis=1)).iloc[-1]:.1f}")
        top = w.iloc[-1].sort_values(ascending=False).head(5)
        print("  今日权重 Top5: " + ", ".join(f"{c} {v:.1%}" for c, v in top.items()))

    print("\n### 汇总")
    for name, (lo, hi, dd_ok) in summary.items():
        print(f"  {name}: 超额 {lo:+.1%} ~ {hi:+.1%}；回撤改善在全部构造下成立: {dd_ok}")
    print("口径：当前 watchlist（幸存者偏差）、次日开盘成交、0.2%/换仓；"
          "漂移=各成分首日归一化后取均值；研究用途，非收益承诺。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
