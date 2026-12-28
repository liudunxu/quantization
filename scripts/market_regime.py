#!/usr/bin/env python3
"""Daily market-regime signal: equal-weight basket trend -> suggested exposure.

The validated edge (equal-weight basket held passively, de-risked when the
basket trend is down: Sharpe 1.05->1.40, drawdown -45%->-18%, A-shares 701d).

Primary signal: basket close vs MA50 (validated). MA100/200 shown as context.
Suggested exposure: ramp on the MA50 gap, in 25% steps (+3% -> 100%, 0 -> 50%,
-3% -> 0%) — beat the 0/100 rule on Sharpe, drawdown and turnover — then scaled
down when the basket's 20-day realized volatility exceeds 15% (no leverage).
ETF volume spikes are reported as informational context only: the former
"spike day -> force 100% exposure" override cut 6y next-open Sharpe from 1.36 to
0.64 on the 3 broad ETFs (see docs §8, 2026-12-28 recheck) and was retired.

Historical evidence is close-to-close research on the watchlist basket, not
next-open executable performance. The default universe is the full watchlist;
--max-stocks remains an explicit optional cap.

Usage:
    python scripts/market_regime.py --out market_regime.json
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


def exposure_from_gap(gap50, band=0.03, step=0.25):
    """Basket gap vs MA50 -> exposure in 25% steps: +3% -> 100%, 0 -> 50%, -3% -> 0%.

    The 0/100 rule whipsaws on a basket sitting right at its MA50; the ramp
    beat it on Sharpe, drawdown and turnover in both markets (docs §7).
    """
    x = min(max(0.5 + gap50 / (2 * band), 0.0), 1.0)
    return round(x / step) * step


def suggested_exposure(gap50, vol20, band=0.03, step=0.25, target_vol=0.15):
    """Trend ramp, then volatility targeting: never levered, only scaled down.

    vol20 is the basket's annualized 20-day realized volatility. Cutting
    exposure in high-vol regimes took A-share drawdown -20% -> -12% and HK
    -36% -> -18% at a slightly higher Sharpe (docs §8).
    """
    base = exposure_from_gap(gap50, band, step)
    if base == 0 or not (isinstance(vol20, (int, float)) and vol20 > 0):
        return base  # also covers NaN / None / zero vol
    return round(min(1.0, target_vol / vol20) * base / step) * step


def _basket_prices(dfs, column="close"):
    dates = sorted(set().union(*[set(pd.to_datetime(d["date"])) for d in dfs.values()]))
    dates = pd.DatetimeIndex(dates)
    frame = pd.DataFrame(index=dates)
    for c, df in dfs.items():
        s = df.set_index(pd.to_datetime(df["date"]))[column]
        frame[c] = s[~s.index.duplicated(keep="last")]
    raw = frame.reindex(dates)
    filled = raw.ffill() if column == "close" else raw
    # Cut a trailing session where most constituents have no real bar.
    ok = raw.notna().sum(axis=1) * 2 >= len(dfs)
    if ok.any():
        filled = filled.loc[: ok[ok].index[-1]]
    # Normalize at each constituent's own first valid price, not the union start.
    base = filled.apply(lambda s: s.loc[s.first_valid_index()]
                        if s.first_valid_index() is not None else float("nan"))
    norm = filled.div(base, axis=1)
    basket = norm.mean(axis=1).dropna()
    return basket, norm


def basket_regime(dfs):
    basket, norm = _basket_prices(dfs)
    if len(basket) < 60:
        return None
    last = basket.iloc[-1]
    out = {
        "n": len(dfs),
        "contributing": int(norm.iloc[-1].notna().sum()),
        "data_date": norm.index[-1].strftime("%Y-%m-%d"),
        "basket": float(last),
    }
    above_count = 0
    for L in (50, 100, 200):
        ma = basket.rolling(L).mean()
        if pd.isna(ma.iloc[-1]):
            out[f"ma{L}"] = "n/a"
            continue
        gap = float(last / ma.iloc[-1] - 1)
        above = gap > 0
        out[f"ma{L}"] = "above" if above else "below"
        out[f"gap{L}"] = gap
        if above:
            above_count += 1
    # primary regime: MA50 (validated)
    bull = out.get("ma50") == "above"
    out["regime"] = "bull" if bull else "bear"
    vol20 = float(basket.pct_change().rolling(20).std().iloc[-1] * 252 ** 0.5)
    # NaN would serialize as invalid JSON in api.json
    out["vol20"] = vol20 if vol20 == vol20 else None
    out["trend_exposure"] = exposure_from_gap(out["gap50"])  # before risk scaling
    out["suggested_exposure"] = suggested_exposure(out["gap50"], vol20)
    out["trend_strength"] = above_count  # 0..3 MAs above
    return out


def _execution_returns(open_basket, exposure, cost):
    """Close-t exposure trades at open t+1 and is held to the next open."""
    position = exposure.shift(1)
    previous = exposure.shift(2)
    ret = open_basket.pct_change()
    valid = (position.notna() & previous.notna() & ret.notna()
             & np.isfinite(ret) & (ret > -1))
    turnover = (position - previous).abs()
    strategy = position * ret - turnover * cost
    return strategy[valid], ret[valid], turnover[valid]


def execution_stats_from_series(close, opens, cost=0.002, spike_dates=()):
    """Exposure-rule research on ready-made basket series.

    Shared by the published basket and by the alternative basket definitions in
    `scripts/basket_definition_research.py`, so every definition is measured with
    the same rule, next-open fills and turnover cost.
    """
    dates = close.index.intersection(opens.index)
    close = close.loc[dates]
    opens = opens.loc[dates]
    if len(dates) < 100:
        return None

    ma50 = close.rolling(50).mean()
    gap = close / ma50 - 1
    vol = close.pct_change().rolling(20).std() * 252 ** 0.5
    ready = ma50.notna() & vol.notna() & np.isfinite(gap) & np.isfinite(vol)
    exposure = pd.Series(np.nan, index=dates)
    for date in dates[ready]:
        exposure.loc[date] = suggested_exposure(float(gap.loc[date]), float(vol.loc[date]))
    spikes = {pd.Timestamp(d).strftime("%Y-%m-%d") for d in spike_dates}
    for date in dates:
        if date.strftime("%Y-%m-%d") in spikes:
            exposure.loc[date] = 1.0

    strategy, benchmark, turnover = _execution_returns(opens, exposure, cost)
    if len(strategy) < 20:
        return None

    def metrics(returns):
        equity = (1 + returns).cumprod()
        std = returns.std()
        return {
            "total_return": float(equity.iloc[-1] - 1),
            "sharpe": float(returns.mean() / std * np.sqrt(252)) if std > 0 else 0.0,
            "max_drawdown": float((equity / equity.cummax() - 1).min()),
        }

    strategy_metrics = metrics(strategy)
    benchmark_metrics = metrics(benchmark)
    strategy_metrics.update({
        "rebalances": int((turnover > 0).sum()),
        "turnover": float(turnover.sum()),
    })
    subperiods = []
    mid = len(strategy) // 2
    for part in (strategy.iloc[:mid], strategy.iloc[mid:]):
        if len(part) < 20:
            continue
        bench_part = benchmark.loc[part.index]
        sm, bm = metrics(part), metrics(bench_part)
        subperiods.append({
            "start_date": part.index[0].strftime("%Y-%m-%d"),
            "end_date": part.index[-1].strftime("%Y-%m-%d"),
            "sessions": len(part),
            "strategy": sm,
            "buy_hold": bm,
            "excess_total_return": sm["total_return"] - bm["total_return"],
        })
    return {
        "rule": "trend_ramp_vol_target" + ("+etf_spike" if spikes else ""),
        "sessions": len(strategy),
        "start_date": strategy.index[0].strftime("%Y-%m-%d"),
        "end_date": strategy.index[-1].strftime("%Y-%m-%d"),
        "cost_per_turnover": cost,
        "spike_days": sum(d.strftime("%Y-%m-%d") in spikes for d in dates),
        "strategy": strategy_metrics,
        "buy_hold": benchmark_metrics,
        "subperiods": subperiods,
        "excess_total_return": (strategy_metrics["total_return"]
                                - benchmark_metrics["total_return"]),
        "caveat": ("当前 watchlist 分数仓位回溯；次日开盘调仓并按换仓比例扣费，"
                   "未模拟整手、容量与冲击成本，存在幸存者偏差，非收益承诺。"
                   "篮子为各成分按自身首个有效收盘归一化后取均值（初始等股数，权重随涨幅漂移，"
                   "并非每日再平衡等权）；超额对篮子构造敏感，回撤改善在多种构造下都成立"
                   "（见 docs/TRADING_LOGIC.md §8）。"),
    }


def basket_execution_stats(dfs, cost=0.002, spike_dates=()):
    """Fractional basket research with next-open fills and turnover costs."""
    close, _ = _basket_prices(dfs)
    opens, _ = _basket_prices(dfs, "open")
    return execution_stats_from_series(close, opens, cost=cost, spike_dates=spike_dates)


ETF_VOLUME = ("510300.SH", "510500.SH", "159915.SZ")


def etf_volume_spike(days=120, threshold=2.0, session=None):
    """Major equity ETFs trading >2x their 20-day average volume (informational).

    Close-to-close next-day drift looked positive on short windows, but under
    next-open execution forcing full exposure on spike days degraded Sharpe and
    drawdown (docs §8). Returned codes are shown as context and never change
    `suggested_exposure`. Returns [] on stale bars or fetch failure.
    """
    hit = []
    for code in ETF_VOLUME:
        try:
            df = fetch_stock_data(code, days=days)
            if df is None or len(df) < 30:
                continue
            last = pd.to_datetime(df["date"]).max().strftime("%Y-%m-%d")
            expected = os.environ.get("SUPABASE_AS_OF_A_SHARE") or reference_date(code)
            if last != expected or (session and last != session):
                continue
            v = df["volume"].astype(float)
            vr = v / v.rolling(20).mean()
            if len(vr) and vr.iloc[-1] > threshold:
                hit.append(code)
        except Exception:
            continue
    return hit


def etf_spike_dates(days=400, threshold=2.0):
    """Historical spike dates, used only for the retired-overlay comparison."""
    dates = set()
    for code in ETF_VOLUME:
        try:
            df = fetch_stock_data(code, days=days)
            if df is None or len(df) < 30:
                continue
            volume = df["volume"].astype(float)
            ratio = volume / volume.rolling(20).mean()
            dates.update(pd.to_datetime(df.loc[ratio > threshold, "date"]).dt.strftime("%Y-%m-%d"))
        except Exception:
            continue
    return dates


def etf_research_basket(days=400):
    """Separate investable ETF basket; never mixed into the watchlist market."""
    dfs = {}
    for code in ETF_VOLUME:
        try:
            df = fetch_stock_data(code, days=days)
            if df is not None and len(df) >= 120:
                dfs[code] = df.reset_index(drop=True)
        except Exception:
            continue
    if len(dfs) < 3:
        return None
    reg = basket_regime(dfs)
    if not reg:
        return None
    reg["expected"] = len(ETF_VOLUME)
    research = basket_execution_stats(dfs, spike_dates=())
    if research:
        reg["execution_research"] = research
    overlay = basket_execution_stats(dfs, spike_dates=etf_spike_dates(days=days))
    if overlay:
        reg["spike_overlay_research"] = overlay
    hit = etf_volume_spike(session=reg["data_date"])
    reg["spike_etfs"] = hit
    reg["spike_today"] = bool(hit)
    return reg


def compute_market_regime(codes=None, days=400, max_stocks=None, execution_stats=False):
    """Compute per-market watchlist basket regime + suggested exposure."""
    from scripts.scan import load_watchlist
    if codes is None:
        codes = load_watchlist()
        if max_stocks is not None:
            codes = codes[:max_stocks]
    groups = {"A股": {}, "港股": {}, "美股": {}}
    requested = {g: 0 for g in groups}
    for c in codes:
        c = c.strip()
        g = "A股" if c.endswith((".SH", ".SZ")) else "港股" if c.endswith(".HK") else "美股"
        requested[g] += 1
        try:
            df = fetch_stock_data(c, days=days)
            if df is None or len(df) < 120:
                print(f"  skip {c}: {0 if df is None else len(df)} rows (<120)",
                      file=sys.stderr)
                continue
            groups[g][c] = df.reset_index(drop=True)
        except Exception as e:
            print(f"  skip {c}: {str(e)[:40]}", file=sys.stderr)
    cst = timezone(timedelta(hours=8))
    result = {"generated": datetime.now(cst).strftime("%Y-%m-%d %H:%M"), "markets": {}}
    for g, dfs in groups.items():
        if len(dfs) < 3:
            continue
        reg = basket_regime(dfs)
        if reg:
            reg["expected"] = requested[g]
            if execution_stats:
                research = basket_execution_stats(dfs, spike_dates=())
                if research:
                    reg["execution_research"] = research
                if g == "A股":
                    overlay = basket_execution_stats(
                        dfs, spike_dates=etf_spike_dates(days=days)
                    )
                    if overlay:
                        reg["spike_overlay_research"] = overlay
            if g == "A股":
                hit = etf_volume_spike(session=reg["data_date"])
                reg["spike_etfs"] = hit
                reg["spike_today"] = bool(hit)
            elif g == "港股":
                try:
                    from src.data_providers.hkma_provider import fetch_liquidity
                    reg["liquidity"] = fetch_liquidity()
                except Exception as e:
                    print(f"  HKMA liquidity skipped: {type(e).__name__}: {str(e)[:60]}",
                          file=sys.stderr)
            result["markets"][g] = reg
    if execution_stats:
        etf_basket = etf_research_basket(days=days)
        if etf_basket:
            result["research_baskets"] = {"A股宽基ETF": etf_basket}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stocks", type=int, default=None,
                    help="optional cap; default uses the complete watchlist")
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--codes", type=str, default=None)
    ap.add_argument("--execution-stats", action="store_true",
                    help="add next-open/turnover-cost basket research metrics")
    args = ap.parse_args()

    codes = args.codes.split(",") if args.codes else None
    result = compute_market_regime(codes=codes, days=args.days, max_stocks=args.max_stocks,
                                   execution_stats=args.execution_stats)
    for g, reg in result["markets"].items():
        scaled = reg["suggested_exposure"] < reg["trend_exposure"]
        spike = reg.get("spike_today")
        print(f"{g}: {reg['regime']} (MA50 {reg.get('ma50')}, "
              f"gap {reg.get('gap50', 0):+.1%}) -> 建议仓位 {reg['suggested_exposure']:.0%} "
              + ("[ETF放量触发，仅提示不改仓位] " if spike else "")
              + f"[波动率 {reg.get('vol20') or 0:.0%}"
              + (f", 趋势仓位 {reg['trend_exposure']:.0%} 已按波动率下调" if scaled else "")
              + f", {reg['trend_strength']}/3 均线上方, "
              f"有效 {reg.get('contributing', reg['n'])}/{reg.get('expected', reg['n'])} 只, "
               f"数据 {reg.get('data_date', '-')}]")

    for name, reg in result.get("research_baskets", {}).items():
        print(f"{name}（研究）: {reg['regime']} -> 研究仓位 {reg['suggested_exposure']:.0%}, "
              f"数据 {reg.get('data_date', '-')}")
        research = reg.get("execution_research")
        if research:
            s = research["strategy"]
            print(f"  开盘执行回溯: {s['total_return']:+.1%}, Sharpe {s['sharpe']:.2f}, "
                  f"回撤 {s['max_drawdown']:.1%}, 超额 {research['excess_total_return']:+.1%}")
        overlay = reg.get("spike_overlay_research")
        if overlay:
            o = overlay["strategy"]
            print(f"  放量满仓覆盖对照（未采用）: {o['total_return']:+.1%}, "
                  f"Sharpe {o['sharpe']:.2f}, 回撤 {o['max_drawdown']:.1%}")

    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"written: {args.out}")
    else:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
