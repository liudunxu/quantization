#!/usr/bin/env python3
"""Daily market-regime signal: equal-weight basket trend -> suggested exposure.

The validated edge (equal-weight basket held passively, de-risked when the
basket trend is down: Sharpe 1.05->1.40, drawdown -45%->-18%, A-shares 701d).

Primary signal: basket close vs MA50 (validated). MA100/200 shown as context.
Suggested exposure: ramp on the MA50 gap, in 25% steps (+3% -> 100%, 0 -> 50%,
-3% -> 0%) — beat the 0/100 rule on Sharpe, drawdown and turnover — then scaled
down when the basket's 20-day realized volatility exceeds 15% (no leverage).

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


def basket_regime(dfs):
    dates = sorted(set().union(*[set(pd.to_datetime(d["date"])) for d in dfs.values()]))
    dates = pd.DatetimeIndex(dates)
    close = pd.DataFrame(index=dates)
    for c, df in dfs.items():
        s = df.set_index(pd.to_datetime(df["date"]))["close"]
        close[c] = s[~s.index.duplicated(keep="last")]
    raw = close.reindex(dates)
    close = raw.ffill()
    # A trailing date where most stocks have no bar (one provider lags a session)
    # mixes stale closes with a few live ones — cut back to the last real session.
    ok = raw.notna().sum(axis=1) * 2 >= len(dfs)
    if ok.any():
        close = close.loc[: ok[ok].index[-1]]
    # Normalize each stock at its OWN first valid close. Dividing by the
    # union's first row NaNs out every stock whose history starts later, and
    # mean(axis=1) then silently drops it — the "basket" would reflect only
    # the 1-2 stocks with the longest history and flip with the data source.
    base = close.apply(lambda s: s.loc[s.first_valid_index()])
    norm = close.div(base, axis=1)
    basket = norm.mean(axis=1).dropna()
    if len(basket) < 60:
        return None
    last = basket.iloc[-1]
    out = {
        "n": len(dfs),
        "contributing": int(norm.iloc[-1].notna().sum()),
        "data_date": close.index[-1].strftime("%Y-%m-%d"),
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


ETF_VOLUME = ("510300.SH", "510500.SH", "159915.SZ")


def etf_volume_spike(days=120, threshold=2.0, session=None):
    """Major equity ETFs trading >2x their 20-day average volume (A-share tilt).

    Measured: on such days the next session rises ~61% of the time and holding
    the basket on spike days only beats both buy&hold and the trend rule
    (docs §8). Returns the triggering codes; empty list on any fetch failure.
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


def compute_market_regime(codes=None, days=400, max_stocks=None):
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
            if g == "A股":
                hit = etf_volume_spike(session=reg["data_date"])
                reg["spike_etfs"] = hit
                reg["spike_today"] = bool(hit)
                if hit:  # volume spike overrides the trend call to full exposure
                    reg["suggested_exposure"] = 1.0
            result["markets"][g] = reg
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stocks", type=int, default=None,
                    help="optional cap; default uses the complete watchlist")
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--codes", type=str, default=None)
    args = ap.parse_args()

    codes = args.codes.split(",") if args.codes else None
    result = compute_market_regime(codes=codes, days=args.days, max_stocks=args.max_stocks)
    for g, reg in result["markets"].items():
        scaled = reg["suggested_exposure"] < reg["trend_exposure"]
        spike = reg.get("spike_today")
        print(f"{g}: {reg['regime']} (MA50 {reg.get('ma50')}, "
              f"gap {reg.get('gap50', 0):+.1%}) -> 建议仓位 {reg['suggested_exposure']:.0%} "
              + ("[ETF放量日，覆盖为满仓] " if spike else "")
              + f"[波动率 {reg.get('vol20') or 0:.0%}"
              + (f", 趋势仓位 {reg['trend_exposure']:.0%} 已按波动率下调" if scaled else "")
              + f", {reg['trend_strength']}/3 均线上方, "
              f"有效 {reg.get('contributing', reg['n'])}/{reg.get('expected', reg['n'])} 只, "
               f"数据 {reg.get('data_date', '-')}]")

    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"written: {args.out}")
    else:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
