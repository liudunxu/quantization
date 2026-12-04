#!/usr/bin/env python3
"""Feature predictive-power diagnostic (factor IC).

For each feature, compute the cross-sectional Spearman IC vs forward
return, averaged over dates (the standard quant factor IC), plus ICIR
(mean/std). Tests multiple horizons and absolute vs market-relative
targets. Tells us empirically WHICH features carry signal — before any
model overfitting.

Usage:
    python scripts/feature_ic.py --max-stocks 30 --horizons 5,10,20
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.features import get_feature_combinator  # noqa: E402
from src.utils import get_cache, get_config  # noqa: E402

DROP = {"date", "stock_code", "sector", "industry",
        "close", "open", "high", "low", "volume"}


def build_panels(dfs):
    """feature -> DataFrame(date x stock). Also close panel."""
    dates = sorted(set().union(*[set(pd.to_datetime(d["date"])) for d in dfs.values()]))
    dates = pd.DatetimeIndex(dates)
    close = pd.DataFrame(index=dates)
    for c, df in dfs.items():
        s = df.set_index(pd.to_datetime(df["date"]))["close"]
        close[c] = s[~s.index.duplicated(keep="last")]
    close = close.reindex(dates)
    return dates, close


def feature_panel(dfs, dates, feat):
    p = pd.DataFrame(index=dates)
    for c, df in dfs.items():
        if feat not in df.columns:
            continue
        s = df.set_index(pd.to_datetime(df["date"]))[feat]
        p[c] = s[~s.index.duplicated(keep="last")]
    return p.reindex(dates)


def ic_series(feat_panel, ret_panel):
    """Per-date cross-sectional Spearman IC (rank correlation across stocks)."""
    fr = feat_panel.rank(axis=1)
    rr = ret_panel.rank(axis=1)
    # pearson of cross-sectional ranks, per date
    fm = fr.sub(fr.mean(axis=1), axis=0)
    rm = rr.sub(rr.mean(axis=1), axis=0)
    num = (fm * rm).sum(axis=1)
    den = np.sqrt((fm ** 2).sum(axis=1) * (rm ** 2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    # need at least 5 stocks with data that date
    valid = (feat_panel.notna() & ret_panel.notna()).sum(axis=1) >= 5
    return ic[valid].dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stocks", type=int, default=30)
    ap.add_argument("--horizons", type=str, default="5,10,20")
    ap.add_argument("--codes", type=str, default=None)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    from scripts.scan import load_watchlist
    codes = args.codes.split(",") if args.codes else load_watchlist()[: args.max_stocks]
    cfg = get_config()
    comb = get_feature_combinator(get_cache(cfg.get("data.cache_dir", "cache")))

    # group by market (IC computed within market to avoid FX/calendar mixing)
    groups = {"A股": {}, "港股": {}, "美股": {}}
    for c in codes:
        c = c.strip()
        try:
            df = comb.get_combined_features(c, days=500)
            if len(df) >= 200:
                g = "A股" if c.endswith((".SH", ".SZ")) else "港股" if c.endswith(".HK") else "美股"
                groups[g][c] = df.reset_index(drop=True)
        except Exception as e:
            print(f"  skip {c}: {str(e)[:40]}")

    horizons = [int(h) for h in args.horizons.split(",")]
    for gname, dfs in groups.items():
        if len(dfs) < 6:
            continue
        print(f"\n===== {gname} ({len(dfs)} stocks) =====")
        dates, close = build_panels(dfs)
        # use last 250 dates for IC stability
        dates = dates[-250:]
        close = close.reindex(dates)
        feats = sorted(set().union(*[set(d.columns) for d in dfs.values()]) - DROP)
        # numeric features only
        sample = next(iter(dfs.values()))
        feats = [f for f in feats if f in sample.columns
                 and pd.api.types.is_numeric_dtype(sample[f])]

        for h in horizons:
            fwd = close.shift(-h) / close - 1
            # market-relative target: subtract cross-sectional median per date
            rel = fwd.sub(fwd.median(axis=1), axis=0)
            for tname, ret in (("absolute", fwd), ("relative", rel)):
                rows = []
                for f in feats:
                    fp = feature_panel(dfs, dates, f)
                    ic = ic_series(fp, ret.reindex(dates))
                    if len(ic) < 20:
                        continue
                    mean = ic.mean()
                    ir = mean / ic.std() if ic.std() > 0 else 0
                    rows.append((f, mean, ir, len(ic)))
                rows.sort(key=lambda x: abs(x[2]), reverse=True)
                print(f"\n  h={h} target={tname}  top {args.top} by |ICIR|:")
                print(f"    {'feature':<28}{'IC':>8}{'ICIR':>8}{'n':>6}")
                for f, mean, ir, n in rows[: args.top]:
                    print(f"    {f:<28}{mean:>8.3f}{ir:>8.2f}{n:>6}")


if __name__ == "__main__":
    main()
