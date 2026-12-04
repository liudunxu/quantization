#!/usr/bin/env python3
"""Accuracy lab: per-stock vs pooled training across prediction horizons.

Metrics (aggregated over the universe, holdout window):
  acc      — 3-class accuracy (buy/hold/sell vs forward-return direction)
  prec_up  — precision of buy signals
  prec_dn  — precision of sell signals
  IC       — Spearman rank corr(model score, forward return)  [signal quality]

Usage:
    python scripts/accuracy_lab.py --max-stocks 12 --horizons 3,5,10
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.features import get_feature_combinator  # noqa: E402
from src.models.trainer import StockTradingModel  # noqa: E402
from src.utils import get_cache, get_config  # noqa: E402

TH = 0.01
HOLDOUT = 120
CFG = {"iterations": 300, "depth": 5, "learning_rate": 0.03, "n_estimators": 3}


def evaluate(model, df, horizon):
    ev = df.iloc[:-horizon]
    if len(ev) < 10:
        return None
    close = df["close"].values
    fwd = close[horizon:] / close[:-horizon] - 1
    actual = np.where(fwd > TH, 1, np.where(fwd < -TH, -1, 0))
    preds = model.predict_batch(ev)
    pa = np.array([p[0] for p in preds])
    scores = model.predict_scores(ev)
    acc = float((pa == actual).mean())
    up = pa == 1
    dn = pa == -1
    prec_up = float((actual[up] == 1).mean()) if up.any() else float("nan")
    prec_dn = float((actual[dn] == -1).mean()) if dn.any() else float("nan")
    ic = float(spearmanr(scores, fwd).correlation)
    return dict(n=len(ev), acc=acc, prec_up=prec_up, prec_dn=prec_dn, ic=ic)


def agg(rows):
    rows = [r for r in rows if r]
    if not rows:
        return None
    n = sum(r["n"] for r in rows)

    def w(k):
        return sum(r[k] * r["n"] for r in rows if not np.isnan(r[k])) / n

    return dict(acc=w("acc"), prec_up=w("prec_up"), prec_dn=w("prec_dn"),
                ic=sum(r["ic"] * r["n"] for r in rows) / n, n=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stocks", type=int, default=12)
    ap.add_argument("--horizons", type=str, default="3,5,10")
    ap.add_argument("--codes", type=str, default=None)
    args = ap.parse_args()

    from scripts.scan import load_watchlist
    codes = args.codes.split(",") if args.codes else load_watchlist()[: args.max_stocks]
    cfg = get_config()
    comb = get_feature_combinator(get_cache(cfg.get("data.cache_dir", "cache")))

    dfs = {}
    for c in codes:
        c = c.strip()
        try:
            df = comb.get_combined_features(c, days=500)
            if len(df) >= 250:
                dfs[c] = df.reset_index(drop=True)
        except Exception as e:
            print(f"  skip {c}: {str(e)[:50]}")
    print(f"Universe: {len(dfs)} stocks")
    horizons = [int(h) for h in args.horizons.split(",")]

    # split each stock: train before holdout (purge horizon handled in train)
    def split(df, h):
        all_d = pd.to_datetime(df["date"])
        start = all_d.iloc[-HOLDOUT]
        tr = df[all_d < start].iloc[:-h]
        te = df[all_d >= start]
        return tr, te

    print(f"\n{'horizon':<8}{'mode':<10}{'acc':>8}{'prec_up':>9}{'prec_dn':>9}{'IC':>8}{'n':>7}")
    for h in horizons:
        splits = {c: split(df, h) for c, df in dfs.items()}
        # per-stock
        per = []
        for c, (tr, te) in splits.items():
            if len(tr) < 60:
                continue
            try:
                m = StockTradingModel(CFG)
                m.train(tr, forward_days=h, threshold=TH)
                per.append(evaluate(m, te, h))
            except Exception:
                pass
        a = agg(per)
        if a:
            print(f"{h:<8}{'per-stock':<10}{a['acc']:>8.3f}{a['prec_up']:>9.3f}"
                  f"{a['prec_dn']:>9.3f}{a['ic']:>8.3f}{a['n']:>7}")
        # pooled
        train_dfs = {c: tr for c, (tr, te) in splits.items()}
        try:
            pm = StockTradingModel(CFG)
            pm.train_pooled(train_dfs, forward_days=h, threshold=TH)
            pooled = [evaluate(pm, te, h) for c, (tr, te) in splits.items()]
            a = agg(pooled)
            if a:
                print(f"{h:<8}{'POOLED':<10}{a['acc']:>8.3f}{a['prec_up']:>9.3f}"
                      f"{a['prec_dn']:>9.3f}{a['ic']:>8.3f}{a['n']:>7}")
        except Exception as e:
            print(f"{h:<8}POOLED failed: {str(e)[:60]}")


if __name__ == "__main__":
    main()
