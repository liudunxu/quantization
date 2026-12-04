#!/usr/bin/env python3
"""Single-stock direction prediction evaluation (the core user goal).

For each horizon, per stock: train / calibration / test split (purged).
Pool across stocks to measure:
  - directional accuracy (up/down among meaningful moves, vs always-up base)
  - probability calibration (isotonic on a held-out calibration split):
    Brier score raw vs calibrated + reliability bins
  - IC (score vs forward return)

Usage:
    python scripts/direction_eval.py --max-stocks 25 --horizons 5,10,20
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

from src.features import get_feature_combinator  # noqa: E402
from src.models.trainer import StockTradingModel  # noqa: E402
from src.utils import get_cache, get_config  # noqa: E402

TH = 0.01
CFG = {"iterations": 300, "depth": 5, "learning_rate": 0.03, "n_estimators": 3}


def fwd(df, h):
    ev = df.iloc[:-h]
    c = df["close"].values
    return ev, c[h:] / c[:-h] - 1


def probs_to_p(probs):
    sell, buy = probs[:, 0], probs[:, 2]
    denom = buy + sell + 1e-9
    return buy / denom, buy - sell  # conditional up-prob, direction score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stocks", type=int, default=25)
    ap.add_argument("--horizons", type=str, default="5,10,20")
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
            df = comb.get_combined_features(c, days=600)
            if len(df) >= 300:
                dfs[c] = df.reset_index(drop=True)
        except Exception as e:
            print(f"  skip {c}: {str(e)[:40]}")
    print(f"Universe: {len(dfs)} stocks")

    for h in [int(x) for x in args.horizons.split(",")]:
        val_p, val_y = [], []
        test_p, test_y, test_score, test_fwd = [], [], [], []
        trend_pred = {L: [] for L in (20, 50, 100, 200)}
        trend_actual = []
        for c, df in dfs.items():
            n = len(df)
            tr_end, va_end = int(n * 0.6), int(n * 0.75)
            train = df.iloc[: tr_end - h]
            val = df.iloc[tr_end:va_end]
            test = df.iloc[va_end:]
            if len(train) < 80 or len(val) < h + 10 or len(test) < h + 10:
                continue
            # trend baselines: stock close vs its own MA(L) -> direction
            close = df["close"]
            ev_t, ft = fwd(test, h)
            mt = np.abs(ft) > TH
            test_idx = np.arange(va_end, va_end + len(ev_t))
            for L in trend_pred:
                ma = close.rolling(L).mean()
                sig = np.sign(close - ma).iloc[test_idx].values
                trend_pred[L].extend(sig[mt])
            trend_actual.extend(np.sign(ft[mt]))
            try:
                m = StockTradingModel(CFG)
                m.train(train, forward_days=h, threshold=TH)
                ev_v, fv = fwd(val, h)
                pv, sv = probs_to_p(m.predict_proba_batch(ev_v))
                pt, st = probs_to_p(m.predict_proba_batch(ev_t))
                mv = np.abs(fv) > TH
                val_p.extend(pv[mv])
                val_y.extend((fv[mv] > 0).astype(int))
                test_p.extend(pt[mt])
                test_y.extend((ft[mt] > 0).astype(int))
                test_score.extend(st[mt])
                test_fwd.extend(ft[mt])
            except Exception:
                continue

        if len(test_y) < 50:
            print(f"\nh={h}: not enough test data")
            continue
        val_p, val_y = np.array(val_p), np.array(val_y)
        test_p, test_y = np.array(test_p), np.array(test_y)
        test_score, test_fwd = np.array(test_score), np.array(test_fwd)

        # directional accuracy
        pred_dir = np.sign(test_score)
        actual_dir = np.sign(test_fwd)
        acc = float((pred_dir == actual_dir).mean())
        base_up = float(test_y.mean())
        base = max(base_up, 1 - base_up)
        ic = float(spearmanr(test_score, test_fwd).correlation)

        # calibration (isotonic fit on calibration split)
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        cal.fit(val_p, val_y)
        cal_p = cal.predict(test_p)
        brier_raw = float(np.mean((test_p - test_y) ** 2))
        brier_cal = float(np.mean((cal_p - test_y) ** 2))

        print(f"\n=== horizon {h}d (n={len(test_y)} directional moves) ===")
        print(f"  direction accuracy: {acc:.3f}  (always-majority baseline {base:.3f})")
        print(f"  IC: {ic:+.3f}")
        print(f"  Brier: raw={brier_raw:.3f} calibrated={brier_cal:.3f} "
              f"({'better' if brier_cal < brier_raw else 'worse'})")
        print("  reliability (calibrated p -> actual up freq):")
        bins = np.linspace(0, 1, 6)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (cal_p >= lo) & (cal_p < hi)
            if mask.sum() >= 5:
                print(f"    p[{lo:.1f},{hi:.1f}): pred={cal_p[mask].mean():.2f} "
                      f"actual={test_y[mask].mean():.2f} n={mask.sum()}")
        # trend baselines (single-stock time-series momentum)
        ta = np.array(trend_actual)
        print("  trend baselines (close vs own MA, direction accuracy):")
        for L in (20, 50, 100, 200):
            tp = np.array(trend_pred[L])
            if len(tp) == len(ta) and len(ta) > 0:
                print(f"    MA{L:<3}: {(tp == ta).mean():.3f}  (n={len(ta)})")


if __name__ == "__main__":
    main()
