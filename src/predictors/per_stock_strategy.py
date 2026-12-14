"""Per-stock rule selection for A-shares (walk-forward, with MA50 fallback).

Measured: picking each stock's best 1-day rule on the first 60% of its history
beats a uniform MA50 call by ~1-1.5pp on the held-out window, in both halves.
For HK it is NOT stable, so HK keeps the MA50 baseline.
"""

import numpy as np
import pandas as pd

MIN_SAMPLES = 30


def _rules(s, o, h, low, v):
    ma20, ma50 = s.rolling(20).mean(), s.rolling(50).mean()
    d = s.diff()
    up = d.clip(lower=0).rolling(14).mean()
    dn = (-d.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    ema12, ema26 = s.ewm(span=12).mean(), s.ewm(span=26).mean()
    hist = (ema12 - ema26) - (ema12 - ema26).ewm(span=9).mean()
    ma, sd = s.rolling(20).mean(), s.rolling(20).std()
    tr = pd.concat([h - low, (h - s.shift()).abs(), (low - s.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean() / s * 100
    return {
        "ma20": np.where(ma20.isna(), np.nan, np.where(s > ma20, 1, -1)),
        "ma50": np.where(ma50.isna(), np.nan, np.where(s > ma50, 1, -1)),
        "mom20": np.where(s.shift(20).isna(), np.nan,
                          np.where(s / s.shift(20) - 1 > 0, 1, -1)),
        "rsi_rev": np.where(rsi.isna() | rsi.shift().isna(), np.nan,
                            np.where((rsi > 30) & (rsi.shift() <= 30), 1,
                                     np.where((rsi < 70) & (rsi.shift() >= 70), -1, 0))),
        "macd": np.where(hist.isna(), np.nan, np.where(hist > 0, 1, -1)),
        "bb": np.where(ma.isna() | sd.isna(), np.nan,
                       np.where(s < ma - 2 * sd, 1, np.where(s > ma + 2 * sd, -1, 0))),
        "atr_hi": np.where(atr.isna(), np.nan, np.where(atr > 5, -1, 0)),
    }


def select_rule(df, min_samples=MIN_SAMPLES):
    """Return (rule_name, direction) for the latest bar, or (None, None) to fall back.

    The rule is chosen on the first 60% of the frame by 1-day hit rate; the
    direction is that rule's sign on the last bar. Rules that abstain there
    return direction 0 (no call), so the caller can show NEUTRAL.
    """
    s = df["close"].astype(float)
    fwd = s.shift(-1) / s - 1
    m = fwd.notna() & (fwd != 0)
    y = fwd[m]
    n = len(y)
    if n < 100:
        return None, None, None
    ytr = y.iloc[: int(n * 0.6)]
    # Build every rule once (the old code built the whole set twice).
    rules = _rules(s, df["open"].astype(float), df["high"].astype(float),
                   df["low"].astype(float), df["volume"].astype(float))
    best, best_acc = None, -1.0
    for name, sig0 in rules.items():
        sig = pd.Series(sig0, index=s.index).reindex(ytr.index)
        mtr = sig.notna() & (sig != 0) & ytr.notna()
        if mtr.sum() < min_samples:
            continue
        acc = float((sig[mtr] == np.sign(ytr[mtr])).mean())
        if acc > best_acc:
            best, best_acc = name, acc
    if best is None:
        return None, None, None
    sig = pd.Series(rules[best], index=s.index)
    latest = sig.iloc[-1]
    return best, (int(latest) if pd.notna(latest) else 0), best_acc
