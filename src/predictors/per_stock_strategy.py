"""Research-only per-stock rule selection and walk-forward evaluation.

An earlier small study suggested best-of-seven selection beat fixed MA50 by
~1-1.5pp. A full prefix walk-forward on the current A-share watchlist
(2026-12-15) contradicted that: 50.81% selected vs 50.91% fixed MA50, with lower
signed return. Production therefore uses fixed MA50; this module remains only
for research and regression checks.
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


def walk_forward_records(df, min_samples=100):
    """Yield out-of-sample direction records using only each day's prefix.

    This evaluates the exact production hybrid: selected rule, MA50 fallback
    when no rule can be selected, and abstention when the selected rule is flat.
    """
    close = df["close"].astype(float)
    ma50 = close.rolling(50).mean()
    code = str(df["stock_code"].iloc[0]) if "stock_code" in df else ""
    for i in range(min_samples, len(df) - 1):
        if pd.isna(ma50.iloc[i]) or close.iloc[i] == 0:
            continue
        ret = float(close.iloc[i + 1] / close.iloc[i] - 1)
        if not np.isfinite(ret) or ret == 0:
            continue
        rule, direction, _ = select_rule(df.iloc[:i + 1])
        ma50_direction = 1 if close.iloc[i] > ma50.iloc[i] else -1
        if direction is None:
            rule, direction = "fallback_ma50", ma50_direction
        yield {
            "date": pd.Timestamp(df["date"].iloc[i]).strftime("%Y-%m-%d") if "date" in df else str(i),
            "code": code,
            "rule": rule or "ma50",
            "return": ret,
            "direction": direction,
            "ma50_direction": ma50_direction,
        }


def compare_walk_forward(records):
    """Compare the exact hybrid with fixed MA50 and constant-direction baselines."""
    rows = list(records)
    abstain = sum(r["direction"] == 0 for r in rows)
    rows = [r for r in rows if r["direction"] != 0]
    if not rows:
        return None

    def summarize(key):
        n = len(rows)
        hits = sum((r["return"] > 0) == (r[key] > 0) for r in rows)
        up = sum(r["return"] > 0 for r in rows)
        down = n - up
        best = max(up / n, down / n)
        hit_rate = hits / n
        return {
            "n": n,
            "hit_rate": round(hit_rate, 4),
            "best_baseline": round(best, 4),
            "edge_vs_best_baseline": round(hit_rate - best, 4),
            "mean_signed_return": round(
                sum(r["return"] if r[key] > 0 else -r["return"] for r in rows) / n, 6
            ),
        }

    selected = summarize("direction")
    fixed = summarize("ma50_direction")
    return {
        "selected": selected,
        "fixed_ma50": fixed,
        "edge_vs_ma50": round(selected["hit_rate"] - fixed["hit_rate"], 4),
        "abstain": abstain,
        "rules": {name: sum(r["rule"] == name for r in rows)
                  for name in sorted({r["rule"] for r in rows})},
    }
