"""Cross-sectional portfolio strategy.

Instead of trading each stock independently with a weak per-stock edge,
RANK the whole universe each rebalance and hold only the top N names
equal-weighted. Selection concentrates capital in the strongest signals.

Honest execution: scores use day-t close; rebalance trades fill at day
t+1 OPEN with adverse slippage, commission and (A-share) sell stamp duty.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..models.trainer import StockTradingModel

logger = logging.getLogger(__name__)


@dataclass
class XSResult:
    total_return: float
    annual_return: float
    sharpe: float
    max_drawdown: float
    turnover: float  # avg fraction of portfolio traded per rebalance
    n_rebalances: int
    equity_curve: pd.Series = field(default_factory=pd.Series)
    benchmark_return: float = 0.0
    holdings_history: List[Dict] = field(default_factory=list)


def train_universe_models(
    feature_dfs: Dict[str, pd.DataFrame],
    test_start_date: pd.Timestamp,
    forward_days: int = 5,
    threshold: float = 0.01,
    model_config: Optional[dict] = None,
) -> Dict[str, StockTradingModel]:
    """Train one model per stock on rows dated before test_start_date.

    Per-stock (not pooled) avoids label shift leaking across stock
    boundaries; scores (buy_prob - sell_prob) are comparable for ranking
    because every model uses the same label definition and features.
    The last forward_days pre-test rows are purged (their labels peek
    into the test window).
    """
    models = {}
    for code, df in feature_dfs.items():
        d = pd.to_datetime(df["date"])
        train = df[d < test_start_date].iloc[:-forward_days]
        if len(train) < 60:
            continue
        try:
            m = StockTradingModel(model_config)
            m.train(train, forward_days=forward_days, threshold=threshold)
            models[code] = m
        except Exception as e:
            logger.warning(f"[XS] train failed for {code}: {e}")
    return models


def _score_maps(feature_dfs, models) -> Dict[str, pd.Series]:
    """date -> continuous score, per stock (batch, computed once)."""
    out = {}
    for code, m in models.items():
        df = feature_dfs[code]
        try:
            scores = m.predict_scores(df)
            s = pd.Series(scores, index=pd.to_datetime(df["date"]).values)
            out[code] = s[~s.index.duplicated(keep="last")]
        except Exception as e:
            logger.warning(f"[XS] score failed for {code}: {e}")
    return out


def cross_sectional_backtest(
    feature_dfs: Dict[str, pd.DataFrame],
    models: Dict[str, StockTradingModel],
    test_start_date: pd.Timestamp,
    top_n: int = 5,
    rebalance: int = 5,
    min_score: float = 0.0,
    rank_buffer: int = 0,
    bear_cash: bool = False,
    bear_threshold: float = -0.02,
    initial_cash: float = 100000,
    commission: float = 0.001,
    slippage: float = 0.001,
    sell_tax_a_share: float = 0.0005,
) -> XSResult:
    score_maps = _score_maps(feature_dfs, models)
    if not score_maps:
        raise ValueError("no scored stocks")

    # Common trading calendar = union of dates within the test window
    dates = sorted(set().union(*[
        set(pd.to_datetime(df["date"])[pd.to_datetime(df["date"]) >= test_start_date])
        for df in feature_dfs.values()
    ]))
    dates = pd.DatetimeIndex(dates)
    if len(dates) < rebalance + 2:
        raise ValueError("test window too short")

    close = {c: pd.Series(df["close"].values, index=pd.to_datetime(df["date"]).values)
             for c, df in feature_dfs.items()}
    open_ = {c: pd.Series(df["open"].values, index=pd.to_datetime(df["date"]).values)
             for c, df in feature_dfs.items()}
    for c in close:
        close[c] = close[c][~close[c].index.duplicated(keep="last")]
        open_[c] = open_[c][~open_[c].index.duplicated(keep="last")]
    # Valuation prices forward-filled over the calendar (suspensions/holidays
    # must NOT value a holding at 0). Execution only on actual trading bars.
    close_ff = {c: close[c].reindex(dates).ffill() for c in close}

    def val(c, d):
        s = close_ff.get(c)
        if s is None or d not in s.index or pd.isna(s.loc[d]):
            return 0.0
        return float(s.loc[d])

    def exec_px(c, d):
        """Open price if the stock actually traded on d, else None (skip)."""
        s = open_.get(c)
        if s is None or d not in s.index or pd.isna(s.loc[d]):
            return None
        return float(s.loc[d])

    cash = initial_cash
    holdings: Dict[str, float] = {}  # code -> shares
    equity = []
    peak = initial_cash
    max_dd = 0.0
    turnover_sum = 0.0
    n_reb = 0
    holdings_history = []
    pending_target: Optional[List[str]] = None

    for i, d in enumerate(dates):
        # 1) Execute pending rebalance at today's OPEN (only traded bars)
        if pending_target is not None:
            target = pending_target
            pending_target = None
            equity_now = cash + sum(sh * val(c, d) for c, sh in holdings.items())
            per_name = equity_now / max(1, len(target)) if target else 0
            traded_value = 0.0
            # sell holdings not in target (only if traded today)
            for c in list(holdings):
                if c not in target:
                    op = exec_px(c, d)
                    if op is None:
                        continue  # can't sell on a non-trading day; keep
                    p = op * (1 - slippage)
                    sh = holdings.pop(c)
                    proceeds = sh * p
                    tax = proceeds * sell_tax_a_share if c.endswith((".SH", ".SZ")) else 0.0
                    comm = proceeds * commission
                    cash += proceeds - comm - tax
                    traded_value += proceeds
            # buy / resize target names
            for c in target:
                op = exec_px(c, d)
                if op is None:
                    continue
                p = op * (1 + slippage)
                if p <= 0:
                    continue
                # Reserve commission so cost + comm fits the allocation
                want_sh = per_name / (p * (1 + commission))
                cur_sh = holdings.get(c, 0.0)
                delta = want_sh - cur_sh
                if delta > 0:
                    cost = delta * p
                    comm = cost * commission
                    if cost + comm <= cash:
                        cash -= cost + comm
                        holdings[c] = cur_sh + delta
                        traded_value += cost
                elif delta < 0:
                    sh = -delta
                    proceeds = sh * p
                    tax = proceeds * sell_tax_a_share if c.endswith((".SH", ".SZ")) else 0.0
                    comm = proceeds * commission
                    cash += proceeds - comm - tax
                    holdings[c] = cur_sh - sh
                    traded_value += proceeds
            turnover_sum += traded_value / max(equity_now, 1)
            n_reb += 1
            holdings_history.append({"date": str(d.date()), "holdings": list(target)})

        # 2) Mark equity at close (forward-filled valuation)
        eq = cash + sum(sh * val(c, d) for c, sh in holdings.items())
        equity.append(eq)
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak)

        # 3) At rebalance days, compute next target from today's scores
        if i % rebalance == 0 and i + 1 < len(dates):
            scores = {}
            for c, s in score_maps.items():
                if d in s.index and not pd.isna(s.loc[d]):
                    scores[c] = float(s.loc[d])
            ranked = sorted(scores, key=scores.get, reverse=True)
            eligible = [c for c in ranked if scores[c] > min_score]

            go_cash = False
            if bear_cash and scores:
                median_score = float(np.median(list(scores.values())))
                go_cash = median_score < bear_threshold

            if go_cash:
                pending_target = []
            else:
                # Rank hysteresis: keep current holdings still inside
                # top_n + rank_buffer to avoid churning on noisy ranks.
                rank_of = {c: k for k, c in enumerate(ranked)}
                keep = [c for c in holdings
                        if c in rank_of and rank_of[c] < top_n + rank_buffer
                        and scores.get(c, -1) > min_score][:top_n]
                fill = [c for c in eligible if c not in keep]
                pending_target = (keep + fill)[:top_n]

    eq_series = pd.Series(equity, index=dates)
    rets = eq_series.pct_change().dropna()
    total = eq_series.iloc[-1] / initial_cash - 1
    n_days = len(dates)
    annual = (1 + total) ** (252 / max(n_days, 1)) - 1
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0

    # Benchmark: equal-weight buy & hold = average of each stock's
    # price normalized to its first test-window close (return-preserving).
    norm = {}
    for c in score_maps:
        if c not in close_ff:
            continue
        s = close_ff[c]
        first = s.dropna().iloc[0] if s.notna().any() else np.nan
        if first and first > 0:
            norm[c] = s / first
    bench = []
    for d in dates:
        vals = [float(norm[c].loc[d]) for c in norm
                if d in norm[c].index and not pd.isna(norm[c].loc[d])]
        bench.append(np.mean(vals) if vals else np.nan)
    bench = pd.Series(bench, index=dates).ffill()
    bench_ret = bench.iloc[-1] / bench.iloc[0] - 1 if bench.iloc[0] else 0.0

    return XSResult(
        total_return=total, annual_return=annual, sharpe=float(sharpe),
        max_drawdown=max_dd, turnover=turnover_sum / max(n_reb, 1),
        n_rebalances=n_reb, equity_curve=eq_series,
        benchmark_return=float(bench_ret), holdings_history=holdings_history,
    )
