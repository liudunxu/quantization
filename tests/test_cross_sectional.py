"""Regression tests for the cross-sectional portfolio strategy."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backtest.cross_sectional import cross_sectional_backtest


class ConstModel:
    """Fake model returning a constant cross-sectional score."""

    def __init__(self, score):
        self.score = score

    def predict_scores(self, df):
        return np.full(len(df), self.score)


class TestCrossSectional(unittest.TestCase):
    def _universe(self):
        dates = pd.bdate_range("2024-01-01", periods=60)
        a = pd.DataFrame({
            "date": dates,
            "close": np.linspace(10, 12, 60),
            "open": np.linspace(10, 12, 60),
        })
        # B suspended on days 20-29 (no bars), price flat 20 otherwise
        b_dates = dates.delete(range(20, 30))
        b = pd.DataFrame({
            "date": b_dates,
            "close": np.full(len(b_dates), 20.0),
            "open": np.full(len(b_dates), 20.0),
        })
        return dates, {"A.SZ": a, "B.SZ": b}

    def test_suspension_does_not_crash_equity(self):
        dates, dfs = self._universe()
        # B always outranks A -> held throughout, including its suspension
        models = {"A.SZ": ConstModel(0.1), "B.SZ": ConstModel(0.9)}
        res = cross_sectional_backtest(dfs, models, dates[10], top_n=1, rebalance=5)
        # Forward-filled valuation must keep equity stable during the gap;
        # the old bug valued the holding at 0 -> ~100% drawdown.
        self.assertLess(res.max_drawdown, 0.2)
        self.assertGreater(res.equity_curve.min(), 50000)

    def test_selects_top_n_only(self):
        dates, dfs = self._universe()
        models = {"A.SZ": ConstModel(0.9), "B.SZ": ConstModel(0.1)}
        res = cross_sectional_backtest(dfs, models, dates[10], top_n=1, rebalance=5)
        # Only A should ever be held
        held = set()
        for h in res.holdings_history:
            held.update(h["holdings"])
        self.assertEqual(held, {"A.SZ"})

    def test_min_score_filters_to_cash(self):
        dates, dfs = self._universe()
        models = {"A.SZ": ConstModel(-0.5), "B.SZ": ConstModel(-0.2)}
        res = cross_sectional_backtest(dfs, models, dates[10], top_n=1,
                                       rebalance=5, min_score=0.0)
        # All scores below 0 -> stay in cash, ~0 return
        self.assertAlmostEqual(res.total_return, 0.0, places=6)

    def test_bear_overlay_goes_to_cash(self):
        dates, dfs = self._universe()
        # Scores positive (eligible) but below the bear threshold -> cash
        models = {"A.SZ": ConstModel(0.1), "B.SZ": ConstModel(0.1)}
        res = cross_sectional_backtest(dfs, models, dates[10], top_n=1,
                                       rebalance=5, bear_cash=True,
                                       bear_threshold=0.5)
        self.assertAlmostEqual(res.total_return, 0.0, places=6)
        self.assertTrue(all(h["holdings"] == [] for h in res.holdings_history))

    def test_rank_buffer_keeps_holdings(self):
        dates, dfs = self._universe()
        models = {"A.SZ": ConstModel(0.9), "B.SZ": ConstModel(0.8)}
        res = cross_sectional_backtest(dfs, models, dates[10], top_n=1,
                                       rebalance=5, rank_buffer=1)
        # A always rank 0 -> held; never more than top_n names
        self.assertTrue(all(len(h["holdings"]) <= 1 for h in res.holdings_history))
        self.assertGreater(res.total_return, 0.0)  # A rises 10->12


if __name__ == "__main__":
    unittest.main()
