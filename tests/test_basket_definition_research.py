"""Alternative basket definitions must be measured with the published rule."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.basket_definition_research import (
    A_ETFS,
    A_INDICES,
    drift_basket,
    equal_weight_basket,
    equity_only,
    rebalanced_basket,
    regime_from_series,
)
from scripts.market_regime import (
    _basket_prices,
    basket_execution_stats,
    basket_regime,
    execution_stats_from_series,
    exposure_from_gap,
)


def _bars(rows):
    """rows: list of (date, close_a, close_b); open mirrors close."""
    return {
        "A": pd.DataFrame({"date": [r[0] for r in rows], "close": [r[1] for r in rows],
                           "open": [r[1] for r in rows]}),
        "B": pd.DataFrame({"date": [r[0] for r in rows], "close": [r[2] for r in rows],
                           "open": [r[2] for r in rows]}),
    }


class TestBasketDefinitions(unittest.TestCase):
    def test_drift_weights_winners_while_equal_weight_does_not(self):
        # A: +10% on day 1, flat, +10% on day 3. B: flat.
        dates = pd.bdate_range("2026-01-01", periods=4)
        dfs = _bars(list(zip(dates, [100.0, 110.0, 110.0, 121.0], [100.0] * 4)))
        drift = drift_basket(dfs)
        ew = equal_weight_basket(dfs)
        # equal weight keeps half the money in A: +5% on each of A's up days
        self.assertAlmostEqual(ew.iloc[1], 1.05, places=9)
        self.assertAlmostEqual(ew.iloc[3] / ew.iloc[2] - 1, 0.05, places=9)
        # drift lets A's weight grow, so the same +10% moves the basket more
        self.assertGreater(drift.iloc[3] / drift.iloc[2] - 1, 0.05)
        self.assertAlmostEqual(drift.iloc[-1], (1.21 + 1.0) / 2, places=9)

    def test_rebalanced_basket_is_invested_from_the_first_session(self):
        dates = pd.bdate_range("2026-01-01", periods=6)
        dfs = _bars(list(zip(dates, [100.0, 110.0, 110.0, 121.0, 121.0, 121.0],
                             [100.0] * 6)))
        gross, costed, turn = rebalanced_basket(dfs, period=2, cost=0.002)
        self.assertGreater(gross.iloc[1], 1.0)          # no flat, uninvested prefix
        self.assertEqual(turn.iloc[0], 0.0)             # no entry cost
        self.assertGreater(turn.iloc[2], 0.0)           # rebalance charged
        self.assertLess(costed.iloc[-1], gross.iloc[-1])

    def test_equity_only_drops_indices_and_etfs(self):
        dfs = {c: pd.DataFrame({"date": pd.bdate_range("2026-01-01", periods=3),
                                "close": [1.0, 2.0, 3.0]})
               for c in ("600036.SH", A_INDICES[0], A_ETFS[0])}
        self.assertEqual(list(equity_only(dfs)), ["600036.SH"])

    def test_regime_from_series_matches_the_published_basket_regime(self):
        dates = pd.bdate_range("2025-01-01", periods=300)
        a = pd.DataFrame({"date": dates, "close": np.linspace(100, 80, len(dates))})
        b = pd.DataFrame({"date": dates, "close": np.linspace(50, 70, len(dates))})
        dfs = {"A": a, "B": b}
        published = basket_regime(dfs)
        research = regime_from_series(drift_basket(dfs))
        self.assertAlmostEqual(published["gap50"], research["gap50"], places=12)
        self.assertAlmostEqual(published["vol20"], research["vol20"], places=12)
        self.assertEqual(published["trend_exposure"], research["trend_exposure"])
        self.assertEqual(published["suggested_exposure"], research["suggested_exposure"])
        self.assertEqual(research["trend_exposure"], exposure_from_gap(research["gap50"]))


class TestSharedExecutionCore(unittest.TestCase):
    def test_series_core_matches_published_basket_stats(self):
        dates = pd.bdate_range("2025-01-01", periods=260)
        df = pd.DataFrame({"date": dates,
                           "close": np.linspace(100, 90, len(dates)),
                           "open": np.linspace(100, 90, len(dates))})
        dfs = {"A": df, "B": df.copy(), "C": df.copy()}
        published = basket_execution_stats(dfs)
        core = execution_stats_from_series(_basket_prices(dfs)[0],
                                           _basket_prices(dfs, "open")[0])
        self.assertEqual(published["sessions"], core["sessions"])
        self.assertAlmostEqual(published["strategy"]["total_return"],
                               core["strategy"]["total_return"], places=12)
        self.assertAlmostEqual(published["excess_total_return"],
                               core["excess_total_return"], places=12)


if __name__ == "__main__":
    unittest.main()
