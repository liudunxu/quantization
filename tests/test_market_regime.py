"""Basket regime must use every stock, not just the ones with the longest history."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.market_regime import basket_regime, exposure_from_gap


def _df(dates, start, end):
    return pd.DataFrame({"date": dates, "close": np.linspace(start, end, len(dates))})


class TestBasketRegime(unittest.TestCase):
    def test_short_history_stocks_still_contribute(self):
        # A covers the whole union window; B and C start 100 rows later.
        # Normalizing at the union's first row used to NaN-out B and C, so the
        # "basket" was really just stock A and flipped with the data source.
        dates = pd.bdate_range("2024-01-01", periods=300)
        dfs = {
            "A": _df(dates, 10, 30),
            "B": _df(dates[-200:], 10, 5),
            "C": _df(dates[-200:], 10, 5),
        }
        reg = basket_regime(dfs)
        self.assertEqual(reg["contributing"], 3)
        self.assertEqual(reg["n"], 3)
        # last normalized values: A=3.0, B=0.5, C=0.5 -> equal-weight mean
        self.assertAlmostEqual(reg["basket"], (3.0 + 0.5 + 0.5) / 3, places=6)

    def test_all_full_history_unchanged(self):
        dates = pd.bdate_range("2024-01-01", periods=300)
        dfs = {"A": _df(dates, 10, 30), "B": _df(dates, 10, 5)}
        reg = basket_regime(dfs)
        self.assertEqual(reg["contributing"], 2)
        self.assertAlmostEqual(reg["basket"], (3.0 + 0.5) / 2, places=6)

    def test_trailing_partial_session_is_cut(self):
        # Only A has a bar on the last date (a provider lagging one session):
        # that row must not be averaged with B/C's ffilled closes.
        dates = pd.bdate_range("2024-01-01", periods=300)
        dfs = {"A": _df(dates, 10, 30), "B": _df(dates[:-1], 10, 20),
               "C": _df(dates[:-1], 10, 20)}
        reg = basket_regime(dfs)
        # last kept date is dates[-2]: A=(10+20*298/299)/10, B=C=20/10 on base 10
        a_norm = (10 + 20 * 298 / 299) / 10
        self.assertAlmostEqual(reg["basket"], (a_norm + 2.0 + 2.0) / 3, places=6)


class TestExposureFromGap(unittest.TestCase):
    def test_ramp_in_quarter_steps(self):
        self.assertEqual(exposure_from_gap(0.03), 1.0)
        self.assertEqual(exposure_from_gap(0.05), 1.0)  # clamped
        self.assertEqual(exposure_from_gap(0.015), 0.75)
        self.assertEqual(exposure_from_gap(0.0), 0.5)
        self.assertEqual(exposure_from_gap(-0.015), 0.25)
        self.assertEqual(exposure_from_gap(-0.03), 0.0)
        self.assertEqual(exposure_from_gap(-0.0392), 0.0)  # today, A-share basket


if __name__ == "__main__":
    unittest.main()
