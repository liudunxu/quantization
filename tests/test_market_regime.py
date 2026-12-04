"""Basket regime must use every stock, not just the ones with the longest history."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.market_regime import basket_regime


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


if __name__ == "__main__":
    unittest.main()
