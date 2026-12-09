"""Per-stock rule selection: gate, fallback and direction output."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.predictors.per_stock_strategy import select_rule


def _df(n=300):
    c = np.linspace(10, 30, n)
    return pd.DataFrame({
        "date": pd.bdate_range("2025-01-01", periods=n),
        "close": c, "open": c * 0.999, "high": c * 1.01, "low": c * 0.99,
        "volume": np.full(n, 1e6),
    })


class TestSelectRule(unittest.TestCase):
    def test_returns_rule_and_direction(self):
        rule, direction, _hit = select_rule(_df())
        self.assertIn(rule, ("ma20", "ma50", "mom20", "rsi_rev", "macd", "bb", "atr_hi"))
        self.assertIn(direction, (-1, 0, 1))

    def test_short_history_falls_back(self):
        rule, direction, _hit = select_rule(_df(40))
        self.assertIsNone(rule)
        self.assertIsNone(direction)


if __name__ == "__main__":
    unittest.main()
