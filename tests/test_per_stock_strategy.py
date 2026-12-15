"""Per-stock rule selection: gate, fallback and direction output."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.predictors.per_stock_strategy import (
    _rules,
    compare_walk_forward,
    select_rule,
    walk_forward_records,
)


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

    def test_warmup_is_not_a_down_signal(self):
        df = _df()
        s = df["close"]
        rules = _rules(s, df["open"], df["high"], df["low"], df["volume"])
        for name in ("ma20", "ma50", "mom20", "rsi_rev", "bb", "atr_hi"):
            self.assertTrue(np.isnan(rules[name][0]), name)
        self.assertTrue(np.isnan(rules["ma50"][48]))

    def test_short_history_falls_back(self):
        rule, direction, _hit = select_rule(_df(40))
        self.assertIsNone(rule)
        self.assertIsNone(direction)
class TestWalkForward(unittest.TestCase):
    def test_compare_has_selected_fixed_and_baseline(self):
        records = list(walk_forward_records(_df(140)))
        result = compare_walk_forward(records)
        self.assertGreater(result["selected"]["n"], 0)
        self.assertEqual(result["selected"]["n"], result["fixed_ma50"]["n"])
        self.assertIn("edge_vs_ma50", result)
        self.assertIn("best_baseline", result["selected"])

    def test_abstain_is_not_counted_as_direction_miss(self):
        records = [{"date": "2026-01-01", "code": "X", "rule": "rsi_rev",
                    "return": -0.01, "direction": 0, "ma50_direction": -1}]
        self.assertIsNone(compare_walk_forward(records))

    def test_short_history_has_no_records(self):
        self.assertEqual(list(walk_forward_records(_df(40))), [])


if __name__ == "__main__":
    unittest.main()
