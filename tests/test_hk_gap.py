"""HK open-gap estimate: hit-rate math and the non-tradable caveat."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.hk_gap import CAVEAT, gap_stats


class TestGapStats(unittest.TestCase):
    def test_hit_rate_and_latest_direction(self):
        dates = pd.bdate_range("2026-01-01", periods=100)
        close = pd.Series(np.linspace(100, 110, 100), index=dates)
        # open gaps up exactly when the PREVIOUS ADR session rose: perfect predictor
        adr = pd.Series(np.tile([0.01, -0.01], 50), index=dates)
        opens = close.shift(1) * (1 + np.sign(adr.shift(1)) * 0.01)
        opens.iloc[0] = close.iloc[0]
        st = gap_stats(close, opens, adr)
        self.assertIsNotNone(st)
        self.assertGreater(st["hit_rate"], 0.9)
        # latest usable signal is the ADR session strictly before the last bar
        self.assertEqual(st["direction"], int(np.sign(adr.iloc[-2])))

    def test_too_few_samples_returns_none(self):
        dates = pd.bdate_range("2026-01-01", periods=10)
        close = pd.Series(np.arange(10, dtype=float) + 100, index=dates)
        adr = pd.Series(0.01, index=dates)
        self.assertIsNone(gap_stats(close, close * 1.01, adr))

    def test_caveat_states_non_tradable(self):
        self.assertIn("无法用于当日建仓", CAVEAT)
        self.assertIn("不含交易成本", CAVEAT)


if __name__ == "__main__":
    unittest.main()
