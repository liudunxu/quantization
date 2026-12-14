"""HK open-gap estimate: hit-rate math and the non-tradable caveat."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.hk_gap import CAVEAT, gap_stats


def _stats(close, opens, adr):
    with mock.patch("scripts.hk_gap.reference_date",
                    return_value=close.index[-1].strftime("%Y-%m-%d")):
        return gap_stats(close, opens, adr)


class TestGapStats(unittest.TestCase):
    def test_hit_rate_and_latest_direction(self):
        dates = pd.bdate_range("2026-01-01", periods=100)
        close = pd.Series(np.linspace(100, 110, 100), index=dates)
        # open gaps up exactly when the PREVIOUS ADR session rose: perfect predictor
        adr = pd.Series(np.tile([0.01, -0.01], 50), index=dates)
        opens = close.shift(1) * (1 + np.sign(adr.shift(1)) * 0.01)
        opens.iloc[0] = close.iloc[0]
        st = _stats(close, opens, adr)
        self.assertIsNotNone(st)
        self.assertGreater(st["hit_rate"], 0.9)
        # Historical scoring uses the prior ADR, but the current forecast uses
        # the same-date US session that closed after the last HK session.
        self.assertEqual(st["direction"], int(np.sign(adr.iloc[-1])))
        self.assertEqual(st["adr_ret"], adr.iloc[-1])

    def test_stale_adr_preserves_history_but_emits_no_current_direction(self):
        dates = pd.bdate_range("2026-01-01", periods=100)
        close = pd.Series(np.linspace(100, 110, 100), index=dates)
        adr = pd.Series(np.tile([0.01, -0.01], 50), index=dates)
        opens = close.shift(1) * (1 + np.sign(adr.shift(1)) * 0.01)
        opens.iloc[0] = close.iloc[0]

        fresh = _stats(close, opens, adr)
        stale = _stats(close, opens, adr.iloc[:-1])

        self.assertEqual(stale["n"], fresh["n"])
        self.assertEqual(stale["hits"], fresh["hits"])
        self.assertEqual(stale["hit_rate"], fresh["hit_rate"])
        self.assertIsNone(stale["adr_ret"])
        self.assertEqual(stale["direction"], 0)

    def test_old_hk_and_adr_histories_emit_no_current_direction(self):
        dates = pd.bdate_range("2026-01-01", periods=100)
        close = pd.Series(np.linspace(100, 110, 100), index=dates)
        adr = pd.Series(np.tile([0.01, -0.01], 50), index=dates)
        opens = close.shift(1) * (1 + np.sign(adr.shift(1)) * 0.01)
        opens.iloc[0] = close.iloc[0]
        with mock.patch("scripts.hk_gap.reference_date", return_value="2026-12-11"):
            st = gap_stats(close, opens, adr)
        self.assertEqual(st["n"], 99)
        self.assertIsNone(st["adr_ret"])
        self.assertEqual(st["direction"], 0)

    def test_too_few_samples_returns_none(self):
        dates = pd.bdate_range("2026-01-01", periods=10)
        close = pd.Series(np.arange(10, dtype=float) + 100, index=dates)
        adr = pd.Series(0.01, index=dates)
        self.assertIsNone(_stats(close, close * 1.01, adr))

    def test_caveat_states_non_tradable(self):
        self.assertIn("无法用于当日建仓", CAVEAT)
        self.assertIn("不含交易成本", CAVEAT)


if __name__ == "__main__":
    unittest.main()
