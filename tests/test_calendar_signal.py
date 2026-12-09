"""Calendar flags must use calendar math, not series position."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.calendar_signal import flags


class TestFlags(unittest.TestCase):
    def test_incomplete_month_tail_is_not_month_end(self):
        idx = pd.bdate_range("2026-12-01", "2026-12-09")
        is_last, is_first, pre = flags(idx)
        self.assertFalse(bool(is_last.iloc[-1]))  # 12-09 is mid-month
        self.assertTrue(bool(is_first.iloc[0]))   # 12-01 is month start

    def test_real_month_end_detected(self):
        idx = pd.bdate_range("2026-11-25", "2026-12-02")
        is_last, _, _ = flags(idx)
        self.assertTrue(bool(is_last.loc[pd.Timestamp("2026-11-30")]))

    def test_holiday_beyond_series_does_not_mark_tail(self):
        idx = pd.bdate_range("2026-12-01", "2026-12-09")
        _, _, pre = flags(idx)
        self.assertFalse(bool(pre.any()))  # next holiday (2027) is far away

    def test_pre_holiday_window_marked(self):
        idx = pd.bdate_range("2026-09-20", "2026-10-10")
        _, _, pre = flags(idx)
        # 2026-10-01 holiday; the 3 sessions before it are flagged
        self.assertTrue(bool(pre.loc[pd.Timestamp("2026-09-30")]))
        self.assertFalse(bool(pre.loc[pd.Timestamp("2026-09-21")]))


if __name__ == "__main__":
    unittest.main()
