"""Calendar flags must come from the trading calendar, not series position."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.calendar_signal import build_flags


class TestBuildFlags(unittest.TestCase):
    def test_month_end_and_start(self):
        cal = pd.DatetimeIndex(pd.bdate_range("2026-11-25", "2026-12-02"))
        is_last, is_first, _pre, _post = build_flags(cal)
        self.assertTrue(bool(is_last.loc[pd.Timestamp("2026-11-30")]))
        self.assertTrue(bool(is_first.loc[pd.Timestamp("2026-12-01")]))
        self.assertFalse(bool(is_last.loc[pd.Timestamp("2026-11-27")]))

    def test_long_gap_marks_pre_and_post_windows(self):
        cal = pd.DatetimeIndex(list(pd.bdate_range("2026-12-01", "2026-12-04"))
                               + list(pd.bdate_range("2026-12-11", "2026-12-15")))
        _, _, pre, post = build_flags(cal)
        self.assertTrue(bool(pre.loc[pd.Timestamp("2026-12-04")]))
        self.assertTrue(bool(pre.loc[pd.Timestamp("2026-12-01")]))  # 5-session pre window
        self.assertFalse(bool(pre.loc[pd.Timestamp("2026-12-11")]))
        self.assertTrue(bool(post.loc[pd.Timestamp("2026-12-11")]))  # 10-session post window

    def test_no_long_gap_means_no_pre_holiday(self):
        cal = pd.DatetimeIndex(pd.bdate_range("2026-12-01", "2026-12-09"))
        _, _, pre, _post = build_flags(cal)
        self.assertFalse(bool(pre.any()))


if __name__ == "__main__":
    unittest.main()
