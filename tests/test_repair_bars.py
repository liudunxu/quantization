"""repair_bars: gaps are computed from the trading calendar and filled."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.repair_bars import missing_dates


class TestMissingDates(unittest.TestCase):
    def test_returns_only_absent_trading_days(self):
        stored = pd.DataFrame({"date": pd.to_datetime(
            ["2026-12-01", "2026-12-02", "2026-12-07", "2026-12-08"])})
        cal = pd.DatetimeIndex(pd.bdate_range("2026-12-01", "2026-12-08"))
        with mock.patch("scripts.repair_bars.get_bars", return_value=stored):
            got = missing_dates("X", cal, 30)
        want = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-12-03", "2026-12-04")]
        self.assertEqual([d.strftime("%Y-%m-%d") for d in got], want)

    def test_empty_store_has_nothing_to_repair(self):
        cal = pd.DatetimeIndex(pd.bdate_range("2026-12-01", "2026-12-08"))
        with mock.patch("scripts.repair_bars.get_bars", return_value=pd.DataFrame()):
            self.assertEqual(missing_dates("X", cal, 30), [])


if __name__ == "__main__":
    unittest.main()
