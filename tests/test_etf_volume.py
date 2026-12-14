"""ETF volume cards must not label stale bars as today's trigger."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from scripts import etf_volume


class TestEtfVolumeFreshness(unittest.TestCase):
    def test_stale_history_is_not_scored_as_current(self):
        dates = pd.bdate_range(end="2026-01-30", periods=300)
        bars = pd.DataFrame({"date": dates, "close": [10.0] * 300,
                             "volume": [100.0] * 300})
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(etf_volume, "ETFS", {"510300.SH": "沪深300ETF"}), \
             mock.patch.object(etf_volume, "fetch_stock_data", return_value=bars), \
             mock.patch.object(etf_volume, "reference_date", return_value="2026-12-14"), \
             mock.patch.object(etf_volume, "spike_stats") as stats, \
             mock.patch.object(sys, "argv", ["etf_volume.py", "--out", str(Path(tmp) / "out.json")]):
            etf_volume.main()
            self.assertFalse((Path(tmp) / "out.json").exists())
        stats.assert_not_called()


if __name__ == "__main__":
    unittest.main()
