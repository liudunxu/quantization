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

    def test_card_discloses_skipped_etfs_and_reasons(self):
        from scripts.build_report import etf_volume_card
        payload = {
            "threshold": 2.0, "cost": 0.002, "caveat": "仅研究",
            "rows": [{"code": "510300.SH", "name": "沪深300ETF",
                      "data_date": "2026-12-23", "vol_ratio_today": 0.82,
                      "triggered_today": False, "p_up": 0.585, "mean_bp": 39.4,
                      "strategy_cagr": 0.027, "strategy_sharpe": 0.33}],
            "skipped": [{"code": "159915.SZ", "name": "创业板ETF",
                         "reason": "量比 >2 仅 21 次，不足 30 次"}],
        }
        card = etf_volume_card(payload)
        self.assertIn("未列出的 1 只", card)
        self.assertIn("创业板ETF（159915.SZ）：量比 &gt;2 仅 21 次，不足 30 次", card)

    def test_main_records_spike_shortfall_in_payload(self):
        import json
        dates = pd.bdate_range(end="2026-12-23", periods=641)
        n = len(dates)
        closes = [10.0 * (1.001 ** i) for i in range(n)]
        volumes = [100.0] * n
        bars = pd.DataFrame({"date": dates, "close": closes, "volume": volumes})
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(etf_volume, "ETFS", {
                 "510300.SH": "沪深300ETF", "159915.SZ": "创业板ETF"}), \
             mock.patch.object(etf_volume, "fetch_stock_data", side_effect=[bars, bars]), \
             mock.patch.object(etf_volume, "reference_date", return_value="2026-12-23"), \
             mock.patch.object(etf_volume, "spike_stats", side_effect=[{
                 "days": 40, "p_up": 0.55, "mean_bp": 10.0,
                 "triggered_today": False, "vol_ratio_today": 1.0,
                 "strategy_cagr": 0.05, "strategy_sharpe": 0.4,
             }, None]), \
             mock.patch.object(sys, "argv", ["etf_volume.py", "--out", str(Path(tmp) / "out.json")]):
            etf_volume.main()
            payload = json.loads((Path(tmp) / "out.json").read_text(encoding="utf-8"))
        self.assertEqual(len(payload["rows"]), 1)
        self.assertEqual(payload["skipped"][0]["code"], "159915.SZ")
        self.assertIn("不足 30 次", payload["skipped"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
