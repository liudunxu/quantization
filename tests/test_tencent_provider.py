"""Tencent backup provider: symbol mapping, row parsing, volume normalisation."""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_providers.tencent_provider import TencentProvider, _symbol


class TestTencent(unittest.TestCase):
    def test_symbol_mapping(self):
        self.assertEqual(_symbol("600887.SH"), "sh600887")
        self.assertEqual(_symbol("000001.SZ"), "sz000001")
        self.assertEqual(_symbol("0700.HK"), "hk00700")
        self.assertEqual(_symbol("AAPL"), "")

    def test_parses_rows_and_normalises_a_share_volume(self):
        payload = {"data": {"sh600887": {"qfqday": [
            ["2026-12-08", "35.10", "34.60", "35.14", "34.49", "628320"],
            ["2026-12-09", "34.84", "34.42", "34.84", "34.27", "321276"],
        ]}}}
        resp = mock.MagicMock()
        resp.read.return_value = json.dumps(payload).encode()
        resp.__enter__ = lambda s: s
        resp.__exit__ = lambda s, *a: False
        with mock.patch("urllib.request.urlopen", return_value=resp):
            df = TencentProvider().fetch("600887.SH", 10, 1, 0)
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df.columns),
                         ["date", "open", "close", "high", "low", "volume"])
        self.assertAlmostEqual(df["close"].iloc[-1], 34.42)
        self.assertAlmostEqual(df["volume"].iloc[-1], 321276 * 100)  # lots -> shares

    def test_unsupported_market_returns_empty(self):
        self.assertTrue(TencentProvider().fetch("AAPL", 10, 1, 0).empty)


if __name__ == "__main__":
    unittest.main()
