"""The static report must also publish a machine-readable api.json."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import build_report


class TestReportApi(unittest.TestCase):
    def test_api_json_is_clean_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # scan.py output can carry stray library prints around the array;
            # api.json must still be parseable by other apps.
            (d / "signals.json").write_text(
                'login success!\n[{"stock_code": "0700.HK", "direction": "DOWN",'
                ' "confidence": 0.7}]\nlogout success!\n', encoding="utf-8")
            (d / "regime.json").write_text(json.dumps(
                {"markets": {"港股": {"regime": "bear", "suggested_exposure": 0.0}}}),
                encoding="utf-8")
            out = d / "site"
            with mock.patch.object(sys, "argv", ["build_report.py", str(d / "signals.json"),
                                                 str(out), str(d / "regime.json")]):
                build_report.main()
            data = json.loads((out / "api.json").read_text(encoding="utf-8"))
            self.assertEqual(data["results"][0]["stock_code"], "0700.HK")
            self.assertEqual(data["regime"]["markets"]["港股"]["suggested_exposure"], 0.0)
            self.assertIn("generated", data)
            self.assertIn("target", data)


if __name__ == "__main__":
    unittest.main()
