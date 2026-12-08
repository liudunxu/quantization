"""The AI commentary must never block the daily report."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import build_report, llm_commentary


class TestCommentaryNonBlocking(unittest.TestCase):
    def test_no_key_exits_zero_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text('[{"stock_code": "0700.HK"}]', encoding="utf-8")
            (d / "regime.json").write_text('{"markets": {}}', encoding="utf-8")
            out = d / "commentary.json"
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "", "OPENROUTER_MODEL": ""}), \
                 mock.patch.object(sys, "argv", ["llm_commentary.py", "--signals", str(d / "signals.json"),
                                                 "--regime", str(d / "regime.json"), "--out", str(out)]):
                self.assertEqual(llm_commentary.main(), 0)
            self.assertFalse(out.exists())

    def test_missing_commentary_file_still_builds(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text('[{"stock_code": "0700.HK", "direction": "DOWN"}]',
                                            encoding="utf-8")
            with mock.patch.object(sys, "argv", ["build_report.py", str(d / "signals.json"),
                                                 str(d / "site"), str(d / "no-regime.json"),
                                                 str(d / "no-commentary.json")]):
                build_report.main()
            self.assertTrue((d / "site" / "index.html").exists())
            self.assertNotIn("AI 市场点评", (d / "site" / "index.html").read_text(encoding="utf-8"))

    def test_card_escapes_html(self):
        card = build_report.commentary_card({"model": "m", "text": "<script>alert(1)</script>正文"})
        self.assertNotIn("<script>", card)
        self.assertIn("&lt;script&gt;", card)
        self.assertIn("AI 生成", card)

    def test_prompt_carries_regime_facts(self):
        rows = [{"stock_code": "600887.SH", "stock_name": "伊利股份",
                 "trend_gap": 0.159, "momentum_20d": 0.122}]
        regime = {"markets": {"A股": {"regime": "bear", "suggested_exposure": 0.0,
                                      "gap50": -0.049, "trend_strength": 0, "vol20": 0.43}}}
        p = llm_commentary.build_prompt(rows, regime)
        self.assertIn("建议仓位 0%", p)
        self.assertIn("MA50 -4.9%", p)
        self.assertIn("伊利股份", p)
        self.assertIn("不预测涨跌", p)

    def test_api_json_carries_commentary(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text('[{"stock_code": "0700.HK"}]', encoding="utf-8")
            (d / "c.json").write_text(json.dumps({"model": "m", "text": "点评正文"}), encoding="utf-8")
            with mock.patch.object(sys, "argv", ["build_report.py", str(d / "signals.json"),
                                                 str(d / "site"), str(d / "no-regime.json"),
                                                 str(d / "c.json")]):
                build_report.main()
            api = json.loads((d / "site" / "api.json").read_text(encoding="utf-8"))
            self.assertEqual(api["commentary"]["text"], "点评正文")


if __name__ == "__main__":
    unittest.main()
