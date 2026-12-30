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
    def setUp(self):
        # OpenRouter-path tests must not be affected by provider keys in the shell.
        patcher = mock.patch.object(llm_commentary.llm_providers, "configured", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_chain_is_primary_and_openrouter_is_the_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text('[{"stock_code": "0700.HK"}]', encoding="utf-8")
            (d / "regime.json").write_text('{"markets": {}}', encoding="utf-8")
            out = d / "commentary.json"
            env = {"OPENROUTER_API_KEY": "key", "OPENROUTER_API_KEY_2": "",
                   "OPENROUTER_MODEL": "model:free", "SUPABASE_URL": "", "SUPABASE_KEY": ""}
            argv = ["llm_commentary.py", "--signals", str(d / "signals.json"),
                    "--regime", str(d / "regime.json"), "--out", str(out)]
            with mock.patch.dict(os.environ, env), \
                 mock.patch.object(llm_commentary.llm_providers, "configured",
                                   return_value=[llm_commentary.llm_providers.PROVIDERS[0]]), \
                 mock.patch.object(llm_commentary.llm_providers, "chat",
                                   side_effect=RuntimeError("boom")), \
                 mock.patch.object(llm_commentary, "ask",
                                   return_value=("点评" * 30, "model:free")) as ask, \
                 mock.patch.object(sys, "argv", argv):
                self.assertEqual(llm_commentary.main(), 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["model"], "model:free")
            ask.assert_called_once()

    def test_no_key_exits_zero_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text('[{"stock_code": "0700.HK"}]', encoding="utf-8")
            (d / "regime.json").write_text('{"markets": {}}', encoding="utf-8")
            out = d / "commentary.json"
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "", "OPENROUTER_API_KEY_2": "",
                                              "OPENROUTER_MODEL": ""}), \
                 mock.patch.object(sys, "argv", ["llm_commentary.py", "--signals", str(d / "signals.json"),
                                                 "--regime", str(d / "regime.json"), "--out", str(out)]):
                self.assertEqual(llm_commentary.main(), 0)
            self.assertFalse(out.exists())

    def test_provider_chain_writes_commentary_without_openrouter(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text('[{"stock_code": "0700.HK"}]', encoding="utf-8")
            (d / "regime.json").write_text('{"markets": {}}', encoding="utf-8")
            out = d / "commentary.json"
            env = {"OPENROUTER_API_KEY": "", "OPENROUTER_API_KEY_2": "", "OPENROUTER_MODEL": "",
                   "SUPABASE_URL": "", "SUPABASE_KEY": ""}
            argv = ["llm_commentary.py", "--signals", str(d / "signals.json"),
                    "--regime", str(d / "regime.json"), "--out", str(out)]
            with mock.patch.dict(os.environ, env), \
                 mock.patch.object(llm_commentary.llm_providers, "configured",
                                   return_value=[llm_commentary.llm_providers.PROVIDERS[0]]), \
                 mock.patch.object(llm_commentary.llm_providers, "chat",
                                   return_value=("今日市场点评" * 10, "minimax:DeepSeek-Flash")) as chat, \
                 mock.patch.object(sys, "argv", argv):
                self.assertEqual(llm_commentary.main(), 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["model"], "minimax:DeepSeek-Flash")
            chat.assert_called_once()

    def test_exhausted_free_quota_skips_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text('[{"stock_code": "0700.HK"}]', encoding="utf-8")
            (d / "regime.json").write_text('{"markets": {}}', encoding="utf-8")
            out = d / "commentary.json"
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "key",
                                              "OPENROUTER_API_KEY_2": "",
                                              "OPENROUTER_MODEL": "model:free"}), \
                 mock.patch.object(llm_commentary, "remaining_free_requests", return_value=0), \
                 mock.patch.object(llm_commentary, "ask") as generate, \
                 mock.patch.object(sys, "argv", ["llm_commentary.py", "--signals", str(d / "signals.json"),
                                                 "--regime", str(d / "regime.json"), "--out", str(out)]):
                self.assertEqual(llm_commentary.main(), 0)
            generate.assert_not_called()
            self.assertFalse(out.exists())

    def test_auto_fallback_records_the_model_that_answered(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text('[{"stock_code": "0700.HK"}]', encoding="utf-8")
            (d / "regime.json").write_text('{"markets": {}}', encoding="utf-8")
            out = d / "commentary.json"
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "key",
                                              "OPENROUTER_API_KEY_2": "backup",
                                              "OPENROUTER_MODEL": ""}), \
                 mock.patch.object(llm_commentary, "remaining_free_requests", side_effect=[0, 5]), \
                 mock.patch.object(llm_commentary, "candidate_models",
                                   return_value=["a:free", "b:free"]), \
                 mock.patch.object(llm_commentary, "build_prompt", return_value="prompt"), \
                 mock.patch.object(llm_commentary, "ask", return_value=("正文" * 30, "b:free")) as generate, \
                 mock.patch.object(sys, "argv", ["llm_commentary.py", "--signals", str(d / "signals.json"),
                                                 "--regime", str(d / "regime.json"), "--out", str(out)]):
                self.assertEqual(llm_commentary.main(), 0)
            self.assertEqual(generate.call_args.args[0], ["a:free", "b:free"])
            self.assertEqual(generate.call_args.args[1], ["backup"])
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["model"], "b:free")

    def test_cached_commentary_skips_openrouter_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text('[{"stock_code": "0700.HK"}]', encoding="utf-8")
            (d / "regime.json").write_text('{"markets": {}}', encoding="utf-8")
            out = d / "commentary.json"
            cached = {"text": "正文" * 30, "model": "cached:free"}
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "key",
                                              "OPENROUTER_API_KEY_2": "",
                                              "OPENROUTER_MODEL": "model:free"}), \
                 mock.patch.object(llm_commentary, "remaining_free_requests", return_value=0), \
                 mock.patch.object(llm_commentary, "build_prompt", return_value="prompt"), \
                 mock.patch.object(llm_commentary, "cached_json", return_value=cached), \
                 mock.patch.object(llm_commentary, "ask") as generate, \
                 mock.patch.object(sys, "argv", ["llm_commentary.py", "--signals", str(d / "signals.json"),
                                                 "--regime", str(d / "regime.json"), "--out", str(out)]):
                self.assertEqual(llm_commentary.main(), 0)
            generate.assert_not_called()
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["model"], "cached:free")

    def test_rate_limited_primary_falls_back_to_backup_key(self):
        error = llm_commentary.urllib.error.HTTPError(
            llm_commentary.API, 429, "rate limited", None, None)
        with mock.patch.object(llm_commentary, "_ask_once",
                               side_effect=[error, ("正文", "b:free")]) as generate:
            result = llm_commentary.ask(["a:free", "b:free"], ["primary", "backup"], "prompt")
        self.assertEqual(result, ("正文", "b:free"))
        self.assertEqual([call.args[1] for call in generate.call_args_list], ["primary", "backup"])

    def test_request_uses_openrouter_model_fallbacks(self):
        response = mock.MagicMock()
        response.read.return_value = json.dumps({
            "model": "b:free", "choices": [{"message": {"content": "正文"}}],
        }).encode()
        response.__enter__.return_value = response
        with mock.patch.object(llm_commentary.urllib.request, "urlopen", return_value=response) as urlopen:
            text, model = llm_commentary.ask(["a:free", "b:free"], "key", "prompt",
                                             disable_reasoning=True)
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(payload["model"], "a:free")
        self.assertEqual(payload["models"], ["a:free", "b:free"])
        self.assertEqual(payload["reasoning"], {"enabled": False, "exclude": True})
        self.assertEqual((text, model), ("正文", "b:free"))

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

    def test_prompt_carries_hkma_liquidity(self):
        regime = {"markets": {"港股": {
            "regime": "bear", "suggested_exposure": 0.0,
            "liquidity": {"data_date": "2026-12-15", "hibor_1m": 3.74482,
                          "hibor_1m_change": 0.03232, "aggregate_balance_hkd_mn": 54065},
        }}}
        prompt = llm_commentary.build_prompt([{"stock_code": "0700.HK"}], regime)
        self.assertIn("1个月HIBOR 3.74%", prompt)
        self.assertIn("HIBOR日变动 +3.2bp", prompt)
        self.assertIn("银行体系总结余 540.6亿港元", prompt)

    def test_prompt_carries_completed_bar_risks_and_group_conflicts(self):
        row = {
            "stock_code": "0100.HK", "stock_name": "MiniMax",
            "trend_gap": 0.368, "momentum_20d": 0.991,
            "technical_groups": [
                {"label": "趋势", "direction": "UP"},
                {"label": "动量/震荡", "direction": "DOWN"},
            ],
            "risk_flags": [{
                "date": "2026-12-28", "label": "高位看跌吞没",
                "detail": "上涨后阴线实体吞没前一交易日阳线实体",
                "category": "price_pattern",
            }],
        }
        prompt = llm_commentary.build_prompt([row], {})
        self.assertIn("高位看跌吞没", prompt)
        self.assertIn("趋势:UP、动量/震荡:DOWN", prompt)
        self.assertIn("不代表短线安全", prompt)
        self.assertIn("确定性标记，不是模型预测", prompt)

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
