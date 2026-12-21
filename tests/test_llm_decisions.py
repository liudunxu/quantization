"""Decision-model research is typed, deterministic and non-blocking."""

import argparse
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import llm_decisions as ld


def _signal(code="000001.SZ"):
    return {
        "stock_code": code, "stock_name": "平安银行", "prediction_date": "2026-12-17",
        "target_date": "2026-12-18", "direction": "UP", "current_price": 10.0,
        "trend_ma50": "up", "trend_gap": 0.02, "momentum_20d": 0.03,
        "technical_signal": "BULLISH", "momentum_signal": "BULLISH",
        "bullish_factors": ["均线多头"], "bearish_factors": [],
    }


class TestDiscovery(unittest.TestCase):
    def test_only_zero_priced_general_text_decision_models(self):
        data = {"data": [
            {"id": "nvidia/nemotron-3.5-decision-8b:free", "context_length": 131072,
             "created": 20, "pricing": {"prompt": "0", "completion": "0", "request": "0"},
             "architecture": {"input_modalities": ["text"], "output_modalities": ["decisions"]}},
            {"id": "paid", "pricing": {"prompt": "0.1"},
             "architecture": {"input_modalities": ["text"], "output_modalities": ["decisions"]}},
            {"id": "request-fee", "pricing": {"prompt": "0", "request": "0.1"},
             "architecture": {"input_modalities": ["text"], "output_modalities": ["decisions"]}},
            {"id": "image-only", "pricing": {"prompt": "0"},
             "architecture": {"input_modalities": ["image"], "output_modalities": ["decisions"]}},
            {"id": "langchain/raven-1:free", "pricing": {"prompt": "0"},
             "architecture": {"input_modalities": ["text"], "output_modalities": ["decisions"]}},
        ]}
        with mock.patch.object(ld, "_get", return_value=data) as get:
            models = ld._free_decision_models("key")
        self.assertEqual([m["id"] for m in models], ["nvidia/nemotron-3.5-decision-8b:free"])
        self.assertEqual(get.call_args.args[0], "/models?output_modalities=decisions")

    def test_ranking_prefers_decision_families(self):
        models = [
            {"id": "vendor/unknown:free", "ctx": 1000000, "created": 30},
            {"id": "perplexity/pplx-decider-v1.3:free", "ctx": 1000, "created": 20},
            {"id": "nvidia/nemotron-3.5-decision-8b:free", "ctx": 1000, "created": 10},
        ]
        self.assertEqual(
            [m["id"] for m in ld.rank(models)],
            ["nvidia/nemotron-3.5-decision-8b:free",
             "perplexity/pplx-decider-v1.3:free", "vendor/unknown:free"],
        )


class TestAPI(unittest.TestCase):
    def test_request_uses_decisions_endpoint_and_typed_questions(self):
        response = mock.MagicMock()
        response.read.return_value = json.dumps({
            "model": "actual:free",
            "answers": {"next_close_higher": {"type": "noul", "noul": 0.7}},
        }).encode()
        response.__enter__.return_value = response
        with mock.patch.object(ld.urllib.request, "urlopen", return_value=response) as urlopen:
            answers, model = ld._ask_once("model:free", "key", {"close": 10}, ld.SHADOW_QUESTIONS)
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/decisions")
        self.assertEqual(payload["state"], {"close": 10})
        self.assertEqual(payload["questions"]["next_close_higher"]["type"], "noul")
        self.assertEqual(model, "actual:free")
        self.assertEqual(answers["next_close_higher"]["noul"], 0.7)

    def test_rate_limited_primary_falls_back_to_backup_key(self):
        error = urllib.error.HTTPError(ld.DECISIONS_URL, 429, "rate limited", None, None)
        with mock.patch.object(ld, "_ask_once", side_effect=[error, ({"ok": {}}, "model")]) as call:
            answers, _ = ld.ask("model", ["primary", "backup"], "state", ld.PROBE_QUESTIONS)
        self.assertEqual(answers, {"ok": {}})
        self.assertEqual([c.args[1] for c in call.call_args_list], ["primary", "backup"])

    def test_invalid_probability_is_not_a_down_vote(self):
        for value in (None, -0.1, 1.1, float("nan"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ld.up_probability({"next_close_higher": {"type": "noul", "noul": value}})


class TestShadow(unittest.TestCase):
    def setUp(self):
        # OpenRouter-path tests must not be affected by provider keys in the shell.
        patcher = mock.patch.object(ld.llm_providers, "configured", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_sample_is_deterministic_and_uses_one_session(self):
        rows = [_signal(f"{i:06d}.SZ") for i in range(40)]
        rows += [_signal("600000.SH"), _signal("600001.SH")]
        rows[-1]["prediction_date"] = "2026-12-16"
        rows[-2]["prediction_date"] = "2026-12-16"
        first = ld.pick_sample(rows, 30)
        second = ld.pick_sample(rows, 30)
        self.assertEqual(first, second)
        self.assertEqual(first[0], "2026-12-17")
        self.assertEqual(len(first[1]), 30)
        self.assertTrue(all(r["prediction_date"] == "2026-12-17" for r in first[1]))

    def test_shadow_writes_artifact_and_shadow_ledger_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            signals = root / "signals.json"
            signals.write_text(json.dumps([_signal()]), encoding="utf-8")
            regime = root / "regime.json"
            regime.write_text('{"markets": {"A股": {"regime": "bull"}}}', encoding="utf-8")
            out = root / "decisions.json"
            result = {"answers": {"next_close_higher": {"type": "noul", "noul": 0.7}},
                      "model": "actual:free"}
            args = argparse.Namespace(signals=str(signals), regime=str(regime), out=str(out),
                                      max_stocks=30)
            with mock.patch.object(ld, "_prepare", return_value=(["key"], "model:free", 30)), \
                 mock.patch.object(ld, "decide", return_value=result) as decide, \
                 mock.patch("scripts.signal_ledger.append_opinions") as append, \
                 mock.patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_KEY": ""}):
                ld.cmd_shadow(args)
            state = decide.call_args.args[2]
            self.assertNotIn("direction", state)
            self.assertEqual(state["market_basket"]["regime"], "bull")
            opinion = append.call_args.args[0][0]
            self.assertEqual(opinion, {"date": "2026-12-17", "code": "000001.SZ",
                                       "indicator": "_decider", "direction": 1, "source": "shadow"})
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["items"][0]["probability_up"], 0.7)
            self.assertEqual(payload["items"][0]["model"], "actual:free")

    def test_no_key_exits_zero_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "decisions.json"
            env = {"OPENROUTER_API_KEY": "", "OPENROUTER_API_KEY_2": "",
                   "OPENROUTER_DECISION_MODEL": ""}
            with mock.patch.dict(os.environ, env), \
                 mock.patch.object(sys, "argv", ["llm_decisions.py", "shadow", "--signals",
                                                 "missing.json", "--out", str(out)]):
                self.assertEqual(ld.main(), 0)
            self.assertFalse(out.exists())

    def test_exhausted_quota_skips_generation(self):
        with mock.patch.object(ld, "configured_keys", return_value=["key"]), \
             mock.patch.object(ld, "remaining_free_requests", return_value=0), \
             mock.patch.object(ld, "ask") as ask:
            keys, model, budget = ld._prepare(30)
        self.assertEqual((keys, model, budget), ([], None, 0))
        ask.assert_not_called()


class TestProviderChain(unittest.TestCase):
    PRIMARY = ld.llm_providers.label(ld.llm_providers.PROVIDERS[0])

    def _args(self, root):
        signals = root / "signals.json"
        signals.write_text(json.dumps([_signal()]), encoding="utf-8")
        return argparse.Namespace(signals=str(signals), regime=None,
                                  out=str(root / "decisions.json"), max_stocks=30)

    def test_answers_rebuilt_and_validated(self):
        with mock.patch.object(ld.llm_providers, "chat",
                               return_value=('{"next_close_higher": 0.7}', self.PRIMARY)) as chat:
            result = ld._chain_ask({"code": "X"}, ld.SHADOW_QUESTIONS)
        self.assertEqual(result["model"], self.PRIMARY)
        self.assertEqual(result["answers"]["next_close_higher"]["noul"], 0.7)
        self.assertTrue(chat.call_args.kwargs["json_mode"])

    def test_out_of_range_probability_is_rejected(self):
        with mock.patch.object(ld.llm_providers, "chat",
                               return_value=('{"next_close_higher": 1.4}', self.PRIMARY)):
            with self.assertRaises(ValueError):
                ld._chain_ask({}, ld.SHADOW_QUESTIONS)

    def test_invalid_impact_choice_is_rejected(self):
        raw = '{"material": 0.4, "impact": "unknown"}'
        with mock.patch.object(ld.llm_providers, "chat", return_value=(raw, self.PRIMARY)):
            with self.assertRaises(ValueError):
                ld._chain_ask({}, ld.NEWS_QUESTIONS)

    def test_chain_is_primary_even_when_openrouter_has_a_model(self):
        result = {"answers": {"next_close_higher": {"type": "noul", "noul": 0.7}},
                  "model": self.PRIMARY}
        with tempfile.TemporaryDirectory() as tmp:
            args = self._args(Path(tmp))
            with mock.patch.object(ld, "_prepare", return_value=(["key"], "model:free", 30)), \
                 mock.patch.object(ld.llm_providers, "configured",
                                   return_value=[ld.llm_providers.PROVIDERS[0]]), \
                 mock.patch.object(ld, "chain_decide", return_value=result) as chain, \
                 mock.patch.object(ld, "decide") as openrouter, \
                 mock.patch("scripts.signal_ledger.append_opinions"), \
                 mock.patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_KEY": ""}):
                ld.cmd_shadow(args)
            payload = json.loads(Path(args.out).read_text(encoding="utf-8"))
        openrouter.assert_not_called()
        self.assertEqual(chain.call_args.args[1], ld.SHADOW_QUESTIONS)
        self.assertEqual(payload["model"], self.PRIMARY)
        self.assertEqual(payload["items"][0]["probability_up"], 0.7)

    def test_openrouter_is_the_backup_when_the_chain_fails(self):
        result = {"answers": {"next_close_higher": {"type": "noul", "noul": 0.4}},
                  "model": "actual:free"}
        with tempfile.TemporaryDirectory() as tmp:
            args = self._args(Path(tmp))
            with mock.patch.object(ld, "_prepare", return_value=(["key"], "model:free", 30)), \
                 mock.patch.object(ld.llm_providers, "configured",
                                   return_value=[ld.llm_providers.PROVIDERS[0]]), \
                 mock.patch.object(ld, "chain_decide", side_effect=RuntimeError("boom")), \
                 mock.patch.object(ld, "decide", return_value=result) as openrouter, \
                 mock.patch("scripts.signal_ledger.append_opinions"), \
                 mock.patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_KEY": ""}):
                ld.cmd_shadow(args)
            payload = json.loads(Path(args.out).read_text(encoding="utf-8"))
        openrouter.assert_called_once()
        self.assertEqual(payload["items"][0]["model"], "actual:free")

    def test_no_provider_key_uses_openrouter(self):
        result = {"answers": {"next_close_higher": {"type": "noul", "noul": 0.4}},
                  "model": "actual:free"}
        with mock.patch.object(ld.llm_providers, "configured", return_value=[]), \
             mock.patch.object(ld, "decide", return_value=result) as openrouter:
            out = ld.ask_any("model:free", ["key"], {"code": "X"}, ld.SHADOW_QUESTIONS)
        openrouter.assert_called_once()
        self.assertEqual(out["model"], "actual:free")


class TestNews(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(ld.llm_providers, "configured", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_news_writes_materiality_and_impact(self):
        row = {"date": "2026-12-17", "code": "000001.SZ", "source": "cninfo",
               "title": "年度业绩预告", "summary": "净利润增长"}
        answers = {
            "material": {"type": "noul", "noul": 0.9},
            "impact": {"type": "choice", "choice": "positive",
                       "probabilities": {"positive": 0.8, "negative": 0.1, "neutral": 0.1}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "news_decisions.json"
            with mock.patch.object(ld, "_prepare", return_value=(["key"], "model:free", 10)), \
                 mock.patch.object(ld, "recent_news", return_value=[row]), \
                 mock.patch.object(ld, "decide", return_value={"answers": answers, "model": "m"}), \
                 mock.patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_KEY": ""}):
                ld.cmd_news(argparse.Namespace(out=str(out), max_items=10))
            item = json.loads(out.read_text(encoding="utf-8"))["items"][0]
        self.assertTrue(item["material"])
        self.assertEqual(item["material_probability"], 0.9)
        self.assertEqual(item["impact"], "positive")
        self.assertIn("never as a direction", ld.NEWS_QUESTIONS["material"]["instructions"])


if __name__ == "__main__":
    unittest.main()
