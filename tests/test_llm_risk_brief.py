import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import llm_risk_brief as rb


def _row(code="0100.HK"):
    return {
        "stock_code": code, "stock_name": "MiniMax", "prediction_date": "2026-12-29",
        "target_date": "2026-12-30", "trend_ma50": "up", "trend_gap": 0.368,
        "momentum_20d": 0.991, "technical_groups": [{"key": "trend", "direction": "UP"}],
        "atr_pct": 0.128,
        "risk_flags": [{
            "key": "bearish_engulfing", "label": "高位看跌吞没",
            "category": "price_pattern", "date": "2026-12-28", "status": "confirmed_close",
        }],
    }


def _states():
    news = {"items": [{
        "code": "0100.HK", "date": "2026-12-29", "title": "公司公告",
        "summary": "公告摘要", "material": True, "impact": "neutral",
        "material_probability": 0.8,
    }]}
    return rb.risk_inputs([_row()], news)


class TestRiskBrief(unittest.TestCase):
    def test_selects_only_completed_bar_event_rows(self):
        quiet = _row("0700.HK")
        quiet["risk_flags"] = [{"category": "volatility", "key": "high_volatility"}]
        session, rows = rb.select_risk_rows([_row(), quiet])
        self.assertEqual(session, "2026-12-29")
        self.assertEqual([row["stock_code"] for row in rows], ["0100.HK"])

    def test_grounded_citations_and_full_coverage_are_enforced(self):
        states = _states()
        citation = states[0]["announcements"][0]["citation"]
        payload = {"items": [{
            "code": "0100.HK", "analysis": "中期趋势仍在，但高位看跌吞没提示短期抛压增强。",
            "watch": "观察后续收盘能否确认短期支撑。", "citations": [citation],
        }]}
        items = rb.validate_brief(payload, states)
        self.assertEqual(items[0]["citations"], [citation])
        for bad in (
            {"items": [{"code": "0100.HK", "analysis": "中期趋势仍在但短期风险明显上升，需要继续观察。",
                        "watch": "观察收盘。", "citations": ["不存在的公告"]}]},
            {"items": [{"code": "0100.HK", "analysis": "建议买入，以上解读包含交易指令且长度足够。",
                        "watch": "观察收盘。", "citations": []}]},
            {"items": []},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rb.validate_brief(bad, states)

    def test_one_batched_provider_call_writes_valid_artifact(self):
        states = _states()
        citation = states[0]["announcements"][0]["citation"]
        answer = json.dumps({"items": [{
            "code": "0100.HK", "analysis": "中期趋势仍在，但高位看跌吞没与公告需要分别解读。",
            "watch": "观察后续收盘是否继续低于短期支撑。", "citations": [citation],
        }]}, ensure_ascii=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            signals = root / "signals.json"
            signals.write_text(json.dumps([_row()]), encoding="utf-8")
            news_path = root / "news.json"
            news_path.write_text(json.dumps({"items": [{
                "code": "0100.HK", "date": "2026-12-29", "title": "公司公告",
                "summary": "公告摘要", "material": True, "impact": "neutral",
            }]}), encoding="utf-8")
            out = root / "brief.json"
            args = argparse.Namespace(signals=str(signals), news_decisions=str(news_path),
                                      out=str(out), max_stocks=3)
            with mock.patch.object(rb.llm_providers, "configured", return_value=[{}]), \
                 mock.patch.object(rb.llm_providers, "chat",
                                   return_value=(answer, "minimax:DeepSeek-Flash")) as chat, \
                 mock.patch.object(rb, "cached_json", side_effect=lambda *a: a[3]()), \
                 mock.patch.dict(rb.os.environ, {"SUPABASE_URL": "", "SUPABASE_KEY": ""}):
                with mock.patch("scripts.llm_risk_brief.argparse.ArgumentParser.parse_args",
                                return_value=args):
                    self.assertEqual(rb.main(), 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["items"][0]["citations"], [citation])
        self.assertEqual(len(payload["prompt_sha256"]), 64)
        self.assertEqual(chat.call_count, 1)


if __name__ == "__main__":
    unittest.main()
