import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import llm_context as lc
from scripts import llm_decisions as ld
from scripts.build_report import market_context_card
from src.data_providers import external_market_provider as emp
from src.data_providers import fred_provider as fred


def _rows():
    return [
        {"stock_code": "000001.SZ", "trend_ma50": "up", "trend_gap": 0.1,
         "momentum_20d": 0.2, "atr_pct": 0.01, "risk_flags": []},
        {"stock_code": "0700.HK", "trend_ma50": "down", "trend_gap": -0.05,
         "momentum_20d": -0.03, "atr_pct": 0.08,
         "risk_flags": [{"category": "price_pattern", "key": "bearish_engulfing"}]},
    ]


def _context():
    news = [
        {"date": "2026-12-30", "code": "_market", "title": "宏观快讯",
         "source": "tavily", "url": "https://example.com/macro", "summary": "摘要"},
        {"date": "2026-12-30", "code": "0700.HK", "title": "公司事件",
         "source": "cninfo", "url": "https://example.com/company"},
        {"date": "2026-12-29", "code": "000001.SZ", "title": "昨日事件", "source": "cninfo"},
        {"date": "2026-12-31", "code": "_market", "title": "未来事件", "source": "tavily"},
    ]
    regime = {"markets": {"港股": {
        "regime": "bear", "gap50": -0.02, "vol20": 0.3, "data_date": "2026-12-29",
        "liquidity": {"hibor_1m": 3.7, "data_date": "2026-12-29"},
    }}}
    return lc.build_context(_rows(), regime, news, generated="2026-12-30 06:30")


class TestMarketContext(unittest.TestCase):
    def test_event_dates_sentiment_proxies_and_macro_coverage(self):
        context = _context()
        self.assertEqual(len(context["same_day_events"]), 2)
        self.assertEqual(len(context["recent_events"]), 1)
        self.assertNotIn("未来事件", {event["title"] for event in context["same_day_events"]})
        self.assertEqual(context["sentiment_proxies"]["A股"]["proxy_label"], "偏积极")
        self.assertEqual(context["sentiment_proxies"]["港股"]["proxy_label"], "偏谨慎")
        self.assertEqual(context["macro"]["markets"]["港股"]["liquidity"]["hibor_1m"], 3.7)
        self.assertFalse(context["macro"]["coverage"]["point_in_time_global_macro_series"])

    def test_stock_context_is_shared_by_both_ablation_arms(self):
        context = _context()
        row = dict(_rows()[1], prediction_date="2026-12-29", target_date="2026-12-30")
        control = ld.experimental_state(row, {}, "control", context)
        enhanced = ld.experimental_state(row, {}, "risk", context)
        self.assertEqual(control["daily_context"], enhanced["daily_context"])
        self.assertNotIn("risk_flags", control)
        self.assertIn("risk_flags", enhanced)
        titles = {event["title"] for event in enhanced["daily_context"]["same_day_events"]}
        self.assertEqual(titles, {"宏观快讯", "公司事件"})

    def test_context_card_displays_sources_dates_and_limitations(self):
        card = market_context_card(_context())
        for text in ("当日事件", "市场情绪代理", "宏观与流动性", "https://example.com/macro",
                     "未接入点时CPI、利率和汇率序列", "2026-12-29"):
            self.assertIn(text, card)
    def test_external_provider_filters_to_completed_session_and_marks_stale(self):
        item = {"symbol": "^GSPC", "name": "标普500", "market": "美国",
                "calendar": "XNYS", "kind": "index"}
        frame = pd.DataFrame({"Close": [100.0, 102.0, 999.0]},
                             index=pd.to_datetime(["2026-12-29", "2026-12-30", "2026-12-31"]))
        with mock.patch.object(emp.yf, "download", return_value=frame), \
             mock.patch.object(emp, "latest_completed_session",
                               return_value=pd.Timestamp("2026-12-30")):
            rows = emp._download([item])
        self.assertEqual(rows[0]["data_date"], "2026-12-30")
        self.assertAlmostEqual(rows[0]["return_1d"], 0.02)
        self.assertFalse(rows[0]["stale"])

    def test_external_performance_renders_in_context_and_stock_state(self):
        external = [{"symbol": "^GSPC", "name": "标普500", "market": "美国",
                     "data_date": "2026-12-29", "close": 6000, "return_1d": 0.01,
                     "return_5d": -0.02, "return_20d": 0.03, "stale": False}]
        context = _context()
        context["external_markets"] = external
        shared = lc.stock_context(context, "港股", "0700.HK")
        self.assertEqual(shared["external_markets"][0]["symbol"], "^GSPC")
        self.assertEqual(shared["external_markets"][0]["return_1d"], 0.01)
        self.assertNotIn("close", shared["external_markets"][0])
        card = market_context_card(context)
        self.assertIn("外部市场与宏观资产", card)
        self.assertIn("标普500", card)
        self.assertIn("+1.0%", card)
    def test_fred_series_computes_yoy_and_marks_current_vintage(self):
        lines = ["observation_date,CPIAUCSL"]
        for index, day in enumerate(pd.date_range("2025-01-01", periods=13, freq="MS")):
            lines.append(f"{day:%Y-%m-%d},{100 + index}")
        lines.append("2026-02-01,.")
        response = mock.MagicMock()
        response.read.return_value = "\n".join(lines).encode()
        response.__enter__.return_value = response
        with mock.patch.object(fred.urllib.request, "urlopen", return_value=response):
            result = fred._fetch_series({"id": "CPIAUCSL", "name": "美国CPI指数",
                                         "unit": "index", "yoy": True})
        self.assertEqual(result["observation_date"], "2026-01-01")
        self.assertEqual(result["value"], 112.0)
        self.assertEqual(result["yoy_pct"], 12.0)
        self.assertEqual(result["vintage"], "current_value_not_historical_vintage")

    def test_official_macro_is_shared_and_rendered_with_observation_date(self):
        official = [{"series_id": "UNRATE", "name": "美国失业率", "unit": "%",
                     "observation_date": "2026-11-01", "value": 4.2,
                     "source_url": "https://fred.stlouisfed.org/test",
                     "fetched_at": "2026-12-30T06:30+08:00"}]
        context = _context()
        context["macro"]["official_indicators"] = official
        shared = lc.stock_context(context, "港股", "0700.HK")
        self.assertEqual(shared["official_macro"][0]["series_id"], "UNRATE")
        self.assertNotIn("source_url", shared["official_macro"][0])
        card = market_context_card(context)
        self.assertIn("官方宏观指标", card)
        self.assertIn("美国失业率", card)
        self.assertIn("2026-11-01", card)
    def test_cached_external_rows_recompute_staleness(self):
        cached = [{"symbol": "^GSPC", "data_date": "2026-12-28", "stale": False}]
        config = {"external_markets": {"symbols": [{"symbol": "^GSPC", "calendar": "XNYS"}]}}
        with mock.patch.object(emp, "get_config", return_value=config), \
             mock.patch.object(emp, "latest_completed_session",
                               return_value=pd.Timestamp("2026-12-30")):
            rows = emp._refresh_staleness(cached)
        self.assertTrue(rows[0]["stale"])
        self.assertTrue(rows[0]["freshness_checked"])
        self.assertEqual(rows[0]["expected_data_date"], "2026-12-30")

    def test_data_coverage_is_visible(self):
        context = _context()
        context["data_coverage"] = {"external_markets": {"expected": 11, "returned": 10},
                                    "fred_macro": {"expected": 5, "returned": 5},
                                    "same_day_events": 2}
        card = market_context_card(context)
        self.assertIn("外部行情 10/11", card)
        self.assertIn("FRED 5/5", card)


if __name__ == "__main__":
    unittest.main()
