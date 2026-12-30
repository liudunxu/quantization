"""The beginner-facing focus card must stay plain, honest and collapsed-by-default."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import build_report

STRONG = {"stock_code": "A", "stock_name": "强股", "direction": "UP",
          "trend_ma50": "up", "trend_gap": 0.12, "momentum_20d": 0.08}
FADING = {"stock_code": "B", "stock_name": "回落股", "direction": "UP",
          "trend_ma50": "up", "trend_gap": 0.05, "momentum_20d": -0.02}
RISKY = {"stock_code": "C", "stock_name": "风险股", "direction": "DOWN",
         "trend_ma50": "down", "trend_gap": -0.06, "momentum_20d": -0.05}
MISSING = {"stock_code": "D", "stock_name": "缺数据股", "direction": "NEUTRAL"}

BULL_FULL = {"markets": {"A股": {"regime": "bull", "suggested_exposure": 1.0}}}
ALL_ZERO = {"markets": {"A股": {"regime": "bear", "suggested_exposure": 0.0},
                        "港股": {"regime": "bear", "suggested_exposure": 0.0}}}


class TestFocusCard(unittest.TestCase):
    def test_four_tiers_and_plain_reasons(self):
        card = build_report.focus_card([STRONG, FADING, RISKY, MISSING], BULL_FULL, {})
        for label in ("值得关注", "可以留意", "注意风险"):
            self.assertIn(label, card)
        self.assertIn("近一个月涨8%", card)
        self.assertIn("比平均持仓成本高12%", card)
        self.assertIn("近一个月回落2%", card)
        self.assertEqual(build_report._focus_reason(RISKY), "比平均持仓成本低6%，走势偏弱")
        self.assertEqual(build_report._focus_tier(MISSING), "先观望")
        self.assertEqual(build_report._focus_reason(MISSING), "数据不足，暂不判断")

    def test_no_jargon_in_focus_card(self):
        regime = {"markets": {"港股": {
            "regime": "bull", "suggested_exposure": 1.0,
            "liquidity": {"hibor_1m": 3.74},
        }}}
        card = build_report.focus_card([STRONG, RISKY], regime, {})
        for term in ("MA50", "均线", "RankIC", "Sharpe", "bp", "95%CI",
                     "量比", "HIBOR", "置信度", "趋势强度", "横截面"):
            self.assertNotIn(term, card)
        self.assertIn("平均持仓成本", card)

    def test_confidence_is_not_shown_as_probability(self):
        row = dict(STRONG, confidence=0.93)
        card = build_report.focus_card([row], BULL_FULL, {})
        self.assertNotIn("93%", card)

    def test_no_trade_advice_and_disclaimer_present(self):
        card = build_report.focus_card([STRONG, RISKY], ALL_ZERO, {})
        for banned in ("建议买入", "建议卖出", "今日操作参考", "可于该日开盘执行"):
            self.assertNotIn(banned, card)
        self.assertIn("不构成投资建议", card)
        self.assertIn("不是买卖建议", card)

    def test_weak_market_puts_risk_first(self):
        card = build_report.focus_card([STRONG, RISKY], ALL_ZERO, {})
        self.assertIn("今天整体宜观望，少动为妙", card)
        self.assertLess(card.index("走势偏弱"), card.index("强股"))
        self.assertIn("相对偏强（仅研究排序）", card)

    def test_strong_market_lists_top_five_by_tier_then_gap(self):
        rows = [dict(STRONG, stock_code=f"S{i}", stock_name=f"股{i}",
                     trend_gap=0.01 * i) for i in range(1, 8)]
        card = build_report.focus_card(rows, BULL_FULL, {})
        self.assertIn("今天市场整体偏强", card)
        self.assertIn("A股：偏强，可正常关注", card)
        self.assertEqual(card.count("focus-item"), 5)
        self.assertLess(card.index("股7"), card.index("股6"))
        self.assertNotIn("股1", card)

    def test_market_line_mappings(self):
        cases = [
            ({"markets": {"A股": {"regime": "bull", "suggested_exposure": 0.5}}},
             "偏强但波动大，宜轻仓"),
            ({"markets": {"A股": {"regime": "bear", "suggested_exposure": 0.25}}},
             "偏弱，宜轻仓或观望"),
            ({"markets": {"A股": {"regime": "bear", "suggested_exposure": 0.0}}},
             "偏弱，建议观望"),
            ({"markets": {}}, "市场数据缺失，今天先看风险"),
        ]
        for regime, expected in cases:
            card = build_report.focus_card([STRONG], regime, {})
            self.assertIn(expected, card)
        mixed = {"markets": {"A股": {"regime": "bull", "suggested_exposure": 1.0},
                             "港股": {"regime": "bear", "suggested_exposure": 0.0}}}
        self.assertIn("今天市场有强有弱，区别对待",
                      build_report.focus_card([STRONG], mixed, {}))

    def test_research_baskets_count_toward_weak_market_judgment(self):
        regime = {"markets": {"A股": {"regime": "bear", "suggested_exposure": 0.0}},
                  "research_baskets": {"A股宽基ETF": {
                      "regime": "bull", "suggested_exposure": 1.0}}}
        card = build_report.focus_card([STRONG, RISKY], regime, {})
        self.assertNotIn("今天整体宜观望", card)
        self.assertNotIn("宽基", card)

    def test_stale_rows_excluded_from_focus(self):
        stale = dict(STRONG, stock_code="S", stock_name="滞后股",
                     prediction_date="2026-12-20")
        fresh = dict(STRONG, stock_code="F", stock_name="当日股",
                     prediction_date="2026-12-23")
        card = build_report.focus_card([stale, fresh], BULL_FULL, {},
                                       reference="2026-12-23")
        self.assertNotIn("滞后股", card)
        self.assertIn("当日股", card)

    def test_stock_names_are_escaped(self):
        row = dict(STRONG, stock_name="<img src=x onerror=alert(1)>")
        card = build_report.focus_card([row], BULL_FULL, {})
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", card)
        self.assertNotIn("<img src=x", card)

    def test_degraded_scan_failed_and_empty_states(self):
        degraded = build_report.focus_card([STRONG], BULL_FULL, {"degraded": True})
        self.assertIn("数据不完整，仅供参考", degraded)
        failed = build_report.focus_card([], BULL_FULL, {}, scan_failed=True)
        self.assertIn("扫描失败，今日无关注列表", failed)
        empty = build_report.focus_card([], BULL_FULL, {})
        self.assertIn("今日无信号，先观望", empty)
        no_candidate = build_report.focus_card([RISKY], BULL_FULL, {})
        self.assertIn("今日无值得关注的个股", no_candidate)
    def test_focus_groups_reversal_weak_and_volatility_risks(self):
        reversal = dict(STRONG, stock_code="0100.HK", stock_name="MiniMax", risk_flags=[
            {"category": "pattern", "label": "高位看跌吞没"},
            {"category": "momentum", "label": "上涨动能减弱"},
        ])
        volatile = dict(STRONG, stock_code="V", stock_name="高波动股", risk_flags=[
            {"category": "volatility", "label": "高波动风险"},
        ], atr_pct=0.08)
        card = build_report.focus_card([RISKY, volatile, reversal], ALL_ZERO, {})
        self.assertIn("强趋势但短线风险", card)
        self.assertIn("MiniMax（2项）", card)
        self.assertIn("走势偏弱", card)
        self.assertIn("高波动", card)
        self.assertIn("https://quantization.onrender.com/?code=0100.HK", card)
        self.assertLess(card.index("MiniMax"), card.index("风险股"))
        self.assertEqual(card.count("focus-item"), 0)

    def test_focus_displays_research_status_and_coverage(self):
        coverage = {"expected": 2, "results": 2, "review_emitted": 2,
                    "review_scored": 2, "review_scorable": 2}
        review = {"review": {"execution": {"research_gate_pass": False}}}
        card = build_report.focus_card([STRONG], ALL_ZERO, coverage, review=review)
        self.assertIn("研究仓位：空仓观察", card)
        self.assertIn("数据覆盖 2/2", card)
        self.assertIn("复盘 2/2", card)
        self.assertIn("研究验证：尚未通过", card)


class TestFocusPageLayout(unittest.TestCase):
    def test_focus_on_top_and_pro_section_collapsed(self):
        page = build_report.build([STRONG, RISKY], "2026-12-23 19:00",
                                  "2026-12-24", regime=ALL_ZERO)
        self.assertIn("今日关注", page)
        self.assertIn("<details id='pro-section'>", page)
        self.assertLess(page.index("今日关注"), page.index("<details id='pro-section'>"))
        self.assertIn("空仓观察", page)
        self.assertIn("专业研究区", page)

    def test_focus_card_uses_no_table(self):
        page = build_report.build([STRONG], "2026-12-23 19:00", "2026-12-24",
                                  regime=BULL_FULL)
        focus = page[:page.index("<details id='pro-section'>")]
        self.assertNotIn("<table", focus)

    def test_signals_table_has_filters_mobile_cards_and_accessible_sort(self):
        page = build_report.build([STRONG], "2026-12-23 19:00", "2026-12-24")
        self.assertIn("<table id='signals'>", page)
        self.assertIn("getElementById('signals')", page)
        self.assertIn("id='signal-search'", page)
        self.assertIn("id='signal-market'", page)
        self.assertIn("id='signal-view'", page)
        self.assertIn("id='signal-kind'", page)
        self.assertIn("#signals tr.signal-row", page)
        self.assertIn("class='sort-button' type='button'", page)
        self.assertIn("data-panel='events-panel'", page)
        self.assertIn("data-panel='ai-panel'", page)

    def test_stock_deep_link_opens_and_runs_single_stock_prediction(self):
        page = build_report.build([STRONG], "2026-12-23 19:00", "2026-12-24")
        self.assertIn("https://quantization.onrender.com/?code=A", page)
        app = (Path(__file__).parent.parent / "src" / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('if (new URLSearchParams(location.search).get("code")) predict();', app)


if __name__ == "__main__":
    unittest.main()
