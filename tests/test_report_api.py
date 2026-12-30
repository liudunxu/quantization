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

    def test_target_comes_from_prediction_not_bday(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text(json.dumps([{
                "stock_code": "0700.HK", "direction": "UP",
                "prediction_date": "2026-12-31", "target_date": "2027-01-04",
            }]), encoding="utf-8")
            out = d / "site"
            with mock.patch.object(sys, "argv", ["build_report.py", str(d / "signals.json"), str(out)]):
                build_report.main()
            data = json.loads((out / "api.json").read_text(encoding="utf-8"))
            self.assertEqual(data["target"], "2027-01-04")

    def test_report_does_not_publish_unvalidated_trade_picks(self):
        rows = [{"stock_code": "0700.HK", "stock_name": "腾讯", "direction": "UP",
                 "trend_ma50": "up", "trend_gap": 0.2, "momentum_20d": 0.1}]
        regime = {"markets": {"港股": {"suggested_exposure": 1.0}}}
        html = build_report.build(rows, "2026-12-11 19:00", "2026-12-14", regime=regime)
        self.assertNotIn("今日操作参考", html)
        self.assertNotIn("可于该日开盘执行", html)
    def test_regime_card_labels_execution_metrics_as_research(self):
        regime = {"markets": {"A股": {
            "regime": "bear", "suggested_exposure": 0.0,
            "execution_research": {
                "strategy": {"total_return": 0.1, "sharpe": 1.2,
                             "max_drawdown": -0.1, "rebalances": 5},
                "buy_hold": {"total_return": 0.2},
            },
        }}}
        html = build_report.regime_card(regime)
        self.assertIn("开盘执行回溯（非承诺）", html)
        self.assertIn("换仓 5 次", html)

    def test_regime_card_spike_is_info_only_and_shows_overlay_comparison(self):
        regime = {"markets": {"A股": {
            "regime": "bear", "suggested_exposure": 0.25, "trend_exposure": 0.25,
            "spike_today": True,
            "execution_research": {
                "strategy": {"total_return": 0.1, "sharpe": 1.2,
                             "max_drawdown": -0.06, "rebalances": 20},
                "buy_hold": {"total_return": 0.2},
            },
            "spike_overlay_research": {
                "strategy": {"total_return": 0.08, "sharpe": 0.7,
                             "max_drawdown": -0.18, "rebalances": 90},
            },
        }}}
        html = build_report.regime_card(regime)
        self.assertNotIn("覆盖为满仓", html)
        self.assertIn("ETF 放量（仅提示，不改仓位）", html)
        self.assertIn("放量满仓覆盖对照（未采用）", html)
        self.assertIn("Sharpe 0.70", html)
        self.assertIn("建议仓位 25%", html)
    def test_etf_research_basket_is_labeled_separately(self):
        payload = {"research_baskets": {"A股宽基ETF": {
            "regime": "bear", "suggested_exposure": 0.0,
        }}}
        html = build_report.regime_card(payload)
        self.assertIn("A股宽基ETF（研究）", html)
        self.assertIn("研究仓位 0%", html)
    def test_negative_trend_edge_is_warned_on_page(self):
        rows = [{"stock_code": "X", "direction": "UP", "trend_gap": 0.1}]
        stats = {"live_indicators": {"_trend": {"h1": {
            "n": 100, "hit_rate": 0.42, "edge_vs_best_baseline": -0.17,
        }}}}
        html = build_report.build(rows, "2026-12-14 16:00", "2026-12-15", signal_stats=stats)
        self.assertIn("跑输同期最好恒定方向基线", html)
    def test_partial_review_marks_report_degraded(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "signals.json").write_text(json.dumps([{
                "stock_code": "0700.HK", "market": "hk", "direction": "UP",
                "prediction_date": "2026-12-14", "target_date": "2026-12-15",
            }]), encoding="utf-8")
            (d / "regime.json").write_text(json.dumps({"markets": {"港股": {
                "expected": 2, "suggested_exposure": 0.0, "data_date": "2026-12-14",
            }}}), encoding="utf-8")
            (d / "commentary.json").write_text("{}", encoding="utf-8")
            (d / "stats.json").write_text("{}", encoding="utf-8")
            (d / "review.json").write_text(json.dumps({"review": {
                "date": "2026-12-14", "n": 1, "hits": 1, "rows": [],
                "emitted": 2, "scored": 1, "execution": {"n": 1, "sessions": 1,
                    "mean_gross_return": 0.01, "mean_net_return": 0.008},
            }}), encoding="utf-8")
            out = d / "site"
            with mock.patch.object(sys, "argv", ["build_report.py", str(d / "signals.json"), str(out),
                                                 str(d / "regime.json"), str(d / "commentary.json"),
                                                 str(d / "stats.json"), str(d / "review.json")]):
                build_report.main()
            data = json.loads((out / "api.json").read_text(encoding="utf-8"))
            html = (out / "index.html").read_text(encoding="utf-8")
            self.assertEqual(data["status"], "degraded")
            self.assertEqual(data["coverage"]["review_coverage"], 0.5)
            self.assertIn("数据不完整", html)
            self.assertIn("空仓观察", html)

    def test_dropped_symbols_do_not_degrade_coverage(self):
        coverage = build_report._coverage([], None, {"review": {
            "emitted": 68, "scored": 63, "unscorable": 5,
        }})
        self.assertEqual(coverage["review_scorable"], 63)
        self.assertEqual(coverage["review_coverage"], 1.0)
        self.assertFalse(coverage["degraded"])

    def test_coverage_never_exceeds_one(self):
        coverage = build_report._coverage([], None, {"review": {
            "emitted": 10, "scored": 10, "unscorable": 1,
        }})
        self.assertEqual(coverage["review_coverage"], 1.0)

    def test_regime_card_shows_liquidity_as_context_only(self):
        card = build_report.regime_card({"markets": {"港股": {
            "regime": "bear", "suggested_exposure": 0, "data_date": "2026-12-15",
            "liquidity": {"data_date": "2026-12-15", "hibor_1m": 3.74482,
                          "hibor_1m_change": 0.03232, "aggregate_balance_hkd_mn": 54065},
        }}})
        self.assertIn("流动性（不参与仓位）", card)
        self.assertIn("1个月HIBOR 3.74%", card)
        self.assertIn("总结余 540.6亿港元", card)

    def test_details_and_ai_commentary_start_collapsed(self):
        rows = [{"stock_code": "X", "direction": "UP", "trend_gap": 0.1,
                 "bullish_details": [{"text": "均线多头", "key": "ma", "importance": 3}]}]
        html = build_report.build(rows, "2026-12-14 16:00", "2026-12-15",
                                  commentary={"text": "test", "model": "m"})
        self.assertIn("<details><summary>均线多头</summary>", html)
        self.assertIn("AI 市场点评（可选）", html)
        self.assertIn("<details class='card'", html)

    def test_decision_research_card_and_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            signals = d / "signals.json"
            signals.write_text(json.dumps([{
                "stock_code": "0700.HK", "stock_name": "腾讯控股", "direction": "UP",
            }]), encoding="utf-8")
            decisions = d / "decisions.json"
            decisions.write_text(json.dumps({
                "model": "decider:free", "session": "2026-12-18", "items": [{
                    "code": "0700.HK", "direction": "UP", "probability_up": 0.8,
                    "target_date": "2026-12-21",
                }],
            }), encoding="utf-8")
            stats = d / "decision_stats.json"
            stats.write_text(json.dumps({
                "min_samples": 30, "indicators": {"_decider": {"h1": {
                    "n": 30, "hit_rate": 0.6, "edge_vs_best_baseline": 0.05, "sessions": 3,
                    "hit_rate_ci95": [0.45, 0.75],
                }}},
            }), encoding="utf-8")
            news = d / "news_decisions.json"
            news.write_text(json.dumps({"items": [{
                "date": "2026-12-18", "code": "0700.HK", "source": "cninfo",
                "title": "<script>alert(1)</script> 回购公告", "material": True,
                "material_probability": 0.9, "impact": "positive",
            }]}), encoding="utf-8")
            quality = d / "decision_quality.json"
            quality.write_text(json.dumps({"evaluated": 12}), encoding="utf-8")
            brief = d / "risk_brief.json"
            brief.write_text(json.dumps({
                "schema_version": "grounded-risk-brief-v1",
                "prompt_sha256": "a" * 64, "items": [],
            }), encoding="utf-8")
            context = d / "market_context.json"
            context.write_text(json.dumps({
                "schema_version": "market-context-v1",
                "data_coverage": {"external_markets": {"expected": 11, "returned": 11}},
            }), encoding="utf-8")
            out = d / "site"
            argv = ["build_report.py", str(signals), str(out)]
            argv += [str(d / f"missing-{i}.json") for i in range(7)]
            argv += [str(decisions), str(stats), str(news), str(quality), str(brief), str(context)]
            with mock.patch.object(sys, "argv", argv):
                build_report.main()
            page = (out / "index.html").read_text(encoding="utf-8")
            api = json.loads((out / "api.json").read_text(encoding="utf-8"))
        self.assertIn("AI 决策研究（影子）", page)
        self.assertIn("影子 1 条", page)
        self.assertIn("累计已评分 30 条", page)
        self.assertIn("命中率 60.0%", page)
        self.assertIn("95%CI 45%–75%", page)
        self.assertIn("cninfo", page)
        self.assertIn("相对最好恒定基线 +5.0%", page)
        self.assertIn("腾讯控股", page)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt; 回购公告", page)
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertEqual(api["decisions"]["model"], "decider:free")
        self.assertEqual(api["decision_stats"]["indicators"]["_decider"]["h1"]["n"], 30)
        self.assertEqual(len(api["news_decisions"]["items"]), 1)
        self.assertEqual(api["decision_quality"]["evaluated"], 12)
        self.assertEqual(api["risk_brief"]["prompt_sha256"], "a" * 64)
        self.assertEqual(api["market_context"]["schema_version"], "market-context-v1")
        self.assertEqual(api["market_context"]["data_coverage"]["external_markets"]["returned"], 11)

    def test_decision_research_pending_sample_progress(self):
        decisions = {"model": "m", "session": "2026-12-18", "items": [{
            "code": "X", "direction": "DOWN", "probability_up": 0.4,
            "target_date": "2026-12-21",
        }]}
        card = build_report.decision_research_card(
            decisions, {"min_samples": 30, "indicators": {}}, None, [],
        )
        self.assertIn("累计已评分 0 条", card)
        self.assertNotIn("0/30", card)
        self.assertIn("样本不足或尚未到期", card)
        self.assertIn("不是已验证胜率", card)

    def test_shadow_card_lists_actual_per_item_models(self):
        decisions = {
            "model": "minimax:DeepSeek-Flash", "session": "2026-12-23", "items": [
                {"code": "A", "direction": "UP", "probability_up": 0.53,
                 "model": "minimax:DeepSeek-Flash"},
                {"code": "B", "direction": "DOWN", "probability_up": 0.42,
                 "model": "deepseek:deepseek-flash"},
            ],
        }
        card = build_report.decision_research_card(decisions, None, None, [])
        self.assertIn("minimax:DeepSeek-Flash（1 条）、deepseek:deepseek-flash（1 条）", card)

    def test_legend_documents_baseline_override_and_session_gate(self):
        page = build_report.build(
            [{"stock_code": "X", "direction": "UP", "trend_gap": 0.05}],
            "2026-12-24 08:00", "2026-12-24",
            signal_stats={"min_samples": 30, "min_sessions": 10,
                          "live_indicators": {"ma": {"h1": {
                              "n": 90, "hit_rate": None, "sessions": 3,
                          }}}},
        )
        self.assertIn("无论命中率多少一律为低", page)
        self.assertIn("样本 ≥30 条且 ≥10 个信号日", page)
        short = build_report.hit_rate_str(
            {"min_samples": 30, "min_sessions": 10, "live_indicators": {
                "ma": {"h1": {"n": 90, "hit_rate": None, "sessions": 3}},
            }}, "ma",
        )
        self.assertIn("仅 3 个信号日，不足 10 个", short)
        self.assertIn("暂不给命中率", short)

    def test_sort_targets_signals_table_not_the_first_card_table(self):
        rows = [{"stock_code": "X", "direction": "UP", "trend_gap": 0.1}]
        review = {"review": {"date": "2026-12-14", "n": 1, "hits": 1,
                             "rows": [{"code": "X", "predicted": 1, "actual": 0.01,
                                       "hit": True}]}}
        html = build_report.build(rows, "2026-12-15 08:00", "2026-12-16", review=review)
        self.assertIn("<table id='signals'>", html)
        self.assertIn("getElementById('signals')", html)
        # The review card really does emit a table before the signals table.
        self.assertLess(html.index("<table"), html.index("<table id='signals'>"))

    def test_strength_card_ranks_by_score_and_marks_daily_direction_research(self):
        rows = [
            {"stock_code": "A", "stock_name": "甲", "direction": "UP", "trend_gap": 0.02,
             "momentum_20d": 0.03, "bullish_factors": ["均线多头"]},
            {"stock_code": "B", "stock_name": "乙", "direction": "DOWN", "trend_gap": 0.10,
             "momentum_20d": 0.08, "bullish_factors": ["<b>放量</b>"]},
        ]
        page = build_report.build(rows, "2026-12-22 08:00", "2026-12-23")
        self.assertIn("20 日相对强弱排名", page)
        self.assertIn("1 日看涨/看跌仅作研究口径", page)
        # Scope to the strength card: the focus card above it orders by attention
        # tier (risk first), not by score.
        strength = page[page.index("20 日相对强弱排名"):]
        self.assertLess(strength.index(">乙<"), strength.index(">甲<"))  # higher score ranks first
        self.assertIn("&lt;b&gt;放量&lt;/b&gt;", page)

    def test_partial_shadow_run_discloses_sample_size(self):
        decisions = {"model": "m", "session": "2026-12-18", "sampled": 30, "items": [{
            "code": "X", "direction": "UP", "probability_up": 0.6, "target_date": "2026-12-21",
        }]}
        card = build_report.decision_research_card(decisions, None, None, [])
        self.assertIn("影子 1/30 条", card)
        self.assertIn("抽样 30 条中作答 1 条", card)
    def test_multi_horizon_ablation_quality_and_grounded_brief_render(self):
        decisions = {"model": "m", "session": "2026-12-29", "items": [{
            "code": "0100.HK", "experiment_arm": "risk", "probability_up": 0.4,
            "direction": "DOWN", "target_date": "2026-12-30",
            "horizons": {"h5": {"probability_up": 0.45, "direction": "DOWN",
                                 "target_date": "2027-01-06"}},
        }]}
        stats = {"min_samples": 30, "min_sessions": 10, "indicators": {
            "_decider": {"h1": {"n": 40, "sessions": 12, "hit_rate": 0.52}},
            "_decider_5d": {"h5": {"n": 35, "sessions": 11, "hit_rate": 0.55}},
            "_decider_risk_5d": {"h5": {"n": 18, "sessions": 11}},
        }}
        quality = {"quality": {
            "overall": {"h1": {
                "n": 40, "sessions": 12, "brier": 0.21, "baseline_brier": 0.25,
                "calibration": [{"bin": "≥70%", "n": 12, "mean_probability_up": 0.75,
                                  "actual_up_rate": 0.67}],
                "abstention": [{"threshold": 0.1, "n": 35, "sessions": 12,
                                 "coverage": 0.875, "direction_hit_rate": 0.57}],
            }},
            "risk": {"h5": {
                "n": 35, "sessions": 11, "brier": 0.2, "baseline_brier": 0.25,
                "brier_skill": 0.2,
            }},
        }}
        brief = {"items": [{"code": "0100.HK", "analysis": "中期趋势与短期形态冲突。",
                             "watch": "观察收盘支撑。", "citations": ["2026-12-29｜公司公告"]}]}
        card = build_report.decision_research_card(
            decisions, stats, None, [], quality, brief,
        )
        for text in ("5 日累计已评分 35 条", "风险增强组", "Brier 0.200 / 基准 0.250",
                     "技巧 +20.0%", "1日概率校准与弃权研究", "|P−0.5| ≥ 0.1",
                     "公告 × 形态风险简报", "2026-12-29｜公司公告"):
            self.assertIn(text, card)


class TestStaleAnchor(unittest.TestCase):
    def test_lagging_rows_marked_against_freshest(self):
        rows = [
            {"stock_code": "A", "stock_name": "甲", "direction": "UP", "confidence": 0.6,
             "prediction_date": "2026-12-09", "target_date": "2026-12-10",
             "trend_gap": 0.1, "trend_ma50": "up"},
            {"stock_code": "B", "stock_name": "乙", "direction": "UP", "confidence": 0.6,
             "prediction_date": "2026-12-07", "target_date": "2026-12-08",
             "trend_gap": 0.05, "trend_ma50": "up"},
        ]
        html = build_report.build(rows, "2026-12-09 10:00", "2026-12-10",
                                  reference="2026-12-09")
        self.assertIn("（滞后）", html)


if __name__ == "__main__":
    unittest.main()
