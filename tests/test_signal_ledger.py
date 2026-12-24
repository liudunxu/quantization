"""Signal ledger: immutable opinions, derived hit rates, sample-size gate."""

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.signal_ledger import (
    aggregate,
    append_opinions,
    by_market_regime,
    evaluate,
    load_opinions,
    opinions_from_signals,
)


class TestAggregate(unittest.TestCase):
    def test_zero_return_is_a_miss(self):
        recs = [("ma", 5, 1, 0.0)] * 30
        self.assertEqual(aggregate(recs)["ma"]["h5"]["hit_rate"], 0.0)

    def test_direction_must_match(self):
        recs = [("ma", 5, 1, 0.02)] * 20 + [("ma", 5, 1, -0.02)] * 10
        self.assertEqual(aggregate(recs)["ma"]["h5"]["hit_rate"], round(20 / 30, 4))

    def test_hit_rate_includes_wilson_interval(self):
        recs = [("ma", 1, 1, 0.02)] * 50 + [("ma", 1, 1, -0.02)] * 50
        entry = aggregate(recs)["ma"]["h1"]
        self.assertEqual(entry["hit_rate"], 0.5)
        self.assertAlmostEqual(entry["hit_rate_ci95"][0], 0.404, places=3)
        self.assertAlmostEqual(entry["hit_rate_ci95"][1], 0.596, places=3)
        recs = [("rsi", 1, 1, 0.02)] * 29
        self.assertIsNone(aggregate(recs)["rsi"]["h1"]["hit_rate_ci95"])

    def test_rate_hidden_below_min_samples(self):
        recs = [("rsi", 5, 1, 0.02)] * 29
        entry = aggregate(recs)["rsi"]["h5"]
        self.assertEqual(entry["n"], 29)
        self.assertIsNone(entry["hit_rate"])
    def test_session_gate_hides_rate_when_few_signal_dates(self):
        # 90 opinions look large, but coming from only 3 correlated signal days
        # they must not be published under the default gate.
        recs = []
        for i in range(3):
            date = f"2026-01-0{i + 1}"
            recs += [("ma", 1, 1, 0.02, date)] * 20 + [("ma", 1, 1, -0.02, date)] * 10
        entry = aggregate(recs)["ma"]["h1"]
        self.assertEqual(entry["n"], 90)
        self.assertEqual(entry["sessions"], 3)
        self.assertIsNone(entry["hit_rate"])
        self.assertIsNone(entry["hit_rate_ci95"])
        relaxed = aggregate(recs, min_sessions=3)["ma"]["h1"]
        self.assertEqual(relaxed["hit_rate"], round(2 / 3, 4))

    def test_interval_uses_cluster_robust_date_dispersion(self):
        from scripts.signal_ledger import _wilson_ci
        # 20 dates x 40 opinions: 10 dates all hit, 10 dates all miss. The pooled
        # rate is 50%, and the day-level disagreement gives a wide interval.
        recs = []
        for i in range(20):
            date = f"2026-01-{i + 1:02d}"
            ret = 0.02 if i % 2 == 0 else -0.02
            recs += [("ma", 1, 1, ret, date)] * 40
        entry = aggregate(recs)["ma"]["h1"]
        self.assertEqual(entry["n"], 800)
        self.assertEqual(entry["sessions"], 20)
        self.assertEqual(entry["hit_rate"], 0.5)
        lo, hi = entry["hit_rate_ci95"]
        pooled = _wilson_ci(400, 800)
        self.assertLess(lo, 0.32)
        self.assertGreater(hi, 0.68)
        self.assertGreater(hi - lo, 3 * (pooled[1] - pooled[0]))

    def test_identical_daily_hit_rates_give_tight_cluster_interval(self):
        # Every date has exactly half hits: date-level variation is zero, unlike
        # plugging pooled p into a Wilson formula with n=sessions.
        recs = []
        for i in range(20):
            date = f"2026-01-{i + 1:02d}"
            recs += [("ma", 1, 1, 0.02, date)] * 20 + [("ma", 1, 1, -0.02, date)] * 20
        entry = aggregate(recs)["ma"]["h1"]
        self.assertEqual(entry["hit_rate_ci95"], [0.5, 0.5])

    def test_records_without_dates_fall_back_to_opinion_count(self):
        recs = [("ma", 1, 1, 0.02)] * 50 + [("ma", 1, 1, -0.02)] * 50
        entry = aggregate(recs)["ma"]["h1"]
        self.assertIsNone(entry["sessions"])
        self.assertAlmostEqual(entry["hit_rate_ci95"][0], 0.404, places=3)

    def test_edge_is_measured_against_best_constant_baseline(self):
        recs = [("ma", 1, 1, 0.02)] * 10 + [("ma", 1, 1, -0.02)] * 20
        entry = aggregate(recs)["ma"]["h1"]
        self.assertEqual(entry["hit_rate"], round(10 / 30, 4))
        self.assertEqual(entry["best_baseline"], round(20 / 30, 4))
        self.assertEqual(entry["edge_vs_best_baseline"], round(-10 / 30, 4))


class TestEvaluate(unittest.TestCase):
    def test_scores_completed_windows_only(self):
        dates = pd.bdate_range("2026-01-01", periods=12)
        closes = {"X": pd.Series(range(100, 112), index=dates, dtype=float)}
        opinions = [{"date": dates[0].strftime("%Y-%m-%d"), "code": "X",
                     "indicator": "ma", "direction": 1},
                    {"date": dates[-1].strftime("%Y-%m-%d"), "code": "X",
                     "indicator": "ma", "direction": 1}]
        recs = list(evaluate(opinions, closes, horizons=(5,)))
        self.assertEqual(len(recs), 1)  # the last date has no forward window yet
        key, h, direction, ret, scored_on, _ = recs[0]
        self.assertEqual((key, h, direction), ("ma", 5, 1))
        self.assertAlmostEqual(ret, 105 / 100 - 1)

    def test_missing_signal_date_is_not_padded(self):
        dates = pd.bdate_range("2026-01-01", periods=4)
        closes = {"X": pd.Series(range(100, 104), index=dates, dtype=float)}
        opinions = [{"date": "2026-01-03", "code": "X",
                     "indicator": "ma", "direction": 1}]
        self.assertEqual(list(evaluate(opinions, closes, horizons=(1,))), [])


class TestLedgerIO(unittest.TestCase):
    def test_append_is_deduped_and_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ledger.jsonl"
            r = {"date": "2026-12-08", "code": "X", "indicator": "ma", "direction": 1}
            self.assertEqual(append_opinions([r], p), 1)
            self.assertEqual(append_opinions([r, dict(r, indicator="rsi")], p), 1)
            self.assertEqual(len(load_opinions(p)), 2)

    def test_opinions_from_signal_details(self):
        rows = [{"prediction_date": "2026-12-08", "stock_code": "X",
                 "bullish_details": [{"key": "ma"}],
                 "bearish_details": [{"key": "rsi"}, {"text": "no key"}]}]
        ops = opinions_from_signals(rows)
        self.assertEqual([(o["indicator"], o["direction"]) for o in ops],
                         [("ma", 1), ("rsi", -1)])
    def test_neutral_headline_does_not_record_ma50_fallback(self):
        rows = [{"prediction_date": "2026-12-08", "stock_code": "X",
                 "direction": "NEUTRAL", "trend_ma50": "up"}]
        self.assertEqual(opinions_from_signals(rows), [])


class TestReportHitRate(unittest.TestCase):
    def test_rate_shown_only_above_gate(self):
        from scripts.build_report import hit_rate_str
        stats = {"live_indicators": {
            "ma": {"h1": {"n": 120, "hit_rate": 0.58}},
            "rsi": {"h1": {"n": 12, "hit_rate": None}},
        }}
        self.assertIn("58%", hit_rate_str(stats, "ma"))
        self.assertIn("n=120", hit_rate_str(stats, "ma"))
        self.assertIn("不足 30", hit_rate_str(stats, "rsi"))
        self.assertEqual(hit_rate_str(stats, "unknown"), "")
        self.assertEqual(hit_rate_str(None, "ma"), "")
    def test_live_measurements_override_replay_pool(self):
        from scripts.build_report import hit_rate_str, importance_tier
        stats = {
            "indicators": {"ma": {"h1": {"n": 1000, "hit_rate": 0.58}}},
            "live_indicators": {"ma": {"h1": {"n": 100, "hit_rate": 0.42}}},
        }
        self.assertEqual(importance_tier(stats, "ma", 3), (1, True))
        self.assertIn("42%", hit_rate_str(stats, "ma"))
        self.assertIn("实时记录", hit_rate_str(stats, "ma"))
    def test_legacy_replay_pool_is_not_mislabeled_as_live(self):
        from scripts.build_report import hit_rate_str, importance_tier
        stats = {"indicators": {"ma": {"h1": {"n": 1000, "hit_rate": 0.58}}}}
        self.assertEqual(hit_rate_str(stats, "ma"), "")
        self.assertEqual(importance_tier(stats, "ma", 3), (3, False))
    def test_live_only_note_does_not_imply_replay_is_empty(self):
        from scripts.build_report import ledger_note
        note = ledger_note({"scope": "live", "sources": {"live": 2}})
        self.assertIn("只统计实时", note)
        self.assertIn("回放不参与每日更新", note)
    def test_hit_rate_string_shows_confidence_interval(self):
        from scripts.build_report import hit_rate_str
        stats = {"live_indicators": {"ma": {"h1": {
            "n": 100, "hit_rate": 0.58, "hit_rate_ci95": [0.5, 0.65],
        }}}}
        text = hit_rate_str(stats, "ma")
        self.assertIn("95%CI", text)
        self.assertIn("50%–65%", text)


class TestImportanceTier(unittest.TestCase):
    def test_measured_rate_overrides_heuristic(self):
        from scripts.build_report import importance_tier
        stats = {"live_indicators": {
            "ma": {"h1": {"n": 100, "hit_rate": 0.505}},   # heuristic 3 -> mid
            "atr": {"h1": {"n": 100, "hit_rate": 0.567}},  # heuristic 2 -> high
            "volume": {"h1": {"n": 100, "hit_rate": 0.424}},  # -> low
            "rsi": {"h1": {"n": 10, "hit_rate": None}},
        }}
        self.assertEqual(importance_tier(stats, "ma", 3), (2, True))
        self.assertEqual(importance_tier(stats, "atr", 2), (3, True))
        self.assertEqual(importance_tier(stats, "volume", 2), (1, True))
        self.assertEqual(importance_tier(stats, "rsi", 1), (1, False))
        self.assertEqual(importance_tier(None, "ma", 3), (3, False))
    def test_negative_baseline_edge_forces_low_importance(self):
        from scripts.build_report import importance_tier
        stats = {"live_indicators": {"ma": {"h1": {
            "n": 100, "hit_rate": 0.58, "edge_vs_best_baseline": -0.1,
        }}}}
        self.assertEqual(importance_tier(stats, "ma", 3), (1, True))


class TestReview(unittest.TestCase):
    def test_scores_previous_session_only(self):
        from scripts.review import build_review
        dates = pd.bdate_range("2026-01-01", periods=6)
        closes = {"X": pd.Series([100, 102, 101, 103, 104, 105], index=dates, dtype=float),
                  "Y": pd.Series([100, 99, 98, 97, 96, 95], index=dates, dtype=float)}
        d = dates[3].strftime("%Y-%m-%d")
        ops = [{"date": d, "code": "X", "indicator": "_trend", "direction": 1},
               {"date": d, "code": "Y", "indicator": "_trend", "direction": 1},
               {"date": d, "code": "X", "indicator": "ma", "direction": 1},
               {"date": dates[5].strftime("%Y-%m-%d"), "code": "X",
                "indicator": "_trend", "direction": 1}]
        r = build_review(ops, closes)
        self.assertEqual(r["date"], d)          # latest _trend date, not the last bar
        self.assertEqual(r["n"], 2)             # indicator opinions excluded
        self.assertEqual(r["hits"], 1)          # X up (hit), Y down (miss)
        self.assertEqual(r["hit_rate"], 0.5)
        self.assertEqual(r["emitted"], 2)
        self.assertEqual(r["scored"], 2)
        self.assertEqual(r["missing"], 0)

    def test_execution_uses_next_open_and_a_share_t_plus_one(self):
        from scripts.review import build_review
        dates = pd.bdate_range("2026-01-01", periods=6)
        bars = {"X.SH": pd.DataFrame({
            "open": [100, 101, 102, 103, 104, 105],
            "close": [100, 102, 101, 103, 104, 105],
        }, index=dates, dtype=float)}
        ops = [{"date": dates[2].strftime("%Y-%m-%d"), "code": "X.SH",
                "indicator": "_trend", "direction": 1, "source": "live"}]
        r = build_review(ops, bars, cost_bps=20)
        row = r["rows"][0]
        self.assertEqual(row["entry_date"], dates[3].strftime("%Y-%m-%d"))
        self.assertEqual(row["exit_date"], dates[4].strftime("%Y-%m-%d"))
        self.assertAlmostEqual(row["gross_return"], 104 / 103 - 1)
        self.assertAlmostEqual(row["net_return"], 104 / 103 - 1 - 0.002)
        self.assertEqual(r["execution"]["n"], 1)
        self.assertAlmostEqual(r["execution"]["mean_net_return"], 104 / 103 - 1 - 0.002)
        self.assertAlmostEqual(r["execution"]["median_net_return"], 104 / 103 - 1 - 0.002)
        self.assertEqual(r["execution"]["sessions"], 1)
        self.assertAlmostEqual(r["execution"]["mean_session_net_return"],
                               104 / 103 - 1 - 0.002)
        from scripts.build_report import review_card
        card = review_card({"review": r})
        self.assertIn("可执行模拟 1 笔", card)
        self.assertIn("扣 20bp", card)
        self.assertIn("1 个信号日", card)
        self.assertIn("a_share 1 笔/1 日", card)
        self.assertIn("研究门槛未通过", card)

    def test_down_call_is_not_counted_as_short_profit(self):
        from scripts.review import build_review
        dates = pd.bdate_range("2026-01-01", periods=5)
        bars = {"X.SH": pd.DataFrame({
            "open": [100, 100, 100, 100, 100],
            "close": [100, 100, 100, 100, 100],
        }, index=dates, dtype=float)}
        ops = [{"date": dates[1].strftime("%Y-%m-%d"), "code": "X.SH",
                "indicator": "_trend", "direction": -1, "source": "live"}]
        r = build_review(ops, bars)
        self.assertIsNone(r["rows"][0]["net_return"])
        self.assertEqual(r["execution"]["n"], 0)

    def test_nan_outcome_is_missing_not_a_down_hit(self):
        from scripts.review import build_review
        dates = pd.bdate_range("2026-01-01", periods=5)
        bars = {"X.SH": pd.DataFrame({
            "open": [100, 100, 100, 100, 100],
            "close": [100, 100, float("nan"), 100, 100],
        }, index=dates, dtype=float)}
        ops = [{"date": dates[1].strftime("%Y-%m-%d"), "code": "X.SH",
                "indicator": "_trend", "direction": -1, "source": "live"}]
        self.assertIsNone(build_review(ops, bars))

    def test_review_card_accepts_legacy_execution_payload(self):
        from scripts.build_report import review_card
        review = {"date": "2026-01-05", "n": 1, "hits": 1, "hit_rate": 1.0,
                  "rows": [], "execution": {
                      "n": 1, "cost_bps": 20, "mean_gross_return": 0.01,
                      "mean_net_return": 0.008,
                      "by_market": {"hk": {"n": 1, "mean_gross_return": 0.01,
                                           "mean_net_return": 0.008}},
                  }}
        card = review_card({"review": review})
        self.assertIn("平均净收益 +0.80%", card)
        self.assertIn("hk 1 笔，净 +0.80%", card)

    def test_execution_summary_weights_each_session_equally(self):
        from scripts.review import _execution_summary
        calls = [
            {"date": "2026-01-05", "code": "X", "direction": 1, "source": "live"},
            {"date": "2026-01-05", "code": "Y", "direction": 1, "source": "live"},
            {"date": "2026-01-06", "code": "X", "direction": 1, "source": "live"},
        ]
        returns = [
            {"gross_return": 0.102, "net_return": 0.10},
            {"gross_return": -0.098, "net_return": -0.10},
            {"gross_return": 0.202, "net_return": 0.20},
        ]
        with mock.patch("scripts.review._execution", side_effect=returns):
            summary = _execution_summary(calls, {"X": object(), "Y": object()}, 20)
        self.assertEqual(summary["n"], 3)
        self.assertEqual(summary["sessions"], 2)
        self.assertAlmostEqual(summary["mean_net_return"], 0.2 / 3)
        self.assertAlmostEqual(summary["mean_session_net_return"], 0.10)
        self.assertAlmostEqual(summary["median_net_return"], 0.10)
        self.assertEqual(summary["positive_sessions"], 1)
        self.assertFalse(summary["sample_ready"])
        self.assertTrue(summary["session_returns_positive"])
        self.assertFalse(summary["research_gate_pass"])

    def test_research_gate_requires_enough_sessions_and_positive_returns(self):
        from scripts.review import _execution_summary
        dates = pd.bdate_range("2026-01-01", periods=10).strftime("%Y-%m-%d")
        calls = [{"date": date, "code": "X", "direction": 1, "source": "live"}
                 for date in dates for _ in range(3)]
        with mock.patch("scripts.review._execution",
                        side_effect=lambda *_args: {"gross_return": 0.012, "net_return": 0.01}):
            summary = _execution_summary(calls, {"X": object()}, 20)
        self.assertEqual(summary["n"], 30)
        self.assertEqual(summary["sessions"], 10)
        self.assertTrue(summary["sample_ready"])
        self.assertTrue(summary["session_returns_positive"])
        self.assertTrue(summary["research_gate_pass"])

    def test_no_calls_returns_none(self):
        from scripts.review import build_review
        self.assertIsNone(build_review([], {}))

    def test_rolling_summary_covers_recent_scorable_dates(self):
        from scripts.review import build_review
        dates = pd.bdate_range("2026-01-01", periods=8)
        closes = {"X": pd.Series([100, 101, 102, 103, 104, 105, 106, 107],
                                  index=dates, dtype=float)}
        ops = [{"date": dates[i].strftime("%Y-%m-%d"), "code": "X",
                "indicator": "_trend", "direction": 1} for i in (1, 3, 5)]
        with mock.patch("scripts.scan.load_watchlist", return_value=["X"]):
            r = build_review(ops, closes)
        self.assertEqual(r["date"], dates[5].strftime("%Y-%m-%d"))
        self.assertEqual([x["date"] for x in r["rolling"]],
                         [dates[i].strftime("%Y-%m-%d") for i in (5, 3, 1)])
        self.assertEqual(r["rolling_summary"]["days"], 3)
        self.assertEqual(r["rolling_summary"]["n"], 3)
        self.assertEqual(r["rolling_summary"]["hits"], 3)
        self.assertEqual(r["unscorable"], 0)

    def test_dropped_symbol_is_reported_apart_from_missing_data(self):
        from scripts.review import build_review
        dates = pd.bdate_range("2026-01-01", periods=4)
        # Y left the watchlist, so its bars are never refreshed again.
        closes = {"X": pd.Series([100, 101, 102, 103], index=dates, dtype=float)}
        d = dates[1].strftime("%Y-%m-%d")
        ops = [{"date": d, "code": "X", "indicator": "_trend", "direction": 1},
               {"date": d, "code": "Y", "indicator": "_trend", "direction": 1}]
        with mock.patch("scripts.scan.load_watchlist", return_value=["X"]):
            r = build_review(ops, closes)
        self.assertEqual(r["emitted"], 2)
        self.assertEqual(r["scored"], 1)
        self.assertEqual(r["missing"], 1)
        self.assertEqual(r["unscorable"], 1)
        self.assertEqual(r["rolling_summary"]["unscorable"], 1)

    def test_delisted_symbol_that_still_has_bars_is_not_unscorable(self):
        from scripts.review import build_review
        dates = pd.bdate_range("2026-01-01", periods=4)
        closes = {"X": pd.Series([100, 101, 102, 103], index=dates, dtype=float),
                  "Y": pd.Series([100, 99, 98, 97], index=dates, dtype=float)}
        d = dates[1].strftime("%Y-%m-%d")
        ops = [{"date": d, "code": "X", "indicator": "_trend", "direction": 1},
               {"date": d, "code": "Y", "indicator": "_trend", "direction": 1}]
        with mock.patch("scripts.scan.load_watchlist", return_value=["X"]):
            r = build_review(ops, closes)
        self.assertEqual(r["scored"], 2)
        self.assertEqual(r["unscorable"], 0)
        self.assertEqual(r["rolling_summary"]["unscorable"], 0)


class TestLiveOnlyStats(unittest.TestCase):
    def test_daily_live_only_stats_do_not_load_or_score_replay(self):
        from scripts import signal_ledger as sl
        dates = pd.bdate_range("2026-01-01", periods=3)
        live = {"date": dates[0].strftime("%Y-%m-%d"), "code": "X",
                "indicator": "ma", "direction": 1, "source": "live"}
        bars = pd.DataFrame({"date": dates, "close": [100.0, 110.0, 120.0]})
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(sl, "load_opinions", return_value=[live]) as load, \
             mock.patch.object(sl, "fetch_stock_data", return_value=bars):
            out = Path(tmp) / "stats.json"
            sl.cmd_stats(argparse.Namespace(out=str(out), days=400, live_only=True))
            payload = json.loads(out.read_text(encoding="utf-8"))
        load.assert_called_once_with(source="live")
        self.assertEqual(payload["scope"], "live")
        self.assertEqual(payload["opinions"], 1)
        self.assertEqual(payload["sources"], {"live": 1})
        self.assertEqual(payload["indicators"]["ma"]["h1"]["n"], 1)
        self.assertEqual(payload["live_indicators"], payload["indicators"])

    def test_shadow_stats_are_separate_from_live_indicators(self):
        from scripts import signal_ledger as sl
        dates = pd.bdate_range("2026-01-01", periods=3)
        shadow = {"date": dates[0].strftime("%Y-%m-%d"), "code": "X",
                  "indicator": "_decider", "direction": 1, "source": "shadow"}
        bars = pd.DataFrame({"date": dates, "close": [100.0, 110.0, 120.0]})
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(sl, "load_opinions", return_value=[shadow]) as load, \
             mock.patch.object(sl, "fetch_stock_data", return_value=bars):
            out = Path(tmp) / "stats.json"
            sl.cmd_stats(argparse.Namespace(out=str(out), days=400, live_only=False,
                                            source="shadow"))
            payload = json.loads(out.read_text(encoding="utf-8"))
        load.assert_called_once_with(source="shadow")
        self.assertEqual(payload["scope"], "shadow")
        self.assertEqual(payload["indicators"]["_decider"]["h1"]["n"], 1)
        self.assertEqual(payload["live_indicators"], {})


class TestMigrate(unittest.TestCase):
    def _ledger(self, tmp):
        p = Path(tmp) / "ledger.jsonl"
        rows = [
            {"date": "2026-12-07", "code": "X", "indicator": "_trend",
             "direction": 1, "source": "live"},
            {"date": "2026-12-08", "code": "X", "indicator": "_trend",
             "direction": -1, "source": "live"},
            {"date": "2026-12-08", "code": "X", "indicator": "ma",
             "direction": 1, "source": "replay"},
        ]
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    @staticmethod
    def _args(path, source="live", dry_run=False):
        return argparse.Namespace(path=str(path), source=source, dry_run=dry_run)

    def test_refuses_without_supabase(self):
        from scripts import signal_ledger as sl
        with tempfile.TemporaryDirectory() as tmp:
            p = self._ledger(tmp)
            with mock.patch.object(sl, "_use_supabase", return_value=False), \
                 self.assertRaises(SystemExit):
                sl.cmd_migrate(self._args(p))

    def test_writes_only_unseen_rows_of_the_requested_source(self):
        from scripts import signal_ledger as sl
        with tempfile.TemporaryDirectory() as tmp:
            p = self._ledger(tmp)
            stored = [{"date": "2026-12-07", "code": "X", "indicator": "_trend",
                       "direction": 1}]
            with mock.patch.object(sl, "_use_supabase", return_value=True), \
                 mock.patch("src.data_providers.supabase_store.get_rows",
                            return_value=stored), \
                 mock.patch("src.data_providers.supabase_store.upsert_rows",
                            return_value=1) as up:
                sl.cmd_migrate(self._args(p))
            written = up.call_args[0][1]
            self.assertEqual([(r["date"], r["indicator"]) for r in written],
                             [("2026-12-08", "_trend")])

    def test_dry_run_writes_nothing(self):
        from scripts import signal_ledger as sl
        with tempfile.TemporaryDirectory() as tmp:
            p = self._ledger(tmp)
            with mock.patch.object(sl, "_use_supabase", return_value=True), \
                 mock.patch("src.data_providers.supabase_store.get_rows", return_value=[]), \
                 mock.patch("src.data_providers.supabase_store.upsert_rows") as up:
                sl.cmd_migrate(self._args(p, dry_run=True))
            self.assertFalse(up.called)


class TestBackfillScope(unittest.TestCase):
    @staticmethod
    def _args(**kw):
        base = {"days": 250, "max_stocks": 60, "market": "hk", "purge": False}
        base.update(kw)
        return argparse.Namespace(**base)

    def test_market_of(self):
        from scripts.signal_ledger import _market_of
        self.assertEqual(
            [_market_of(c) for c in ("0700.HK", "600900.SH", "000001.SZ", "AAPL")],
            ["hk", "a_share", "a_share", "us"])

    def test_purge_requires_supabase(self):
        from scripts import signal_ledger as sl
        with mock.patch.object(sl, "_use_supabase", return_value=False), \
             self.assertRaises(SystemExit):
            sl.cmd_backfill(self._args(purge=True))

    def test_market_filter_skips_the_cap_and_purges_replay_only(self):
        from scripts import signal_ledger as sl
        with mock.patch("scripts.scan.load_watchlist",
                        return_value=["000001.SZ", "0700.HK", "AAPL"]), \
             mock.patch.object(sl, "_use_supabase", return_value=True), \
             mock.patch("src.data_providers.supabase_store.delete_rows",
                        return_value=[{"date": "2026-12-08"}]) as dele, \
             mock.patch("src.features.technical.TechnicalFeatures"), \
             mock.patch("src.predictors.technical_signals.TechnicalSignalGenerator"), \
             mock.patch.object(sl, "fetch_stock_data", return_value=None):
            sl.cmd_backfill(self._args(max_stocks=1, market="hk", purge=True))
        self.assertEqual([c[0][1] for c in dele.call_args_list],
                         ["?code=eq.0700.HK&source=eq.replay"])


class TestSupabaseBackend(unittest.TestCase):
    def test_ledger_uses_supabase_when_configured(self):
        from scripts import signal_ledger as sl
        rec = {"date": "2026-12-08", "code": "X", "indicator": "ma", "direction": 1}
        with mock.patch.object(sl, "_use_supabase", return_value=True), \
             mock.patch("src.data_providers.supabase_store.get_rows", return_value=[rec]), \
             mock.patch("src.data_providers.supabase_store.upsert_rows", return_value=1) as up:
            self.assertEqual(sl.append_opinions([rec]), 0)  # deduped against stored
            self.assertEqual(sl.append_opinions([dict(rec, indicator="rsi")]), 1)
            self.assertTrue(up.called)
    def test_live_only_load_filters_on_the_server(self):
        from scripts import signal_ledger as sl
        with mock.patch.object(sl, "_use_supabase", return_value=True), \
             mock.patch("src.data_providers.supabase_store.get_rows", return_value=[]) as rows:
            self.assertEqual(sl.load_opinions(source="live"), [])
        self.assertEqual(rows.call_args.args[1], "?order=date.asc&source=eq.live")


class TestByMarketRegime(unittest.TestCase):
    def _records(self):
        records = []
        for _ in range(30):  # A-share UP call that was right
            records.append(("_trend", 1, 1, 0.01, "2026-12-01", "000001.SZ"))
        for _ in range(30):  # HK UP call that was wrong
            records.append(("_trend", 1, 1, -0.01, "2026-12-02", "0700.HK"))
        records.append(("ma", 1, 1, 0.01, "2026-12-01", "000001.SZ"))  # other indicator
        records.append(("_trend", 1, -1, -0.01, "2026-12-03", "AAPL"))  # no regime stored
        return records

    def test_headline_split_by_market_and_regime(self):
        regimes = {("2026-12-01", "a_share"): "bull", ("2026-12-02", "hk"): "bear"}
        out = by_market_regime(self._records(), regimes, min_sessions=1)
        self.assertEqual(set(out), {"a_share", "hk", "us"})
        self.assertEqual(out["a_share"]["bull"]["hit_rate"], 1.0)
        self.assertEqual(out["a_share"]["all"]["n"], 30)
        self.assertEqual(out["hk"]["bear"]["hit_rate"], 0.0)
        self.assertEqual(out["hk"]["all"]["edge_vs_best_baseline"], -1.0)

    def test_default_min_sessions_hides_single_date_market_bucket(self):
        regimes = {("2026-12-01", "a_share"): "bull"}
        out = by_market_regime(self._records(), regimes)
        self.assertEqual(out["a_share"]["bull"]["n"], 30)
        self.assertIsNone(out["a_share"]["bull"]["hit_rate"])

    def test_unknown_regime_and_small_bucket_hide_the_rate(self):
        out = by_market_regime(self._records(), {}, min_sessions=1)
        self.assertEqual(out["a_share"]["unknown"]["n"], 30)
        self.assertEqual(out["us"]["unknown"]["n"], 1)
        self.assertIsNone(out["us"]["unknown"]["hit_rate"])


if __name__ == "__main__":
    unittest.main()
