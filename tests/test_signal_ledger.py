"""Signal ledger: immutable opinions, derived hit rates, sample-size gate."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.signal_ledger import (
    aggregate,
    append_opinions,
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

    def test_rate_hidden_below_min_samples(self):
        recs = [("rsi", 5, 1, 0.02)] * 29
        entry = aggregate(recs)["rsi"]["h5"]
        self.assertEqual(entry["n"], 29)
        self.assertIsNone(entry["hit_rate"])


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
        key, h, direction, ret = recs[0]
        self.assertEqual((key, h, direction), ("ma", 5, 1))
        self.assertAlmostEqual(ret, 105 / 100 - 1)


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


class TestReportHitRate(unittest.TestCase):
    def test_rate_shown_only_above_gate(self):
        from scripts.build_report import hit_rate_str
        stats = {"indicators": {
            "ma": {"h5": {"n": 120, "hit_rate": 0.58}},
            "rsi": {"h5": {"n": 12, "hit_rate": None}},
        }}
        self.assertIn("58%", hit_rate_str(stats, "ma"))
        self.assertIn("n=120", hit_rate_str(stats, "ma"))
        self.assertIn("不足 30", hit_rate_str(stats, "rsi"))
        self.assertEqual(hit_rate_str(stats, "unknown"), "")
        self.assertEqual(hit_rate_str(None, "ma"), "")


class TestImportanceTier(unittest.TestCase):
    def test_measured_rate_overrides_heuristic(self):
        from scripts.build_report import importance_tier
        stats = {"indicators": {
            "ma": {"h5": {"n": 100, "hit_rate": 0.505}},   # heuristic 3 -> mid
            "atr": {"h5": {"n": 100, "hit_rate": 0.567}},  # heuristic 2 -> high
            "volume": {"h5": {"n": 100, "hit_rate": 0.424}},  # -> low
            "rsi": {"h5": {"n": 10, "hit_rate": None}},
        }}
        self.assertEqual(importance_tier(stats, "ma", 3), (2, True))
        self.assertEqual(importance_tier(stats, "atr", 2), (3, True))
        self.assertEqual(importance_tier(stats, "volume", 2), (1, True))
        self.assertEqual(importance_tier(stats, "rsi", 1), (1, False))
        self.assertEqual(importance_tier(None, "ma", 3), (3, False))


if __name__ == "__main__":
    unittest.main()
