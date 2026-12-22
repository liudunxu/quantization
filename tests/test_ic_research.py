"""Cross-sectional RankIC research: ranking quality, not direction accuracy."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.ic_research import build_panel, summarize


def _panel(order=(1.0, 2.0, 3.0, 4.0, 5.0)):
    rows = []
    for day in ("2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"):
        for i, ret in enumerate(order):
            rows.append({"date": pd.Timestamp(day), "code": f"S{i}",
                         "score": float(i), "ret_1": ret})
    return pd.DataFrame(rows)


class TestRankIC(unittest.TestCase):
    def test_perfect_ranking_has_ic_one(self):
        result = summarize(_panel(), 1)
        self.assertEqual(result["rank_ic"], 1.0)
        self.assertGreater(result["top_bottom_per_session"], 0)

    def test_inverted_ranking_has_negative_ic(self):
        result = summarize(_panel(order=(5.0, 4.0, 3.0, 2.0, 1.0)), 1)
        self.assertEqual(result["rank_ic"], -1.0)
        self.assertLess(result["top_bottom_per_session"], 0)

    def test_build_panel_computes_ma50_gap_and_forward_return(self):
        bars = {"X": pd.DataFrame({
            "date": pd.bdate_range("2026-01-01", periods=70),
            "close": [float(i + 1) for i in range(70)],
        })}
        panel = build_panel(bars, horizons=(1,))
        self.assertTrue(pd.isna(panel.iloc[-1]["ret_1"]))
        row = panel.iloc[-2]  # close=69; its MA50 window spans closes 20..69
        self.assertAlmostEqual(row["ret_1"], 70 / 69 - 1)
        self.assertAlmostEqual(row["score"], 69 / 44.5 - 1)


if __name__ == "__main__":
    unittest.main()
