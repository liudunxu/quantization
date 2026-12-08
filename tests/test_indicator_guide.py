"""Every technical factor must carry importance + a plain-language why."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.build_report import build
from src.predictors.indicator_guide import IMPORTANCE_LABEL, INDICATORS
from src.predictors.technical_signals import CHECKS, TechnicalSignalGenerator


def _df(n=80):
    close = np.linspace(10, 20, n)
    return pd.DataFrame({
        "close": close, "open": close, "high": close * 1.01, "low": close * 0.99,
        "volume": np.full(n, 1e6), "returns": np.full(n, 0.01),
        "ma_5": close * 0.98, "ma_10": close * 0.96, "ma_20": close * 0.94,
        "ma_60": close * 0.9, "rsi": np.full(n, 70.0),
        "macd": np.full(n, 0.5), "macd_signal": np.full(n, 0.4),
        "macd_hist": np.linspace(0.1, 0.3, n),
        "bb_upper": close * 1.1, "bb_lower": close * 0.9, "bb_position": np.full(n, 0.5),
        "volume_ratio": np.full(n, 1.6), "momentum_5": np.full(n, 0.05),
        "momentum_10": np.full(n, 0.04), "momentum_20": np.full(n, 0.03),
        "stoch_k": np.full(n, 85.0), "stoch_d": np.full(n, 82.0),
        "atr": close * 0.06, "adx": np.full(n, 30.0),
        "dmi_plus_di": np.full(n, 30.0), "dmi_minus_di": np.full(n, 15.0),
        "mfi": np.full(n, 75.0), "cci": np.full(n, 120.0),
        "ad_oscillator": np.full(n, 1.0),
        "streak_up_3": np.zeros(n), "streak_down_3": np.zeros(n),
    })


class TestIndicatorGuide(unittest.TestCase):
    def test_every_check_has_a_guide_entry(self):
        self.assertEqual({k for k, *_ in CHECKS}, set(INDICATORS))
        for info in INDICATORS.values():
            self.assertIn(info["importance"], IMPORTANCE_LABEL)
            self.assertTrue(info["why"])
            self.assertTrue(info["name"])

    def test_details_align_with_factor_strings(self):
        res = TechnicalSignalGenerator().analyze(_df())
        for side in ("bullish", "bearish"):
            texts = res[f"{side}_factors"]
            details = res[f"{side}_details"]
            self.assertEqual([d["text"] for d in details], texts)
            for d in details:
                self.assertIn(d["importance"], (1, 2, 3))
                self.assertTrue(d["why"])
                self.assertEqual(d["indicator"], INDICATORS[d["key"]]["name"])

    def test_fast_mode_only_core_indicators(self):
        res = TechnicalSignalGenerator().analyze(_df(), fast_mode=True)
        fast_keys = {k for k, _, _, in_fast in CHECKS if in_fast}
        for side in ("bullish", "bearish"):
            self.assertTrue({d["key"] for d in res[f"{side}_details"]} <= fast_keys)

    def test_report_renders_importance_and_why(self):
        row = {"stock_code": "0700.HK", "stock_name": "腾讯", "direction": "DOWN",
               "confidence": 0.7, "current_price": 300.0, "target_date": "2026-12-14",
               "bearish_details": [{"text": "RSI超买 (70.0>65)", "key": "rsi",
                                    "indicator": "RSI", "importance": 1,
                                    "why": "震荡市有用，强趋势里钝化"}]}
        html = build([row], "2026-12-08 06:30", "2026-12-14")
        self.assertIn("imp1", html)
        self.assertIn("震荡市有用，强趋势里钝化", html)
        self.assertIn("因素重要程度", html)


if __name__ == "__main__":
    unittest.main()
