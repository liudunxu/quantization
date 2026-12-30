import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.build_report import _focus_reason, _focus_tier, build
from src.predictors.technical_signals import (
    TechnicalSignalGenerator,
    detect_price_pattern_risks,
    detect_risk_flags,
)


def _df(n=30):
    close = np.linspace(100, 150, n)
    df = pd.DataFrame({
        "date": pd.bdate_range("2026-11-01", periods=n),
        "open": close - 1,
        "high": close + 2,
        "low": close - 3,
        "close": close,
        "volume": np.full(n, 1_000_000),
        "atr": np.full(n, 4.0),
        "macd": np.full(n, 1.0),
        "macd_signal": np.full(n, 0.5),
        "macd_hist": np.full(n, 0.5),
        "pattern_reversal_down": np.zeros(n),
    })
    df["ma_20"] = df["close"].rolling(20).mean()
    return df


class TestPricePatternRisks(unittest.TestCase):
    def test_bearish_engulfing_outside_bar_and_failed_breakout(self):
        df = _df()
        df.loc[df.index[-2], ["open", "high", "low", "close"]] = [150, 165, 148, 160]
        df.loc[df.index[-1], ["open", "high", "low", "close"]] = [162, 170, 130, 140]
        flags = detect_price_pattern_risks(df)
        by_key = {f["key"]: f for f in flags}
        self.assertLessEqual({
            "bearish_engulfing", "bearish_outside_bar", "failed_breakout",
        }, set(by_key))
        self.assertEqual(by_key["bearish_engulfing"]["status"], "confirmed_close")
        self.assertEqual(by_key["bearish_engulfing"]["age_sessions"], 0)

    def test_strict_three_black_crows(self):
        df = _df()
        df.loc[df.index[-3], ["open", "high", "low", "close"]] = [155, 158, 148, 150]
        df.loc[df.index[-2], ["open", "high", "low", "close"]] = [152, 154, 143, 145]
        df.loc[df.index[-1], ["open", "high", "low", "close"]] = [147, 149, 139, 140]
        keys = {f["key"] for f in detect_price_pattern_risks(df)}
        self.assertIn("three_black_crows", keys)
        self.assertNotIn("three_bearish_candles", keys)

    def test_gap_and_short_body_only_count_as_three_bearish_candles(self):
        df = _df()
        df.loc[df.index[-3], ["open", "high", "low", "close"]] = [155, 158, 148, 150]
        df.loc[df.index[-2], ["open", "high", "low", "close"]] = [152, 154, 143, 145]
        df.loc[df.index[-1], ["open", "high", "low", "close"]] = [140, 142, 134, 138]
        keys = {f["key"] for f in detect_price_pattern_risks(df)}
        self.assertIn("three_bearish_candles", keys)
        self.assertNotIn("three_black_crows", keys)

    def test_macd_contraction_and_high_atr_are_risks_not_bearish_votes(self):
        df = _df()
        df["macd_hist"] = 0.5
        df.loc[df.index[-3:], "macd_hist"] = [3.0, 2.0, 1.0]
        df["atr"] = df["close"] * 0.1
        flags = detect_risk_flags(df)
        self.assertIn("macd_hist_contraction", {f["key"] for f in flags})
        self.assertIn("high_volatility", {f["key"] for f in flags})
        signal, explanation = TechnicalSignalGenerator()._check_atr(df.iloc[-1], df)
        self.assertEqual(signal, "NEUTRAL")
        self.assertIn("不计方向票", explanation)

    def test_missing_atr_stays_null(self):
        df = _df()
        df["atr"] = np.nan
        result = TechnicalSignalGenerator().analyze(df)
        self.assertIsNone(result["atr_pct"])
        self.assertNotIn("high_volatility", {f["key"] for f in result["risk_flags"]})

    def test_focus_and_report_expose_short_term_risk_on_ma50_uptrend(self):
        row = {
            "stock_code": "0100.HK", "stock_name": "MiniMax", "direction": "UP",
            "trend_ma50": "up", "trend_gap": 0.368, "momentum_20d": 0.991,
            "risk_flags": [{
                "key": "bearish_engulfing", "label": "高位看跌吞没",
                "detail": "上涨后阴线实体吞没前一交易日阳线实体",
                "category": "price_pattern", "date": "2026-12-28",
                "age_sessions": 1, "status": "confirmed_close",
            }],
        }
        self.assertEqual(_focus_tier(row), "注意风险")
        self.assertIn("中期走势仍偏强", _focus_reason(row))
        page = build([row], "2026-12-30 06:30", "2026-12-30")
        self.assertIn("短期风险：高位看跌吞没", page)
        self.assertIn("形态用于风险解释，不改变MA50主方向", page)
        self.assertIn("中期看涨", page)


if __name__ == "__main__":
    unittest.main()
