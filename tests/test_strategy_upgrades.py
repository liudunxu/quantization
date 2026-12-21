"""Regression tests for the prediction chain:

1. Future-return-dominated labels (indicators can veto, never initiate)
2. Unified evaluation horizon (forward_days from config)
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.trainer import create_labels
from src.pipelines.model_pipeline import ModelPipeline


def make_df(n=60, start=10.0, end=12.0):
    close = np.linspace(start, end, n)
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "open": close * 0.999, "high": close * 1.01,
        "low": close * 0.99, "close": close, "volume": 1e6,
    })
class TestFutureDominatedLabels(unittest.TestCase):
    def _df(self, future_ret, bullish=True):
        """One decision row whose future return is controlled."""
        n = 30
        close = np.full(n, 10.0)
        close[-1] = 10.0 * (1 + future_ret)  # 5-day forward return of row -6
        df = make_df(n)
        df["close"] = close
        idx = n - 6  # row whose +5 future is the last row
        df["ma_bullish_arrange"] = 0
        df["ma_bearish_arrange"] = 0
        df["rsi"] = 50.0
        df["macd_hist"] = 0.0
        df["index_returns"] = 0.0
        if bullish:
            df.loc[idx, "ma_bullish_arrange"] = 1
            df.loc[idx, "rsi"] = 70.0
            df.loc[idx, "macd_hist"] = 1.0
        else:
            df.loc[idx, "ma_bullish_arrange"] = 0
            df.loc[idx, "ma_bearish_arrange"] = 1
            df.loc[idx, "rsi"] = 30.0
            df.loc[idx, "macd_hist"] = -1.0
            df.loc[idx, "index_returns"] = -0.02
        return df, idx

    def test_bullish_indicators_cannot_initiate_buy_without_future_return(self):
        # Indicators fully bullish but price goes NOWHERE: old design labeled
        # this a buy (composite 0.7 >= 0.05, future gate only 0.4%).
        df, idx = self._df(future_ret=0.0, bullish=True)
        labels = create_labels(df, forward_days=5, threshold=0.02)
        self.assertEqual(labels.iloc[idx], 0)

    def test_passing_future_return_is_buy(self):
        df, idx = self._df(future_ret=0.05, bullish=True)
        labels = create_labels(df, forward_days=5, threshold=0.02)
        self.assertEqual(labels.iloc[idx], 1)

    def test_strongly_opposed_indicators_veto(self):
        # +5% future but everything bearish: composite 0.6-0.4=0.2 < 0.3
        df, idx = self._df(future_ret=0.05, bullish=False)
        labels = create_labels(df, forward_days=5, threshold=0.02)
        self.assertEqual(labels.iloc[idx], 0)

    def test_small_positive_future_not_buy(self):
        # +0.5% over 5 days is below the 2% threshold -> hold, even bullish
        df, idx = self._df(future_ret=0.005, bullish=True)
        labels = create_labels(df, forward_days=5, threshold=0.02)
        self.assertEqual(labels.iloc[idx], 0)


class TestEvalHorizon(unittest.TestCase):
    class DummyModel:
        model_name = ""

        def predict_batch(self, df):
            return [(1, 0.9)] * len(df)

    def test_metrics_grade_forward_days_returns(self):
        n = 40
        df = make_df(n)
        df["close"] = 10 * (1.01 ** np.arange(n))  # +1%/day
        pipe = ModelPipeline()
        # 5-day return ~5.1% > 1% threshold -> UP matches dummy BUY predictions
        m5 = pipe.evaluate_metrics(self.DummyModel(), df, threshold=0.01,
                                   forward_days=5)
        self.assertAlmostEqual(m5["accuracy"], 1.0)
        self.assertEqual(m5["total"], n - 5)
        # 1-day return 1% is below a 2% threshold -> NEUTRAL, accuracy 0
        m1 = pipe.evaluate_metrics(self.DummyModel(), df, threshold=0.02,
                                   forward_days=1)
        self.assertAlmostEqual(m1["accuracy"], 0.0)
if __name__ == "__main__":
    unittest.main()
