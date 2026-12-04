"""Regression tests for the prediction chain's critical paths.

Covers the bugs found in the repo audit: label tail handling, trainer
serving consistency, parameter persistence, and feature look-ahead.
"""

import sys
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.trainer import StockTradingModel
from src.utils.strategy_params import StrategyParamManager


def make_prices(n=60, start=10.0, end=12.0):
    close = np.linspace(start, end, n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n),
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1e6,
        }
    )
class TestLabels(unittest.TestCase):
    def test_tail_rows_with_unknown_future_are_nan(self):
        df = pd.DataFrame(
            {"close": np.linspace(10, 12, 60),
             "date": pd.date_range("2024-01-01", periods=60)}
        )
        m = StockTradingModel()
        for composite in (False, True):
            labels = m._create_labels(
                df, forward_days=5, threshold=0.02, use_composite=composite
            )
            self.assertTrue(labels.tail(5).isna().all(),
                            f"composite={composite}: unknown futures must be NaN")
            self.assertFalse(labels.head(55).isna().any())

    def test_train_drops_tail_rows(self):
        n = 200
        df = make_prices(n)
        close = 10 * np.exp(np.cumsum(np.random.RandomState(3).normal(0, 0.02, n)))
        df["close"] = close
        df["rsi"] = np.linspace(30, 70, n)
        df["momentum_5"] = pd.Series(close).pct_change(5).fillna(0).values
        m = StockTradingModel({"iterations": 20, "n_estimators": 1, "depth": 3})
        metrics = m.train(df, forward_days=5, threshold=0.02,
                          use_composite_labels=False)
        dist = metrics["label_distribution"]
        self.assertGreater(dist["buy"], 0)
        self.assertGreater(dist["sell"], 0)
        self.assertEqual(metrics["train_samples"], n - 5)
class TestTrainerServing(unittest.TestCase):
    def test_prediction_independent_of_passed_rows(self):
        n = 200
        df = make_prices(n)
        close = 10 * np.exp(np.cumsum(np.random.RandomState(3).normal(0, 0.02, n)))
        df["close"] = close
        df["rsi"] = np.linspace(30, 70, n)
        df["momentum_5"] = pd.Series(close).pct_change(5).fillna(0).values
        m = StockTradingModel({"iterations": 20, "n_estimators": 1, "depth": 3})
        m.train(df, forward_days=5, use_composite_labels=False)
        single = m.predict(df.iloc[[-1]])
        batch = m.predict_batch(df.iloc[-10:])[-1]
        self.assertEqual(single[0], batch[0])
        self.assertAlmostEqual(single[1], batch[1], places=9)
class TestStrategyParams(unittest.TestCase):
    def test_market_params_update_replaces_not_duplicates(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            mgr = StrategyParamManager(db_path=str(Path(tmp) / "params.db"))
            mgr.set_market_params("a_share", {"ml_confidence_threshold": 0.30})
            mgr.set_market_params("a_share", {"ml_confidence_threshold": 0.55})
            got = mgr.get_market_params("a_share")
            self.assertAlmostEqual(got["ml_confidence_threshold"], 0.55)
            rows = mgr.list_params(market="a_share")["market_params"]
            self.assertEqual(len(rows), 1)

    def test_stock_params_outrank_market(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            mgr = StrategyParamManager(db_path=str(Path(tmp) / "params.db"))
            mgr.set_market_params("hk", {"ml_confidence_threshold": 0.30})
            mgr.set_market_params("hk", {"ml_confidence_threshold": 0.60},
                                  stock_code="0700.HK")
            got = mgr.get_market_params("hk", stock_code="0700.HK")
            self.assertAlmostEqual(got["ml_confidence_threshold"], 0.60)


class TestFeatureIntegrity(unittest.TestCase):
    def _extract(self, n=150):
        from src.features.technical import TechnicalFeatures
        close = 10 + np.cumsum(np.random.RandomState(7).normal(0, 0.2, n))
        df = pd.DataFrame({
            "date": pd.date_range("2023-01-01", periods=n),
            "open": close * 0.999, "high": close * 1.02,
            "low": close * 0.98, "close": close, "volume": 1e6,
        })
        return TechnicalFeatures(cache=None).extract("TEST.SZ", _preloaded_data=df)

    def test_breakout_can_fire(self):
        df = self._extract()
        # A strong up day must eventually break the prior 20-day box top
        self.assertTrue((df["breakout_up"] == 1).any(),
                        "breakout_up was permanently zero (box included today)")

    def test_no_backward_fill_of_warmup(self):
        df = self._extract()
        # ma_60 needs 60 rows; row 0 must NOT carry a future value
        self.assertTrue(pd.isna(df["ma_60"].iloc[0]))
        self.assertTrue(pd.isna(df["returns"].iloc[0]))

    def test_box_middle_uses_price_units(self):
        df = self._extract()
        mid = df["in_box_middle"]
        self.assertTrue((mid == 1).any(),
                        "in_box_middle never true (percent added to price)")


class TestIncrementalHistory(unittest.TestCase):
    def test_more_history_request_fetches_full_window(self):
        """120-row cache + days=300 must fetch ~320 days, not just 10."""
        from unittest.mock import patch

        from src.features.technical import TechnicalFeatures

        today = pd.Timestamp.today().normalize()
        cached = pd.DataFrame({
            "date": pd.date_range(end=today, periods=120),
            "close": np.linspace(10, 12, 120),
        })

        class FakeCache:
            def __init__(self):
                self.store = {"raw_price_data": cached}

            def get(self, code, ftype, params=None):
                df = self.store.get(ftype)
                return df.copy() if df is not None else None

            def set(self, code, ftype, df, params=None):
                self.store[ftype] = df

        fresh = pd.DataFrame({
            "date": pd.date_range(end=today, periods=320),
            "close": np.linspace(8, 12, 320),
        })
        tf = TechnicalFeatures(cache=FakeCache())
        with patch("src.features.technical.fetch_stock_data",
                   return_value=fresh) as mock_fetch:
            result = tf._fetch_with_incremental("TEST.SZ", days=300)
        self.assertGreaterEqual(mock_fetch.call_args.kwargs["days"], 300)
        self.assertEqual(len(result), 300)
class TestImportantDates(unittest.TestCase):
    def test_nfp_first_friday_when_first_is_friday(self):
        import tempfile

        from src.utils.important_dates import ImportantDatesManager
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ImportantDatesManager(db_path=str(Path(tmp) / "dates.db"))
            events = mgr._fetch_economic_data_releases(
                "us", datetime(2025, 8, 1), datetime(2025, 8, 31)
            )
            nfp = [e["date"] for e in events
                   if e.get("description") == "美国非农就业数据"]
            self.assertIn("2025-08-01", nfp)  # the 1st IS Friday

    def test_fomc_decision_is_day_two(self):
        import tempfile

        from src.utils.important_dates import ImportantDatesManager
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ImportantDatesManager(db_path=str(Path(tmp) / "dates.db"))
            events = mgr._fetch_federal_reserve_meetings(
                "us", datetime(2024, 9, 1), datetime(2024, 9, 30)
            )
            dates = [e["date"] for e in events]
            self.assertIn("2024-09-18", dates)  # meeting 17-18, decision day 2
            self.assertNotIn("2024-09-17", dates)


class TestCodeNormalization(unittest.TestCase):
    def test_hk_code_forms_converge(self):
        from scripts.prediction_strategies import normalize_stock_code
        for raw in ("00700.HK", "0700.HK", "700.hk", "0700.hk"):
            self.assertEqual(normalize_stock_code(raw), "0700.HK")
        self.assertEqual(normalize_stock_code("aapl"), "AAPL")


if __name__ == "__main__":
    unittest.main()
