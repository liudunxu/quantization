"""Unit tests for feature engineering."""

import os
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestTechnicalFeatures(unittest.TestCase):
    """Test technical feature extraction."""

    def setUp(self):
        # Create sample OHLCV data
        dates = pd.date_range("2024-01-01", periods=100)
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(100) * 2)

        self.df = pd.DataFrame(
            {
                "date": dates,
                "close": prices,
                "open": prices * 0.99,
                "high": prices * 1.02,
                "low": prices * 0.98,
                "volume": np.random.randint(1000000, 10000000, 100),
            }
        )

    def test_ma_calculation(self):
        """Test moving average calculation."""
        df = self.df.copy()
        for period in [5, 10, 20, 60]:
            df[f"ma_{period}"] = df["close"].rolling(window=period).mean()

        self.assertIn("ma_5", df.columns)
        self.assertIn("ma_10", df.columns)
        self.assertIn("ma_20", df.columns)
        self.assertIn("ma_60", df.columns)

    def test_rsi_calculation(self):
        """Test RSI calculation."""
        df = self.df.copy()
        delta = df["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        # RSI should be between 0 and 100
        rsi_values = rsi.dropna()
        self.assertTrue((rsi_values >= 0).all())
        self.assertTrue((rsi_values <= 100).all())

    def test_macd_calculation(self):
        """Test MACD calculation."""
        df = self.df.copy()
        ema12 = df["close"].ewm(span=12, adjust=False).mean()
        ema26 = df["close"].ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        hist = macd - signal

        self.assertEqual(len(macd), len(df))
        self.assertEqual(len(signal), len(df))
        self.assertEqual(len(hist), len(df))

    def test_bollinger_calculation(self):
        """Test Bollinger Bands calculation."""
        df = self.df.copy()
        period = 20
        std = 2
        df["bb_middle"] = df["close"].rolling(window=period).mean()
        df["bb_std"] = df["close"].rolling(window=period).std()
        df["bb_upper"] = df["bb_middle"] + (df["bb_std"] * std)
        df["bb_lower"] = df["bb_middle"] - (df["bb_std"] * std)

        self.assertIn("bb_upper", df.columns)
        self.assertIn("bb_middle", df.columns)
        self.assertIn("bb_lower", df.columns)

        # Upper should be greater than lower
        valid_idx = ~(df["bb_upper"].isna() | df["bb_lower"].isna())
        self.assertTrue(
            (df.loc[valid_idx, "bb_upper"] >= df.loc[valid_idx, "bb_lower"]).all()
        )

    def test_atr_calculation(self):
        """Test ATR calculation."""
        df = self.df.copy()
        high = df["high"]
        low = df["low"]
        close = df["close"]

        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=14).mean()

        # ATR should be positive
        atr_values = atr.dropna()
        self.assertTrue((atr_values > 0).all())


class TestPriceFeatureCacheSession(unittest.TestCase):
    def test_future_intraday_cache_is_purged_after_replacement(self):
        from src.features.technical import TechnicalFeatures
        cached = pd.DataFrame({"date": pd.bdate_range(end="2026-12-14", periods=5)})
        completed = pd.DataFrame({"date": pd.bdate_range(end="2026-12-11", periods=4),
                                  "close": [1.0] * 4})
        cache = mock.Mock()
        cache.get.return_value = cached
        cache.merge_and_update.side_effect = lambda _code, _kind, df, _params: df
        tech = TechnicalFeatures(cache)
        with mock.patch("src.data_providers.fetch_stock_data.reference_date",
                        return_value="2026-12-11"), \
             mock.patch.object(tech, "extract", return_value=completed):
            out = tech.get_or_extract("600000.SH", days=4)
        cache.delete_by_type.assert_called_once_with("600000.SH", "technical")
        self.assertEqual(str(out["date"].max().date()), "2026-12-11")
    def test_raw_incremental_cache_drops_intraday_row(self):
        from src.features.technical import OVERLAP_BARS, TechnicalFeatures
        raw = pd.DataFrame({"date": pd.bdate_range(end="2026-12-14", periods=5),
                            "close": [1.0] * 5})
        completed = pd.DataFrame({"date": pd.bdate_range(end="2026-12-11", periods=15),
                                  "close": [1.0] * 15})
        cache = mock.Mock()
        cache.get.return_value = raw
        tech = TechnicalFeatures(cache)
        with mock.patch("src.data_providers.fetch_stock_data.reference_date",
                        return_value="2026-12-11"), \
             mock.patch("src.features.technical.fetch_stock_data", return_value=completed) as fetch:
            out = tech._fetch_with_incremental("600000.SH", days=4)
        # The incremental window is measured from the real today, so it cannot
        # be a hardcoded constant without breaking on the next day.
        expected = max((pd.Timestamp.today().normalize() - pd.Timestamp("2026-12-11")).days + 5,
                       OVERLAP_BARS)
        self.assertEqual(fetch.call_args.kwargs["days"], expected)
        stored = cache.set.call_args.args[2]
        self.assertLessEqual(stored["date"].max(), pd.Timestamp("2026-12-11"))
        self.assertEqual(str(out["date"].max().date()), "2026-12-11")


class TestMarketFeaturesCache(unittest.TestCase):
    """Test raw index reuse across stocks and threads."""

    def setUp(self):
        from src.features.market import MarketFeatures

        self.market = MarketFeatures(None)
        prices = np.arange(100, dtype=float) + 100
        self.index_data = pd.DataFrame(
            {
                "date": pd.bdate_range("2026-07-01", periods=100),
                "close": prices,
                "open": prices - 1,
                "high": prices + 2,
                "low": prices - 2,
                "volume": np.arange(100) + 1000,
            }
        )

    def test_a_shares_share_and_invalidate_by_window_and_session(self):
        with mock.patch(
            "src.features.market.fetch_index_data", return_value=self.index_data
        ) as fetch, mock.patch(
            "src.features.market.reference_date", return_value="2026-12-11"
        ) as session:
            first = self.market.extract("600000.SH", days=30)
            second = self.market.extract("000001.SZ", days=30)

            self.assertEqual(fetch.call_count, 1)
            fetch.assert_called_once_with("000001", days=90)
            pd.testing.assert_frame_equal(
                first.drop(columns="stock_code"), second.drop(columns="stock_code")
            )
            self.assertEqual(first["stock_code"].unique().tolist(), ["600000.SH"])
            self.assertEqual(second["stock_code"].unique().tolist(), ["000001.SZ"])

            self.market.extract("600000.SH", days=40)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(fetch.call_args, mock.call("000001", days=100))

            session.return_value = "2026-12-14"
            self.market.extract("600000.SH", days=40)
            self.assertEqual(fetch.call_count, 3)

    def test_concurrent_a_shares_use_single_fetch(self):
        barrier = threading.Barrier(2)

        def extract(stock_code):
            barrier.wait(timeout=5)
            return self.market.extract(stock_code, days=30)

        def slow_fetch(*args, **kwargs):
            time.sleep(0.05)
            return self.index_data.copy()

        with mock.patch(
            "src.features.market.fetch_index_data", side_effect=slow_fetch
        ) as fetch, mock.patch(
            "src.features.market.reference_date", return_value="2026-12-11"
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                frames = list(pool.map(extract, ["600000.SH", "000001.SZ"]))

        self.assertEqual(fetch.call_count, 1)
        self.assertFalse(any(frame.empty for frame in frames))

    def test_empty_index_is_not_cached(self):
        with mock.patch(
            "src.features.market.fetch_index_data", return_value=pd.DataFrame()
        ) as fetch, mock.patch(
            "src.features.market.reference_date", return_value="2026-12-11"
        ):
            first = self.market.extract("600000.SH", days=30)
            second = self.market.extract("600000.SH", days=30)

        self.assertTrue(first.empty)
        self.assertTrue(second.empty)
        self.assertEqual(fetch.call_count, 2)

    def test_hk_shares_and_index_code_invalidates(self):
        with mock.patch(
            "src.features.market.fetch_stock_data", return_value=self.index_data
        ) as fetch, mock.patch(
            "src.features.market.reference_date", return_value="2026-12-11"
        ):
            first = self.market.extract("0700.HK", days=30)
            second = self.market.extract("9988.HK", days=30)
            self.market.extract("AAPL", days=30)
            self.market.extract("AAPL", days=30)

        self.assertEqual(fetch.call_count, 3)
        self.assertEqual(
            fetch.call_args_list,
            [mock.call("^HSI", days=90), mock.call("^GSPC", days=90),
             mock.call("^GSPC", days=90)],
        )
        pd.testing.assert_frame_equal(
            first.drop(columns="stock_code"), second.drop(columns="stock_code")
        )
    def test_hk_index_cache_excludes_intraday_bar(self):
        live = pd.DataFrame({
            "date": pd.bdate_range(end="2026-12-14", periods=5),
            "close": [1.0] * 5, "open": [1.0] * 5,
            "high": [1.0] * 5, "low": [1.0] * 5, "volume": [1.0] * 5,
        })
        with mock.patch("src.features.market.fetch_stock_data", return_value=live) as fetch, \
             mock.patch("src.features.market.reference_date", return_value="2026-12-11"):
            first = self.market._get_index_data("^HSI", 90)
            second = self.market._get_index_data("^HSI", 90)
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(str(first["date"].max().date()), "2026-12-11")
        pd.testing.assert_frame_equal(first, second)
class TestProviderSpecificCalls(unittest.TestCase):
    def test_industry_uses_yahoo_shanghai_suffix(self):
        from src.features.industry import IndustryFeatures
        with mock.patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_KEY": ""}), \
             mock.patch("src.features.industry.yf.Ticker") as ticker:
            ticker.return_value.info = {}
            out = IndustryFeatures().extract("600000.SH")
        ticker.assert_called_once_with("600000.SS")
        self.assertTrue(out.empty)

    def test_industry_failure_names_the_stock(self):
        from src.features.industry import IndustryFeatures
        with mock.patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_KEY": ""}), \
             mock.patch("src.features.industry.yf.Ticker",
                        side_effect=RuntimeError("HTTP Error 401")):
            with self.assertLogs("src.features.industry", level="WARNING") as logs:
                out = IndustryFeatures().extract("600000.SH")
        self.assertTrue(out.empty)
        self.assertIn("600000.SH", logs.output[0])
        self.assertIn("HTTP Error 401", logs.output[0])

    def test_industry_uses_cached_sector_without_yahoo(self):
        from src.features.industry import IndustryFeatures
        cached = {"sector": "Technology", "industry": "Semiconductors"}
        with mock.patch("src.features.industry.cached_json", return_value=cached), \
             mock.patch("src.features.industry.yf.Ticker") as ticker, \
             mock.patch("src.features.industry.yf.download", return_value=pd.DataFrame()):
            out = IndustryFeatures().extract("600000.SH")
        ticker.assert_not_called()
        self.assertEqual(out["sector"].iloc[0], "Technology")

    def test_industry_only_caches_known_sector(self):
        from src.features import industry
        with mock.patch.object(industry, "cached_json") as cache:
            cache.return_value = {"sector": "Technology", "industry": "Software"}
            industry._sector_industry("600000.SS")
        provider, key = cache.call_args.args[:2]
        cache_when = cache.call_args.kwargs["cache_when"]
        self.assertEqual(provider, "yfinance")
        self.assertIn("600000.SS", key)
        self.assertFalse(cache_when({"sector": None, "industry": None}))
        self.assertTrue(cache_when({"sector": "Technology", "industry": "Software"}))

    def test_non_stock_does_not_call_a_share_dividend_api(self):
        from src.features.company_events import CompanyEventsFeatures
        events = CompanyEventsFeatures()
        with mock.patch.object(events, "_get_akshare") as akshare:
            for code in ("000001.SH", "399001.SZ", "510300.SH", "159915.SZ", "0700.HK"):
                with self.subTest(code=code):
                    self.assertTrue(events._get_dividend_data(code).empty)
        akshare.assert_not_called()


class TestFeatureTypes(unittest.TestCase):
    """Test feature type identification."""

    def test_feature_type_technical(self):
        """Test technical feature type."""
        # Just verify we can import and check feature types
        from src.features.technical import TechnicalFeatures

        self.assertEqual(TechnicalFeatures(None).feature_type, "technical")

    def test_feature_type_market(self):
        """Test market feature type."""
        from src.features.market import MarketFeatures

        self.assertEqual(MarketFeatures(None).feature_type, "market")


if __name__ == "__main__":
    unittest.main()
