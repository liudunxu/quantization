"""Market-wide features extractor."""

import threading
from typing import Optional

import numpy as np
import pandas as pd

from ..data_providers import fetch_index_data, fetch_stock_data
from ..data_providers.fetch_stock_data import reference_date
from ..utils.cache import FeatureCache
from ..utils.stock_info import StockInfoResolver
from .base import BaseFeatureExtractor


class MarketFeatures(BaseFeatureExtractor):
    """Extract market-wide features."""

    def __init__(self, cache: Optional[FeatureCache] = None):
        """Initialize MarketFeatures."""
        super().__init__(cache)
        self._index_cache = {}
        self._index_cache_lock = threading.Lock()

    def _get_index_data(self, index_code: str, days: int) -> pd.DataFrame:
        # reference_date implements CN/HK completed sessions. Do not reuse it
        # across a US close, where the same key could otherwise hold stale bars.
        if index_code != "^HSI" and not index_code.endswith((".SH", ".SZ")):
            return fetch_stock_data(index_code, days=days)
        cache_key = (index_code, days, reference_date(index_code))
        with self._index_cache_lock:
            cached = self._index_cache.get(cache_key)
            if cached is not None:
                return cached.copy()

            # Use dedicated index fetcher for A-share indices, general fetcher otherwise
            if index_code.endswith(".SH") or index_code.endswith(".SZ"):
                index_data = fetch_index_data(index_code.split(".")[0], days=days)
            else:
                index_data = fetch_stock_data(index_code, days=days)
            if not index_data.empty:
                cutoff = pd.Timestamp(reference_date(index_code))
                index_data = index_data.loc[
                    pd.to_datetime(index_data["date"]).dt.normalize() <= cutoff
                ].copy()
            if not index_data.empty:
                if len(self._index_cache) >= 8:
                    self._index_cache.pop(next(iter(self._index_cache)))
                self._index_cache[cache_key] = index_data.copy()
            return index_data.copy()

    @property
    def feature_type(self) -> str:
        """Return feature type name."""
        return "market"

    def extract(self, stock_code: str, **kwargs) -> pd.DataFrame:
        """Extract market features for a stock."""
        days = kwargs.get("days", 30)

        try:
            stock_info = StockInfoResolver.resolve(stock_code)
            index_code = StockInfoResolver.get_index_code(stock_info)
        except ValueError:
            index_code = "^GSPC"

        index_data = self._get_index_data(index_code, days + 60)
        if index_data.empty:
            return pd.DataFrame()

        # Use date from index_data
        df = pd.DataFrame()
        df["date"] = pd.to_datetime(index_data["date"])
        df["stock_code"] = stock_code
        df["index_code"] = index_code

        # Index prices
        df["index_close"] = index_data["close"].values
        df["index_open"] = index_data["open"].values
        df["index_high"] = index_data["high"].values
        df["index_low"] = index_data["low"].values
        df["index_volume"] = index_data["volume"].values

        # Index returns
        df["index_returns"] = df["index_close"].pct_change()
        df["index_log_returns"] = np.log(df["index_close"] / df["index_close"].shift(1))

        # Index moving averages
        for period in [5, 10, 20]:
            df[f"index_ma_{period}"] = df["index_close"].rolling(window=period).mean()
            df[f"index_ma_{period}_ratio"] = (
                df["index_close"] / df[f"index_ma_{period}"]
            )

        # Index RSI
        delta = df["index_close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.nan)
        df["index_rsi"] = 100 - (100 / (1 + rs))

        # Index volatility
        df["index_volatility_5"] = df["index_returns"].rolling(window=5).std()
        df["index_volatility_20"] = df["index_returns"].rolling(window=20).std()

        # Index momentum
        for period in [5, 10, 20]:
            df[f"index_momentum_{period}"] = (
                df["index_close"] / df["index_close"].shift(period) - 1
            )

        # Index volume
        df["index_volume_ma20"] = df["index_volume"].rolling(window=20).mean()
        df["index_volume_ratio"] = df["index_volume"] / df["index_volume_ma20"]

        # Index 52-week (only if enough data)
        if len(df) >= 252:
            df["index_high_52w"] = df["index_close"].rolling(window=252).max()
            df["index_low_52w"] = df["index_close"].rolling(window=252).min()
            df["index_position_52w"] = (df["index_close"] - df["index_low_52w"]) / (
                df["index_high_52w"] - df["index_low_52w"] + 1e-10
            )
        else:
            # Use available data for position calculation
            df["index_high_52w"] = (
                df["index_close"].rolling(window=min(60, len(df))).max()
            )
            df["index_low_52w"] = (
                df["index_close"].rolling(window=min(60, len(df))).min()
            )
            df["index_position_52w"] = (df["index_close"] - df["index_low_52w"]) / (
                df["index_high_52w"] - df["index_low_52w"] + 1e-10
            )

        # Forward fill only; bfill would leak future values into history.
        # Leading warm-up NaNs stay NaN (handled downstream).
        df = df.ffill()

        return df
