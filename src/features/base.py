"""Base feature extractor class."""

from abc import ABC, abstractmethod
from typing import Optional

import pandas as pd

from ..utils.cache import FeatureCache


class BaseFeatureExtractor(ABC):
    """Base class for feature extractors."""

    def __init__(self, cache: Optional[FeatureCache] = None):
        """Initialize BaseFeatureExtractor."""
        self.cache = cache

    @property
    @abstractmethod
    def feature_type(self) -> str:
        """Return feature type name."""
        pass

    @abstractmethod
    def extract(self, stock_code: str, **kwargs) -> pd.DataFrame:
        """Extract features for a stock."""
        pass

    @staticmethod
    def _expected_latest_trading_day(stock_code: str) -> pd.Timestamp:
        """Latest completed bar; CN/HK are close-aware, US uses prior weekday."""
        if stock_code.endswith((".SZ", ".SH", ".HK")):
            from ..data_providers.fetch_stock_data import reference_date
            return pd.Timestamp(reference_date(stock_code))
        d = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
        while d.weekday() >= 5:
            d -= pd.Timedelta(days=1)
        return d

    def get_or_extract(
        self, stock_code: str, force_refresh: bool = False, **kwargs
    ) -> pd.DataFrame:
        """Get features from cache or extract if not available.

        Cache is only served when it reaches the latest expected trading day;
        row count alone is not freshness (a 365-row cache can end days ago).
        """
        days = kwargs.get("days")
        purge_cached = False

        if self.cache and not force_refresh:
            cached = self.cache.get(stock_code, self.feature_type)
            if cached is not None and not cached.empty and "date" in cached.columns:
                latest = pd.to_datetime(cached["date"]).max()
                expected = self._expected_latest_trading_day(stock_code)
                price_bars = (self.feature_type in ("technical", "market")
                              and stock_code.endswith((".SZ", ".SH", ".HK")))
                fresh = latest == expected if price_bars else latest >= expected
                if price_bars and latest > expected:
                    # An earlier version persisted live intraday daily bars.
                    # Purge only after a replacement was extracted successfully.
                    purge_cached = True
                if fresh and ((days and len(cached) >= days) or not days):
                    return (
                        cached.sort_values("date").tail(days).reset_index(drop=True)
                        if days
                        else cached
                    )
                # else: stale or too short, fall through to extract

        df = self.extract(stock_code, **kwargs)

        if df.empty:
            return df

        # Merge with existing cache (incremental update)
        if self.cache is not None:
            if purge_cached:
                self.cache.delete_by_type(stock_code, self.feature_type)
            df = self.cache.merge_and_update(
                stock_code, self.feature_type, df, kwargs.get("params")
            )

        if (self.feature_type in ("technical", "market")
                and stock_code.endswith((".SZ", ".SH", ".HK")) and "date" in df.columns):
            cutoff = self._expected_latest_trading_day(stock_code)
            df = df.loc[pd.to_datetime(df["date"]).dt.normalize() <= cutoff].copy()

        # Filter by days if specified
        if days and "date" in df.columns:
            df = df.sort_values("date").tail(days).reset_index(drop=True)

        return df
