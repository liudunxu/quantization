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
        """Most recent weekday the data should reach (holiday-agnostic).

        US markets close after CN/HK, so for US codes yesterday's bar is the
        freshest achievable. On holidays this triggers one harmless refresh.
        """
        d = pd.Timestamp.today().normalize()
        if not stock_code.endswith((".SZ", ".SH", ".HK")):
            d -= pd.Timedelta(days=1)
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

        if self.cache and not force_refresh:
            cached = self.cache.get(stock_code, self.feature_type)
            if cached is not None and not cached.empty and "date" in cached.columns:
                latest = pd.to_datetime(cached["date"]).max()
                fresh = latest >= self._expected_latest_trading_day(stock_code)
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
            df = self.cache.merge_and_update(
                stock_code, self.feature_type, df, kwargs.get("params")
            )

        # Filter by days if specified
        if days and "date" in df.columns:
            df = df.sort_values("date").tail(days).reset_index(drop=True)

        return df
