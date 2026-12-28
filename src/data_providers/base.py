"""Base data provider interface."""

from abc import ABC, abstractmethod

import pandas as pd


def is_hk_equity(stock_code: str) -> bool:
    """HK-listed equity/fund code (excludes HSI/HSTECH-style index tickers)."""
    code = str(stock_code or "").strip().upper()
    return code.endswith(".HK") and not code.startswith("^") and code != "HSTECH.HK"


def drop_zero_volume_bars(df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
    """Drop Yahoo's synthetic HK half-day bars (flat O=H=L=C, volume=0).

    Yahoo emits these on Christmas Eve, Lunar New Year's Eve, etc. with a stale
    or indicative price and never corrects them, which corrupts moving averages
    and momentum. A-share suspension rows and index series are left untouched.
    """
    if df is None or df.empty or "volume" not in df.columns:
        return df
    if not is_hk_equity(stock_code):
        return df
    vol = pd.to_numeric(df["volume"], errors="coerce")
    return df.loc[vol > 0].copy()


class BaseDataProvider(ABC):
    """Base class for stock data providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name."""
        pass

    @abstractmethod
    def fetch(
        self,
        stock_code: str,
        days: int = 120,
        retry_count: int = 3,
        retry_delay: float = 1.0
    ) -> pd.DataFrame:
        """Fetch stock data with retry logic.

        Args:
            stock_code: Stock code (e.g., 000001.SZ, 0700.HK, AAPL)
            days: Number of days to fetch
            retry_count: Number of retries on failure
            retry_delay: Delay between retries in seconds

        Returns:
            DataFrame with columns: date, open, high, low, close, volume
        """
        pass

    def _validate_data(self, df: pd.DataFrame) -> bool:
        """Validate that data has required columns and is not empty."""
        if df.empty:
            return False
        required_cols = ['close', 'open', 'high', 'low', 'volume']
        return all(col in df.columns for col in required_cols)
