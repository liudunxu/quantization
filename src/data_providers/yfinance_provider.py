"""Yahoo Finance data provider with retry logic."""

import logging
import time

import pandas as pd
import yfinance as yf

from .base import BaseDataProvider, drop_zero_volume_bars

logger = logging.getLogger(__name__)


class YFinanceProvider(BaseDataProvider):
    """Yahoo Finance data provider with retry logic."""

    def __init__(self):
        """Initialize YFinance provider."""
        self._name = "yfinance"

    @property
    def name(self) -> str:
        """Return provider name."""
        return self._name

    def _convert_symbol(self, stock_code: str) -> str:
        """Convert stock code to yfinance format.

        A-share SH suffix -> SS (yfinance uses .SS for Shanghai)
        HSTECH.HK -> ^HSTECH (Yahoo index symbol)
        """
        if stock_code == "HSTECH.HK":
            return "^HSTECH"
        if stock_code.endswith(".SH"):
            return stock_code.replace(".SH", ".SS")
        return stock_code

    def _repair_recent_hk_half_days(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Replace recent zero-volume HK placeholder bars with 30m OHLCV sums.

        Yahoo's 30m series covers ~60 days and includes the 12:00 closing
        auction bar on half-days (unlike 1h, which omits the tail session).
        Older placeholder bars cannot be repaired this way and are dropped by
        the caller.
        """
        from .base import is_hk_equity

        if not is_hk_equity(symbol) or df.empty or "volume" not in df.columns:
            return df
        cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=55)
        vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
        recent_bad = sorted(df.loc[(vol <= 0) & (df["date"] >= cutoff), "date"].unique())
        if not recent_bad:
            return df
        try:
            start = pd.Timestamp(min(recent_bad)) - pd.Timedelta(days=3)
            end = pd.Timestamp(max(recent_bad)) + pd.Timedelta(days=2)
            intra = yf.download(symbol, start=start.strftime("%Y-%m-%d"),
                                end=end.strftime("%Y-%m-%d"), interval="30m",
                                auto_adjust=True, progress=False, timeout=10)
            if intra is None or intra.empty:
                return df
            if isinstance(intra.columns, pd.MultiIndex):
                intra.columns = [col[0] for col in intra.columns]
            idx = pd.to_datetime(intra.index)
            if idx.tz is not None:
                idx = idx.tz_convert("Asia/Hong_Kong")
            bars = pd.DataFrame({
                "date": pd.to_datetime(idx.date),
                "open": pd.to_numeric(intra["Open"], errors="coerce").values,
                "high": pd.to_numeric(intra["High"], errors="coerce").values,
                "low": pd.to_numeric(intra["Low"], errors="coerce").values,
                "close": pd.to_numeric(intra["Close"], errors="coerce").values,
                "volume": pd.to_numeric(intra["Volume"], errors="coerce").values,
            }).groupby("date", as_index=False).agg({
                "open": "first", "high": "max", "low": "min",
                "close": "last", "volume": "sum",
            })
            # Only replace rows that were placeholders; neighbouring normal
            # sessions must keep their official daily volume and auction close.
            bad_dates = set(df.loc[vol <= 0, "date"])
            bars = bars[(bars["date"].isin(bad_dates))
                        & (bars["volume"] > 0) & (bars["close"] > 0)]
            if bars.empty:
                return df
            repaired_dates = set(bars["date"])
            out = pd.concat([df.loc[~df["date"].isin(repaired_dates)], bars],
                            ignore_index=True)
            logger.info(
                f"[{self.name}] repaired {len(bars)} HK half-day bar(s) for "
                f"{symbol} from 30m intraday data"
            )
            return out
        except Exception as e:
            logger.warning(f"[{self.name}] half-day repair skipped for {symbol}: {e}")
            return df

    def fetch(
        self,
        stock_code: str,
        days: int = 120,
        retry_count: int = 3,
        retry_delay: float = 1.0,
    ) -> pd.DataFrame:
        """Fetch stock data from Yahoo Finance with retry logic."""
        last_error = None
        symbol = self._convert_symbol(stock_code)

        for attempt in range(retry_count):
            try:
                # Request extra calendar days: "days" means trading rows, and
                # weekends/holidays otherwise shrink the window (~250/365).
                # auto_adjust=True: split/dividend-adjusted prices, consistent
                # with the qfq adjustment used by akshare/baostock/tushare.
                data = yf.download(
                    symbol, period=f"{days * 2}d", auto_adjust=True, progress=False, timeout=5
                )

                if data.empty:
                    last_error = "Empty data returned"
                    if attempt < retry_count - 1:
                        logger.warning(
                            f"[{self.name}] Attempt {attempt + 1}/{retry_count} "
                            f"failed for {stock_code}: {last_error}. Retrying..."
                        )
                        time.sleep(retry_delay)
                        continue
                    break

                # Flatten multi-level columns if present
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = [col[0] for col in data.columns]

                # Ensure date is index
                if "Date" in data.columns:
                    data = data.set_index("Date")
                elif "date" not in data.index.name.lower():
                    data.index = pd.to_datetime(data.index)

                # Build result DataFrame with required columns
                df = pd.DataFrame(index=data.index)
                df.index.name = "date"

                # Handle both DataFrame and Series cases for each column
                close = data["Close"]
                df["close"] = (
                    close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
                )

                open_ = data["Open"]
                df["open"] = (
                    open_.iloc[:, 0] if isinstance(open_, pd.DataFrame) else open_
                )

                high = data["High"]
                df["high"] = high.iloc[:, 0] if isinstance(high, pd.DataFrame) else high

                low = data["Low"]
                df["low"] = low.iloc[:, 0] if isinstance(low, pd.DataFrame) else low

                volume = data["Volume"]
                df["volume"] = (
                    volume.iloc[:, 0] if isinstance(volume, pd.DataFrame) else volume
                )

                df = df.reset_index()
                # Normalize to tz-naive midnight (yfinance returns tz-aware
                # dates; other providers are naive and merges would crash).
                df["date"] = (
                    pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
                )
                df = self._repair_recent_hk_half_days(df, symbol)
                df = drop_zero_volume_bars(df, stock_code)
                df = df.sort_values("date").tail(days).reset_index(drop=True)

                if self._validate_data(df):
                    logger.info(
                        f"[{self.name}] Successfully fetched {len(df)} rows for {stock_code}"
                    )
                    return df

                last_error = "Missing required columns after processing"
                if attempt < retry_count - 1:
                    logger.warning(
                        f"[{self.name}] Attempt {attempt + 1}/{retry_count} "
                        f"failed for {stock_code}: {last_error}. Retrying..."
                    )
                    time.sleep(retry_delay)

            except Exception as e:
                last_error = str(e)
                logger.warning(
                    f"[{self.name}] Attempt {attempt + 1}/{retry_count} "
                    f"failed for {stock_code}: {last_error}. Retrying..."
                )
                if attempt < retry_count - 1:
                    time.sleep(retry_delay)

        logger.error(
            f"[{self.name}] All {retry_count} attempts failed for {stock_code}: {last_error}"
        )
        return pd.DataFrame()
