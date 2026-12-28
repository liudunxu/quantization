"""Stock data fetcher with multi-provider fallback."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import List, Optional

import pandas as pd
import yfinance as yf

from ..utils.trading_calendar import reference_session
from .akshare_provider import AKShareProvider
from .baostock_provider import BaostockProvider
from .base import BaseDataProvider, drop_zero_volume_bars
from .openbb_provider import OpenBBProvider
from .tencent_provider import TencentProvider
from .tushare_provider import TushareProvider
from .yfinance_provider import YFinanceProvider

logger = logging.getLogger(__name__)

# Default provider order by market
MARKET_PROVIDER_ORDER = {
    "a_share": ["tencent", "tushare", "baostock", "akshare", "openbb", "yfinance"],
    "hk": ["yfinance", "tencent", "openbb", "akshare", "tushare"],
    "us": ["yfinance", "openbb"],
}


def _through_session(df: pd.DataFrame, as_of: Optional[str]) -> pd.DataFrame:
    """Drop bars after the completed session (including live intraday dailies)."""
    if df.empty or as_of is None:
        return df
    dates = pd.to_datetime(df["date"]).dt.normalize()
    return df.loc[dates <= pd.Timestamp(as_of)].copy()


def fetch_realtime_price(stock_code: str) -> Optional[float]:
    """Fetch real-time price for a stock.

    Args:
        stock_code: Stock code (e.g., '000001.SZ', 'AAPL', '0700.HK')

    Returns:
        Real-time price or None if failed
    """
    # Try OpenBB first (if available)
    try:
        openbb_provider = OpenBBProvider()
        price = openbb_provider.fetch_realtime_price(stock_code)
        if price is not None:
            return price
    except Exception:
        pass

    # Fallback to yfinance
    try:
        ticker = yf.Ticker(stock_code)
        info = ticker.info

        # Try different price fields. previousClose is NOT a realtime price;
        # it is only a last resort and must be flagged as stale.
        price_fields = ["currentPrice", "regularMarketPrice", "previousClose"]
        for field in price_fields:
            if field in info and info[field] is not None:
                price = float(info[field])
                if price > 0:
                    if field == "previousClose":
                        logger.warning(
                            f"[Realtime] Only previousClose available for {stock_code}: "
                            f"{price} is yesterday's close, not a live price"
                        )
                    else:
                        logger.info(
                            f"[Realtime] Got price {price} for {stock_code} from {field}"
                        )
                    return price

        # Fallback: try fast_info
        try:
            price = ticker.fast_info.get("lastPrice") or ticker.fast_info.get(
                "previousClose"
            )
            if price and price > 0:
                logger.info(
                    f"[Realtime] Got price {price} for {stock_code} from fast_info"
                )
                return float(price)
        except (AttributeError, TypeError, KeyError) as e:
            logger.debug(f"fast_info fallback failed for {stock_code}: {e}")

        logger.warning(f"[Realtime] No price found for {stock_code}")
        return None

    except Exception as e:
        logger.warning(f"[Realtime] Failed to fetch price for {stock_code}: {e}")
        return None


class StockDataFetcher:
    """Multi-provider stock data fetcher with automatic fallback.

    Provider priority by market:
    - A-shares: Tencent → Tushare → Baostock → AKShare → OpenBB → yfinance
    - HK: openbb → yfinance → akshare → tushare
    - US: openbb → yfinance
    """

    def __init__(self, providers: Optional[List[BaseDataProvider]] = None):
        """Initialize with providers list.

        Args:
            providers: List of providers to try in order. If None, uses default order.
        """
        if providers is None:
            self.providers: List[BaseDataProvider] = [
                BaostockProvider(),
                TencentProvider(),
                OpenBBProvider(),
                YFinanceProvider(),
                AKShareProvider(),
                TushareProvider(),
            ]
        else:
            self.providers = providers
        self._store_refreshed = set()

    def _get_market(self, stock_code: str) -> str:
        """Determine market from stock code."""
        return _market_of(stock_code)

    def _get_provider_by_name(self, name: str) -> Optional[BaseDataProvider]:
        """Get provider instance by name."""
        name_map = {
            "baostock": BaostockProvider,
            "openbb": OpenBBProvider,
            "yfinance": YFinanceProvider,
            "akshare": AKShareProvider,
            "tushare": TushareProvider,
            "tencent": TencentProvider,
        }
        provider_cls = name_map.get(name.lower())
        if provider_cls:
            return provider_cls()
        return None

    def fetch(
        self, stock_code: str, days: int = 120, providers: Optional[List[str]] = None,
        as_of: Optional[str] = None, min_rows: Optional[int] = None,
    ) -> pd.DataFrame:
        """Fetch with a Supabase watermark first; only the missing tail hits APIs.

        Falls back to the pure network chain when Supabase is not configured or
        the stored data cannot satisfy the reference session. SUPABASE_ONLY=1
        disables all network fallback and returns whatever completed bars exist.
        SUPABASE_AS_OF_{A_SHARE,HK,US} pins that read to the scan's session.
        """
        if as_of is None and self._get_market(stock_code) in ("a_share", "hk"):
            as_of = reference_date(stock_code)
        if os.environ.get("SUPABASE_ONLY") == "1":
            if not (os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY")):
                logger.error("[StockDataFetcher] SUPABASE_ONLY=1 but credentials are missing")
                return pd.DataFrame()
            try:
                pinned = os.environ.get(
                    f"SUPABASE_AS_OF_{self._get_market(stock_code).upper()}"
                )
                if pinned:
                    # Freeze downstream reads to the scan's completed session.
                    # Older explicit history queries stay older; newer clocks
                    # must not admit bars that the scan never validated.
                    as_of = min(pd.Timestamp(as_of or pinned), pd.Timestamp(pinned)).strftime(
                        "%Y-%m-%d"
                    )
                from .supabase_store import get_bars
                stored = drop_zero_volume_bars(
                    _through_session(get_bars(stock_code), as_of), stock_code
                )
                return stored.tail(days).reset_index(drop=True)
            except Exception as e:
                logger.error(f"[StockDataFetcher] Supabase-only read failed for {stock_code}: {e}")
                return pd.DataFrame()
        if os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY"):
            try:
                return self._fetch_with_store(stock_code, days, providers, as_of, min_rows)
            except Exception as e:
                # Store read/write failed. The network chain still answers,
                # but nothing is persisted, so every later Supabase-only
                # step (regime, ledger, review) silently misses this
                # session. Say so instead of falling back in silence.
                logger.warning(
                    "[StockDataFetcher] store path failed for %s (%s: %s); "
                    "falling back to network WITHOUT persisting",
                    stock_code, type(e).__name__, e,
                )
        return self._fetch_network(stock_code, days, providers, as_of, min_rows)

    def _fetch_with_store(self, stock_code, days, providers, as_of, min_rows=None):
        from .supabase_store import get_bars, upsert_bars

        # Stored Yahoo half-day placeholders are filtered before watermark
        # checks so a bad trailing bar triggers a refetch from real providers.
        stored = drop_zero_volume_bars(
            _through_session(get_bars(stock_code), as_of), stock_code
        )
        required = (min(days, 50) if days >= 50 else 1) if min_rows is None else min_rows
        if stored.empty:
            df = self._fetch_network(stock_code, days, providers, as_of, min_rows)
            if not df.empty:
                upsert_bars(stock_code, df, source="network")
                if (as_of is not None and pd.to_datetime(df["date"]).max().normalize()
                        == pd.Timestamp(as_of)):
                    self._store_refreshed.add((stock_code, str(as_of)))
            return df
        last = stored["date"].max().normalize()
        store_adequate = len(stored) >= required
        refresh_key = (stock_code, str(as_of)) if as_of is not None else None
        refresh_current = (as_of is not None and last == pd.Timestamp(as_of)
                           and refresh_key not in self._store_refreshed)
        if ((as_of is None or last >= pd.Timestamp(as_of)) and len(stored) >= required
                and not refresh_current):
            return stored.tail(days).reset_index(drop=True)
        if refresh_current:
            # A bar stored while the session was live must not become the final
            # close merely because the clock passed 15:00/16:00. Revalidate it
            # once per code/session; on failure, fall back to the prior close.
            stored = stored.loc[stored["date"].dt.normalize() < pd.Timestamp(as_of)].copy()
        # only the gap beyond the watermark is fetched
        gap_days = max(30, days - len(stored))
        tail_min_rows = 1 if store_adequate else min_rows
        df = self._fetch_network(stock_code, gap_days, providers, as_of, tail_min_rows)
        if not df.empty:
            # Stored bars can sit on an older forward-adjustment basis than a
            # fresh fetch; concatenating them invents a fake jump at the seam.
            from ..utils.cache import detect_adjustment_change

            changed = detect_adjustment_change(stored, df) if not stored.empty else None
            if changed:
                logger.warning(
                    "[%s] stored bars are on a different adjustment basis "
                    "(max deviation %.2f%% on %s) — refetching the full window",
                    stock_code, changed["max_deviation"] * 100, changed["worst_date"],
                )
                full = self._fetch_network(stock_code, days + 20, providers, as_of, min_rows)
                if not full.empty:
                    upsert_bars(stock_code, full, source="network")
                    if (refresh_current and pd.to_datetime(full["date"]).max().normalize()
                            == pd.Timestamp(as_of)):
                        self._store_refreshed.add(refresh_key)
                    return full.tail(days).reset_index(drop=True)
            upsert_bars(stock_code, df, source="network")
            stored = (pd.concat([stored, df])
                      .drop_duplicates(subset=["date"], keep="last")
                      .sort_values("date"))
        if (refresh_current and not stored.empty
                and stored["date"].max().normalize() == pd.Timestamp(as_of)):
            self._store_refreshed.add(refresh_key)
        return stored.tail(days).reset_index(drop=True)

    def _fetch_network(
        self, stock_code: str, days: int = 120, providers: Optional[List[str]] = None,
        as_of: Optional[str] = None, min_rows: Optional[int] = None,
    ) -> pd.DataFrame:
        """Fetch stock data with automatic provider fallback.

        Args:
            stock_code: Stock code (e.g., 000001.SZ, 0700.HK, AAPL)
            days: Number of days to fetch
            providers: Optional list of provider names to use (e.g., ['baostock', 'akshare'])
                     If None, tries all providers in market-specific order.
            min_rows: Minimum history required before a fresh response is accepted.

        Returns:
            DataFrame with columns: date, open, high, low, close, volume
        """
        tried_providers = []
        market = self._get_market(stock_code)
        best = None  # (last_date, row_count, df, provider) — freshest, then longest
        min_rows = (min(days, 50) if days >= 50 else 1) if min_rows is None else min_rows
        if as_of is None and market in ("a_share", "hk"):
            as_of = reference_date(stock_code)

        # Get provider order for this market
        if providers:
            provider_order = providers
        else:
            from ..utils.config import get_config

            configured = (
                get_config().get_section("data_providers").get("priority", {})
            )
            provider_order = configured.get(market) or MARKET_PROVIDER_ORDER.get(
                market, ["yfinance"]
            )

        logger.info(
            f"[StockDataFetcher] Market: {market}, Provider order: {provider_order}"
        )

        for provider_name in provider_order:
            provider = self._get_provider_by_name(provider_name)
            if provider is None:
                logger.debug(
                    f"[StockDataFetcher] Provider {provider_name} not available"
                )
                continue

            tried_providers.append(provider.name)
            logger.info(f"[StockDataFetcher] Trying {provider.name} for {stock_code}")

            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(provider.fetch, stock_code, days, 1, 1.0)
            try:
                # overseas runners reach CN endpoints slowly; 10s cut off valid
                # backup responses and left stale primary data in place
                df = future.result(timeout=20)
            except FutureTimeoutError:
                logger.warning(
                    f"[StockDataFetcher] {provider.name} timed out after 20s for {stock_code}"
                )
                continue
            except Exception as e:
                # Any provider error must fall through to the next provider,
                # not kill the whole fallback chain.
                logger.warning(
                    f"[StockDataFetcher] {provider.name} failed for {stock_code}: {e}"
                )
                continue
            finally:
                executor.shutdown(wait=False)

            df = drop_zero_volume_bars(_through_session(df, as_of), stock_code)
            if not df.empty:
                last = pd.to_datetime(df["date"].iloc[-1]).normalize()
                if best is None or (last, len(df)) > (best[0], best[1]):
                    best = (last, len(df), df, provider.name)
                if as_of is None or last >= pd.Timestamp(as_of):
                    if len(df) >= min_rows:
                        logger.info(
                            f"[StockDataFetcher] Success with {provider.name} ({len(df)} rows) "
                            f"{stock_code} last={last.date()} as_of={as_of}"
                        )
                        return df
                    logger.warning(
                        f"[StockDataFetcher] {provider.name} current but short for "
                        f"{stock_code} ({len(df)} rows < {min_rows}); trying next source"
                    )
                    continue
                logger.warning(
                    f"[StockDataFetcher] {provider.name} stale for {stock_code} "
                    f"(last {last.date()} < {as_of}); trying next source"
                )
                continue

            logger.warning(
                f"[StockDataFetcher] {provider.name} returned empty data for {stock_code}"
            )

        if best is not None:
            logger.warning(
                f"[StockDataFetcher] No adequate current source for {stock_code}; "
                f"using freshest/longest ({best[3]}, {best[1]} rows, last {best[0].date()})"
            )
            return best[2]
        logger.error(
            f"[StockDataFetcher] All providers failed for {stock_code}. "
            f"Tried: {', '.join(tried_providers)}"
        )
        return pd.DataFrame()


# Global instance
_fetcher: Optional[StockDataFetcher] = None


def get_data_fetcher() -> StockDataFetcher:
    """Get global data fetcher instance."""
    global _fetcher
    if _fetcher is None:
        _fetcher = StockDataFetcher()
    return _fetcher


def _market_of(stock_code: str) -> str:
    code_upper = stock_code.upper()
    if code_upper.endswith(".SH") or code_upper.endswith(".SZ"):
        return "a_share"
    if code_upper.endswith(".HK"):
        return "hk"
    return "us"


def reference_date(stock_code: str, now=None) -> str:
    """Latest COMPLETED session for the stock's market (exchange local calendar).

    Uses XSHG / XHKG / XNYS session close times (handles HK/US holidays, HK
    half-day closes and US DST), falling back to business days only offline.
    Used to reject stale-but-non-empty provider responses.
    """
    return reference_session(_market_of(stock_code), now=now).strftime("%Y-%m-%d")


def fetch_stock_data(
    stock_code: str, days: int = 120, providers: Optional[List[str]] = None,
    as_of: Optional[str] = None, min_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Convenience function to fetch stock data.

    Args:
        stock_code: Stock code
        days: Number of days to fetch
        providers: Optional list of provider names to use
        min_rows: Minimum history required before a fresh response is accepted

    Returns:
        DataFrame with stock data or empty DataFrame on failure
    """
    return get_data_fetcher().fetch(
        stock_code, days=days, providers=providers, as_of=as_of, min_rows=min_rows
    )


# A-share index code mapping
A_SHARE_INDICES = {
    "000001": "上证指数",
    "000002": "上证A股",
    "000003": "上证B股",
    "000016": "上证50",
    "000300": "沪深300",
    "000905": "中证500",
    "000852": "中证1000",
    "399001": "深证成指",
    "399005": "中小板指",
    "399006": "创业板指",
    "399673": "创业板50",
    "899050": "北证50",
}


def fetch_index_data(index_code: str, days: int = 120) -> pd.DataFrame:
    """Fetch A-share index data.

    Args:
        index_code: Index code (e.g., '000001', '000300', '399001', '399006')
        days: Number of days to fetch

    Returns:
        DataFrame with index data or empty DataFrame on failure
    """
    ak = AKShareProvider()
    df = ak.fetch_index(index_code, days=days)
    return _through_session(df, reference_date("000001.SH"))
