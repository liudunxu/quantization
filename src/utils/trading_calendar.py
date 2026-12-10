"""Trading-calendar helpers.

`target_date` used to be `last_bar + BDay(n)`, which ignores exchange
holidays and happily lands on a non-trading day (Spring Festival, National Day,
US holidays). This module shifts by real trading days when a calendar can be
fetched and degrades to business days otherwise.

Note: the calendar comes from the CN exchange schedule and is reused for HK/US
codes. It is still closer than plain business days; a market-specific calendar
would be the proper fix.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache

import pandas as pd

logger = logging.getLogger(__name__)

# lru_cache does not stop concurrent callers from running the body, so every
# scan thread used to miss the cache and fetch the calendar at once. akshare
# decodes it with a V8 engine (py_mini_racer) whose global address pool
# aborts the whole process when two threads initialize it simultaneously
# ("Check failed: !pool->IsInitialized()"), which killed parallel scans.
_CALENDAR_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _calendar_cached() -> pd.DatetimeIndex:
    """Real trading calendar if akshare is available, else business days.

    Cached for the process lifetime: fetching it is slow and it only changes
    when next year's schedule is published.
    """
    try:
        import akshare as ak

        df = ak.calendar_trade_date_hist_sina()
        cal = pd.DatetimeIndex(sorted(pd.to_datetime(df["trade_date"])))
        if len(cal):
            return cal
    except Exception as e:  # offline, rate-limited, API renamed...
        logger.warning("trading calendar unavailable (%s); using business days", e)
    return pd.bdate_range("2015-01-01", pd.Timestamp.today() + pd.Timedelta(days=400))


def _calendar() -> pd.DatetimeIndex:
    """Trading calendar, fetched by at most one thread at a time."""
    with _CALENDAR_LOCK:
        return _calendar_cached()


def shift_trading_days(last_date, n: int = 1) -> pd.Timestamp:
    """The n-th trading day strictly after `last_date`."""
    d = pd.Timestamp(last_date).normalize()
    if n <= 0:
        return d
    cal = _calendar()
    pos = cal.searchsorted(d, side="right")
    if pos + n - 1 < len(cal):
        return pd.Timestamp(cal[pos + n - 1])
    # Past the published calendar: fall back to business days.
    return (d + pd.tseries.offsets.BDay(n)).normalize()
