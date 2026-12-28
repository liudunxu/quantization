"""Exchange-specific trading calendars for target_date and reference_date."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_providers.fetch_stock_data import reference_date
from src.utils.trading_calendar import (
    market_from_code,
    reference_session,
    shift_trading_days,
    trading_dates,
)

CST = timezone(timedelta(hours=8))


class TestMarketCalendars:
    def test_hk_christmas_is_not_a_trading_day_but_cn_is(self):
        hk = trading_dates("hk", "2026-12-20", "2026-12-29")
        cn = trading_dates("a_share", "2026-12-20", "2026-12-29")
        assert pd.Timestamp("2026-12-25") not in set(hk)
        assert pd.Timestamp("2026-12-25") in set(cn)
        assert shift_trading_days("2026-12-24", 1, market="hk") == pd.Timestamp("2026-12-28")
        assert shift_trading_days("2026-12-24", 1, market="a_share") == pd.Timestamp("2026-12-25")

    def test_us_ignores_cn_golden_week_and_cn_holiday_dates(self):
        # CN market closed 2026-10-01..10-07 (Golden Week); NYSE trades on those days.
        us_next = shift_trading_days("2026-09-30", 1, market="us")
        cn_next = shift_trading_days("2026-09-30", 1, market="a_share")
        assert us_next == pd.Timestamp("2026-10-01")
        assert cn_next > pd.Timestamp("2026-10-07")

    def test_reference_session_hk_after_christmas_morning(self):
        # Monday 2026-12-28 09:00 CST: HK closed Fri 12-25 (Christmas), last close is Thu 12-24.
        now = datetime(2026, 12, 28, 9, 0, tzinfo=CST)
        assert reference_date("0700.HK", now) == "2026-12-24"
        # Same clock time for A-shares references Friday 12-25.
        assert reference_date("600887.SH", now) == "2026-12-25"

    def test_reference_session_respects_hk_half_day_close(self):
        # Christmas Eve HK closes at 12:00 CST, not 16:00.
        assert reference_date("0700.HK", datetime(2026, 12, 24, 11, 30, tzinfo=CST)) == "2026-12-23"
        assert reference_date("0700.HK", datetime(2026, 12, 24, 12, 30, tzinfo=CST)) == "2026-12-24"

    def test_reference_session_us_close_in_beijing_time(self):
        # US session 2026-12-23 closes 2026-12-24 05:00 CST (winter time).
        assert reference_session("us", datetime(2026, 12, 24, 4, 0, tzinfo=CST)) == pd.Timestamp("2026-12-22")
        assert reference_session("us", datetime(2026, 12, 24, 6, 0, tzinfo=CST)) == pd.Timestamp("2026-12-23")
        # Next day 20:00 CST US market has not opened yet; last close is still 12-23 session.
        assert reference_date("AAPL", datetime(2026, 12, 24, 20, 0, tzinfo=CST)) == "2026-12-23"

    def test_market_from_code(self):
        assert market_from_code("0700.HK") == "hk"
        assert market_from_code("000001.SZ") == "a_share"
        assert market_from_code("600000.SH") == "a_share"
        assert market_from_code("AAPL") == "us"
