"""Provider fallback must prefer the freshest source, not the first non-empty."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_providers.fetch_stock_data import StockDataFetcher, reference_date


def _df(last):
    dates = pd.bdate_range(end=last, periods=5)
    return pd.DataFrame({"date": dates, "close": [1.0] * 5})


class _P:
    def __init__(self, name, last):
        self.name = name
        self._last = last

    def fetch(self, code, days, *a):
        return _df(self._last) if self._last else pd.DataFrame()


class TestFreshnessFallback(unittest.TestCase):
    def test_stale_first_source_is_skipped(self):
        f = StockDataFetcher(providers=[_P("stale", "2026-12-07"), _P("fresh", "2026-12-08")])
        with mock.patch.object(f, "_get_provider_by_name",
                               side_effect=lambda n: {"stale": f.providers[0],
                                                      "fresh": f.providers[1]}[n]):
            df = f.fetch("600887.SH", days=5, providers=["stale", "fresh"],
                         as_of="2026-12-08")
        self.assertEqual(str(df["date"].iloc[-1].date()), "2026-12-08")

    def test_all_stale_returns_freshest(self):
        f = StockDataFetcher(providers=[_P("a", "2026-12-04"), _P("b", "2026-12-07")])
        with mock.patch.object(f, "_get_provider_by_name",
                               side_effect=lambda n: {"a": f.providers[0],
                                                      "b": f.providers[1]}[n]):
            df = f.fetch("600887.SH", days=5, providers=["a", "b"], as_of="2026-12-08")
        self.assertEqual(str(df["date"].iloc[-1].date()), "2026-12-07")

    def test_reference_before_close_is_previous_session(self):
        from datetime import datetime, timedelta, timezone
        cst = timezone(timedelta(hours=8))
        self.assertEqual(reference_date("600887.SH", datetime(2026, 12, 9, 10, tzinfo=cst)),
                         "2026-12-08")
        self.assertEqual(reference_date("600887.SH", datetime(2026, 12, 9, 15, tzinfo=cst)),
                         "2026-12-09")
        self.assertEqual(reference_date("0700.HK", datetime(2026, 12, 9, 15, tzinfo=cst)),
                         "2026-12-08")  # HK closes 16:00


if __name__ == "__main__":
    unittest.main()
