"""Provider fallback must prefer the freshest source, not the first non-empty."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_providers.fetch_stock_data import StockDataFetcher, reference_date


def _df(last, rows=5):
    dates = pd.bdate_range(end=last, periods=rows)
    return pd.DataFrame({"date": dates, "close": [1.0] * rows})


class _P:
    def __init__(self, name, last, rows=5):
        self.name = name
        self._last = last
        self._rows = rows

    def fetch(self, code, days, *a):
        return _df(self._last, self._rows) if self._last else pd.DataFrame()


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

    def test_short_current_source_uses_longer_current_fallback(self):
        f = StockDataFetcher(providers=[
            _P("short", "2026-12-08", rows=30),
            _P("full", "2026-12-08", rows=100),
        ])
        with mock.patch.object(f, "_get_provider_by_name",
                               side_effect=lambda n: {"short": f.providers[0],
                                                      "full": f.providers[1]}[n]):
            df = f.fetch("0700.HK", days=395, providers=["short", "full"],
                         as_of="2026-12-08")
        self.assertEqual(len(df), 100)
        self.assertEqual(str(df["date"].iloc[-1].date()), "2026-12-08")

    def test_stale_long_source_does_not_replace_current_short_source(self):
        f = StockDataFetcher(providers=[
            _P("short", "2026-12-08", rows=30),
            _P("stale", "2026-12-07", rows=100),
        ])
        with mock.patch.object(f, "_get_provider_by_name",
                               side_effect=lambda n: {"short": f.providers[0],
                                                      "stale": f.providers[1]}[n]):
            df = f.fetch("0700.HK", days=395, providers=["short", "stale"],
                         as_of="2026-12-08")
        self.assertEqual(len(df), 30)
        self.assertEqual(str(df["date"].iloc[-1].date()), "2026-12-08")

    def test_all_current_sources_short_returns_longest(self):
        f = StockDataFetcher(providers=[
            _P("short", "2026-12-08", rows=30),
            _P("longer", "2026-12-08", rows=40),
        ])
        with mock.patch.object(f, "_get_provider_by_name",
                               side_effect=lambda n: {"short": f.providers[0],
                                                      "longer": f.providers[1]}[n]):
            df = f.fetch("0700.HK", days=395, providers=["short", "longer"],
                         as_of="2026-12-08")
        self.assertEqual(len(df), 40)
        self.assertEqual(str(df["date"].iloc[-1].date()), "2026-12-08")

    def test_custom_history_requirement_is_forwarded(self):
        f = StockDataFetcher(providers=[
            _P("short", "2026-12-08", rows=100),
            _P("full", "2026-12-08", rows=350),
        ])
        with mock.patch.object(f, "_get_provider_by_name",
                               side_effect=lambda n: {"short": f.providers[0],
                                                      "full": f.providers[1]}[n]):
            df = f.fetch("510300.SH", days=1200, providers=["short", "full"],
                         as_of="2026-12-08", min_rows=300)
        self.assertEqual(len(df), 350)

    def test_fresh_short_store_does_not_short_circuit(self):
        f = StockDataFetcher(providers=[])
        stored = _df("2026-12-08", rows=30)
        full = _df("2026-12-08", rows=350)
        with mock.patch("src.data_providers.supabase_store.get_bars", return_value=stored), \
             mock.patch("src.data_providers.supabase_store.upsert_bars"), \
             mock.patch.object(f, "_fetch_network", return_value=full) as network:
            df = f._fetch_with_store("510300.SH", 1200, None, "2026-12-08", 300)
        self.assertTrue(network.called)
        self.assertEqual(len(df), 350)

    def test_intraday_bar_is_removed_from_network_response(self):
        f = StockDataFetcher(providers=[_P("live", "2026-12-09", rows=5)])
        with mock.patch.object(f, "_get_provider_by_name", return_value=f.providers[0]):
            df = f.fetch("600887.SH", days=5, providers=["live"], as_of="2026-12-08")
        self.assertEqual(len(df), 4)
        self.assertEqual(str(df["date"].iloc[-1].date()), "2026-12-08")

    def test_intraday_store_bar_is_hidden_until_session_close(self):
        f = StockDataFetcher(providers=[])
        f._store_refreshed.add(("600887.SH", "2026-12-08"))
        stored = _df("2026-12-09", rows=5)
        with mock.patch("src.data_providers.supabase_store.get_bars", return_value=stored), \
             mock.patch.object(f, "_fetch_network", side_effect=AssertionError("must not fetch")):
            df = f._fetch_with_store("600887.SH", 4, None, "2026-12-08", 4)
        self.assertEqual(len(df), 4)
        self.assertEqual(str(df["date"].iloc[-1].date()), "2026-12-08")

    def test_dedicated_index_fetch_removes_intraday_bar(self):
        from src.data_providers.fetch_stock_data import fetch_index_data
        with mock.patch("src.data_providers.fetch_stock_data.AKShareProvider") as provider, \
             mock.patch("src.data_providers.fetch_stock_data.reference_date",
                        return_value="2026-12-08"):
            provider.return_value.fetch_index.return_value = _df("2026-12-09", rows=5)
            df = fetch_index_data("000001", days=5)
        self.assertEqual(len(df), 4)
        self.assertEqual(str(df["date"].iloc[-1].date()), "2026-12-08")

    def test_prediction_cache_uses_completed_session(self):
        from scripts.predict import _expected_latest_bar
        with mock.patch("scripts.predict.reference_date", return_value="2026-12-08"):
            self.assertEqual(_expected_latest_bar("600887.SH"), pd.Timestamp("2026-12-08"))

    def test_adequate_store_tail_does_not_reuse_full_min_rows(self):
        f = StockDataFetcher(providers=[])
        stored = _df("2026-12-08", rows=350)
        with mock.patch("src.data_providers.supabase_store.get_bars", return_value=stored), \
             mock.patch("src.data_providers.supabase_store.upsert_bars"), \
             mock.patch.object(f, "_fetch_network", return_value=stored.tail(1)) as network:
            out = f._fetch_with_store("510300.SH", 1200, None, "2026-12-08", 300)
        self.assertEqual(network.call_args.args[4], 1)
        self.assertEqual(len(out), 350)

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
