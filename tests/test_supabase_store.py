"""Supabase store: watermark read and idempotent upsert."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_providers import supabase_store as store


def _df(last, rows=3):
    dates = pd.bdate_range(end=last, periods=rows)
    return pd.DataFrame({"date": dates, "open": [1.0] * rows, "high": [1.0] * rows,
                         "low": [1.0] * rows, "close": [1.0] * rows, "volume": [100.0] * rows})


class TestStore(unittest.TestCase):
    def test_upsert_posts_merge_records(self):
        with mock.patch.object(store, "_req", return_value=None) as rq:
            n = store.upsert_bars("X", _df("2026-12-08"), source="tencent")
        self.assertEqual(n, 3)
        method, path, body = rq.call_args.args
        self.assertEqual(method, "POST")
        self.assertEqual(path, "bars")
        self.assertEqual(len(body), 3)
        self.assertEqual(body[0]["source"], "tencent")
        self.assertIn("date", body[0])

    def test_get_bars_empty_returns_empty_df(self):
        with mock.patch.object(store, "_req", return_value=[]):
            self.assertTrue(store.get_bars("X").empty)


class TestStoreFetchPath(unittest.TestCase):
    def test_supabase_only_returns_completed_store_bars_without_network(self):
        from src.data_providers.fetch_stock_data import StockDataFetcher
        f = StockDataFetcher(providers=[])
        stored = _df("2026-12-09", rows=5)
        with mock.patch.dict("os.environ", {"SUPABASE_ONLY": "1",
                                            "SUPABASE_URL": "https://example",
                                            "SUPABASE_KEY": "key"}), \
             mock.patch("src.data_providers.supabase_store.get_bars", return_value=stored), \
             mock.patch.object(f, "_fetch_network", side_effect=AssertionError("must not fetch")):
            out = f.fetch("600887.SH", days=4, as_of="2026-12-08")
        self.assertEqual(len(out), 4)
        self.assertEqual(str(out["date"].iloc[-1].date()), "2026-12-08")

    def test_supabase_only_pins_market_session_across_close(self):
        from src.data_providers.fetch_stock_data import StockDataFetcher
        f = StockDataFetcher(providers=[])
        stored = _df("2026-12-09", rows=5)
        with mock.patch.dict("os.environ", {"SUPABASE_ONLY": "1",
                                            "SUPABASE_AS_OF_A_SHARE": "2026-12-08",
                                            "SUPABASE_URL": "https://example",
                                            "SUPABASE_KEY": "key"}), \
             mock.patch("src.data_providers.supabase_store.get_bars", return_value=stored), \
             mock.patch("src.data_providers.fetch_stock_data.reference_date",
                        return_value="2026-12-09"), \
             mock.patch.object(f, "_fetch_network", side_effect=AssertionError("must not fetch")):
            out = f.fetch("600887.SH", days=4)
        self.assertEqual(len(out), 4)
        self.assertEqual(str(out["date"].iloc[-1].date()), "2026-12-08")

    def test_supabase_only_without_credentials_never_falls_back_to_network(self):
        from src.data_providers.fetch_stock_data import StockDataFetcher
        f = StockDataFetcher(providers=[])
        with mock.patch.dict("os.environ", {"SUPABASE_ONLY": "1",
                                            "SUPABASE_URL": "", "SUPABASE_KEY": ""}), \
             mock.patch.object(f, "_fetch_network", side_effect=AssertionError("must not fetch")):
            out = f.fetch("600887.SH", days=4, as_of="2026-12-08")
        self.assertTrue(out.empty)

    def test_fresh_store_short_circuits_network(self):
        from src.data_providers.fetch_stock_data import StockDataFetcher
        f = StockDataFetcher(providers=[])
        f._store_refreshed.add(("600887.SH", "2026-12-08"))
        fresh = _df("2026-12-08", rows=5)
        with mock.patch("src.data_providers.supabase_store.get_bars", return_value=fresh), \
             mock.patch.object(f, "_fetch_network", side_effect=AssertionError("must not fetch")):
            out = f._fetch_with_store("600887.SH", 5, None, "2026-12-08")
        self.assertEqual(str(out["date"].iloc[-1].date()), "2026-12-08")

    def test_current_store_bar_is_refetched_when_session_becomes_complete(self):
        from src.data_providers.fetch_stock_data import StockDataFetcher
        f = StockDataFetcher(providers=[])
        stored = _df("2026-12-08", rows=5)
        stored.loc[stored.index[-1], "close"] = 100.0  # old intraday snapshot
        final = stored.copy()
        final.loc[final.index[-1], "close"] = 200.0
        with mock.patch("src.data_providers.supabase_store.get_bars", return_value=stored), \
             mock.patch.object(f, "_fetch_network", return_value=final) as network, \
             mock.patch("src.data_providers.supabase_store.upsert_bars", return_value=5):
            out = f._fetch_with_store("600887.SH", 5, None, "2026-12-08")
        self.assertTrue(network.called)
        self.assertEqual(out["close"].iloc[-1], 200.0)
        self.assertIn(("600887.SH", "2026-12-08"), f._store_refreshed)

    def test_stale_store_fetches_only_gap(self):
        from src.data_providers.fetch_stock_data import StockDataFetcher
        f = StockDataFetcher(providers=[])
        stale = _df("2026-12-04")
        with mock.patch("src.data_providers.supabase_store.get_bars", return_value=stale), \
             mock.patch.object(f, "_fetch_network", return_value=_df("2026-12-09")), \
             mock.patch("src.data_providers.supabase_store.upsert_bars", return_value=3) as up:
            out = f._fetch_with_store("600887.SH", 5, None, "2026-12-08")
        self.assertEqual(str(out["date"].iloc[-1].date()), "2026-12-09")
        self.assertTrue(up.called)


if __name__ == "__main__":
    unittest.main()
