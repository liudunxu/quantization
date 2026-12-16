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

    def test_upsert_accepts_explicit_conflict_target(self):
        row = {"date": "2026-12-16", "code": "X", "title": "news"}
        with mock.patch.object(store, "_req", return_value=None) as rq:
            store.upsert_rows("news", [row], on_conflict="date,code,title")
        self.assertEqual(rq.call_args.args[1], "news?on_conflict=date,code,title")

    def test_snapshot_uses_date_kind_conflict_target(self):
        with mock.patch.object(store, "upsert_rows", return_value=1) as upsert:
            store.save_snapshot("regime", {"markets": {}}, date="2026-12-16")
        self.assertEqual(upsert.call_args.kwargs["on_conflict"], "date,kind")

    def test_upsert_drops_unusable_rows_and_logs_them(self):
        df = _df("2026-12-08", rows=3)
        df.loc[df.index[1], "volume"] = float("nan")
        df.loc[df.index[2], "close"] = float("inf")
        with mock.patch.object(store, "_req", return_value=None) as rq, \
             self.assertLogs(store.logger, level="WARNING") as logs:
            n = store.upsert_bars("0700.HK", df, source="yfinance")
        self.assertEqual(n, 1)
        self.assertEqual(len(rq.call_args.args[2]), 1)
        self.assertIn("dropped 2 unusable row(s)", " ".join(logs.output))

    def test_upsert_writes_nothing_when_every_row_is_unusable(self):
        df = _df("2026-12-08", rows=2)
        df["open"] = float("nan")
        with mock.patch.object(store, "_req", return_value=None) as rq:
            self.assertEqual(store.upsert_bars("0700.HK", df), 0)
        self.assertFalse(rq.called)

    def test_request_body_never_carries_non_finite_values(self):
        with mock.patch.object(store, "BASE", "https://example"), \
             mock.patch.object(store, "KEY", "key"), \
             mock.patch("urllib.request.urlopen",
                        side_effect=AssertionError("must not send")):
            with self.assertRaises(ValueError):
                store._req("POST", "bars", [{"close": float("nan")}])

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

    def test_store_failure_is_logged_and_falls_back_without_persisting(self):
        from src.data_providers.fetch_stock_data import StockDataFetcher
        f = StockDataFetcher(providers=[])
        fallback = _df("2026-12-08", rows=5)
        with mock.patch.dict("os.environ", {"SUPABASE_ONLY": "",
                                            "SUPABASE_URL": "https://example",
                                            "SUPABASE_KEY": "key"}), \
             mock.patch.object(f, "_fetch_with_store", side_effect=RuntimeError("boom")), \
             mock.patch.object(f, "_fetch_network", return_value=fallback) as network, \
             self.assertLogs("src.data_providers.fetch_stock_data", level="WARNING") as logs:
            out = f.fetch("0700.HK", days=5, as_of="2026-12-08")
        self.assertTrue(network.called)
        self.assertEqual(len(out), 5)
        joined = " ".join(logs.output)
        self.assertIn("store path failed", joined)
        self.assertIn("WITHOUT persisting", joined)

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
