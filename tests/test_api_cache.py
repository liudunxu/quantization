"""Supabase read-through API cache."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_providers import api_cache


class TestApiCache(unittest.TestCase):
    def test_without_supabase_calls_fetch_directly(self):
        fetch = mock.Mock(return_value={"fresh": True})
        with mock.patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_KEY": ""}):
            self.assertEqual(api_cache.cached_json("x", "key", 60, fetch), {"fresh": True})
        fetch.assert_called_once_with()

    def test_cache_hit_including_empty_list_avoids_fetch(self):
        fetch = mock.Mock()
        with mock.patch.dict(os.environ, {"SUPABASE_URL": "https://example", "SUPABASE_KEY": "key"}), \
             mock.patch.object(api_cache, "_read", return_value=[]):
            self.assertEqual(api_cache.cached_json("x", "key", 60, fetch), [])
        fetch.assert_not_called()

    def test_miss_fetches_and_writes_with_conflict_key(self):
        with mock.patch.dict(os.environ, {"SUPABASE_URL": "https://example", "SUPABASE_KEY": "key"}), \
             mock.patch.object(api_cache, "_read", return_value=None), \
             mock.patch("src.data_providers.supabase_store.upsert_rows", return_value=1) as upsert:
            result = api_cache.cached_json("x", "key", 60, lambda: {"fresh": True})
        self.assertEqual(result, {"fresh": True})
        self.assertEqual(upsert.call_args.kwargs["on_conflict"], "provider,cache_key")
        row = upsert.call_args.args[1][0]
        self.assertEqual((row["provider"], row["cache_key"]), ("x", "key"))
        self.assertEqual(row["payload"], {"fresh": True})

    def test_cache_failures_fall_back_to_fetch(self):
        with mock.patch.dict(os.environ, {"SUPABASE_URL": "https://example", "SUPABASE_KEY": "key"}), \
             mock.patch.object(api_cache, "_read", side_effect=RuntimeError("read failed")), \
             mock.patch("src.data_providers.supabase_store.upsert_rows",
                        side_effect=RuntimeError("write failed")):
            result = api_cache.cached_json("x", "key", 60, lambda: {"fresh": True})
        self.assertEqual(result, {"fresh": True})

    def test_cache_when_false_skips_write(self):
        with mock.patch.dict(os.environ, {"SUPABASE_URL": "https://example", "SUPABASE_KEY": "key"}), \
             mock.patch.object(api_cache, "_read", return_value=None), \
             mock.patch("src.data_providers.supabase_store.upsert_rows") as upsert:
            result = api_cache.cached_json("x", "key", 60, lambda: {"text": ""},
                                           cache_when=lambda payload: bool(payload["text"]))
        self.assertEqual(result, {"text": ""})
        upsert.assert_not_called()

    def test_read_rejects_expired_payload_and_escapes_key(self):
        expired = [{"payload": {"old": True}, "expires_at": "2000-01-01T00:00:00+00:00"}]
        with mock.patch("src.data_providers.supabase_store.get_rows", return_value=expired) as get:
            self.assertIsNone(api_cache._read("open router", "a/b:c"))
        query = get.call_args.args[1]
        self.assertIn("open%20router", query)
        self.assertIn("a%2Fb%3Ac", query)

    def test_fetch_failure_serves_expired_row_without_rewriting(self):
        stale = {"payload": {"old": True}, "expires_at": "2000-01-01T00:00:00+00:00"}
        fetch = mock.Mock(side_effect=RuntimeError("rate limited"))
        with mock.patch.dict(os.environ, {"SUPABASE_URL": "https://example", "SUPABASE_KEY": "key"}), \
             mock.patch.object(api_cache, "_read", return_value=None), \
             mock.patch.object(api_cache, "_row", return_value=stale), \
             mock.patch("src.data_providers.supabase_store.upsert_rows") as upsert:
            result = api_cache.cached_json("x", "key", 60, fetch)
        self.assertEqual(result, {"old": True})
        upsert.assert_not_called()

    def test_fetch_failure_without_any_row_raises(self):
        fetch = mock.Mock(side_effect=RuntimeError("rate limited"))
        with mock.patch.dict(os.environ, {"SUPABASE_URL": "https://example", "SUPABASE_KEY": "key"}), \
             mock.patch.object(api_cache, "_read", return_value=None), \
             mock.patch.object(api_cache, "_row", return_value=None):
            with self.assertRaises(RuntimeError):
                api_cache.cached_json("x", "key", 60, fetch)

    def test_fetch_failure_with_unreadable_store_raises(self):
        fetch = mock.Mock(side_effect=RuntimeError("rate limited"))
        with mock.patch.dict(os.environ, {"SUPABASE_URL": "https://example", "SUPABASE_KEY": "key"}), \
             mock.patch.object(api_cache, "_read", return_value=None), \
             mock.patch.object(api_cache, "_row", side_effect=RuntimeError("store down")):
            with self.assertRaises(RuntimeError):
                api_cache.cached_json("x", "key", 60, fetch)


if __name__ == "__main__":
    unittest.main()
