"""akshare IP rate-limit guard: pause the provider instead of extending the ban."""

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_providers.akshare_provider import AKShareProvider


class TestAkshareRateLimit(unittest.TestCase):
    def setUp(self):
        self.cls = AKShareProvider
        self._saved = (self.cls._cooldown_until, self.cls._last_call)
        self.cls._cooldown_until = 0.0
        self.cls._last_call = 0.0

    def tearDown(self):
        self.cls._cooldown_until, self.cls._last_call = self._saved

    def test_rate_limit_starts_cooldown_and_skips_other_stocks(self):
        p = self.cls()
        self.assertTrue(p._note_error("东方财富 push2 行情服务器断开了连接，当前 IP 被临时限流"))
        self.assertFalse(p._throttle("600036.SH"))
        # the fetcher builds a new provider per stock: cooldown must be shared
        self.assertFalse(self.cls()._throttle("000001.SZ"))

    def test_ordinary_error_does_not_pause_provider(self):
        p = self.cls()
        self.assertFalse(p._note_error("Connection reset by peer"))
        self.assertTrue(p._throttle("600036.SH"))

    def test_cooldown_expires(self):
        p = self.cls()
        p._note_error("限流")
        self.cls._cooldown_until = time.time() - 1
        self.assertTrue(p._throttle("600036.SH"))


if __name__ == "__main__":
    unittest.main()
