"""Provider failover and bounded retry for the LLM chain."""

import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import llm_providers as lp


class _Response:
    def __init__(self, text):
        self.body = json.dumps({"choices": [{"message": {"content": text},
                                             "finish_reason": "stop"}]}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


def _http_error(code):
    return urllib.error.HTTPError("https://x", code, "err", {}, None)


class TestProviderRetry(unittest.TestCase):
    def test_transient_429_is_retried_before_failover(self):
        with mock.patch.object(lp, "configured", return_value=[lp.PROVIDERS[0]]), \
             mock.patch.dict(lp.os.environ, {"MINIMAX_API_KEY": "mm"}), \
             mock.patch.object(lp.urllib.request, "urlopen",
                               side_effect=[_http_error(429), _Response("OK")]) as call, \
             mock.patch.object(lp.time, "sleep") as sleep:
            text, model = lp.chat("hi")
        self.assertEqual((text, model), ("OK", lp.label(lp.PROVIDERS[0])))
        self.assertEqual(call.call_count, 2)
        sleep.assert_called_once()

    def test_auth_error_fails_over_without_retry(self):
        with mock.patch.object(lp, "configured", return_value=list(lp.PROVIDERS)), \
             mock.patch.dict(lp.os.environ, {"MINIMAX_API_KEY": "mm", "DEEPSEEK_API_KEY": "ds"}), \
             mock.patch.object(lp.urllib.request, "urlopen",
                               side_effect=[_http_error(401), _Response("OK")]) as call, \
             mock.patch.object(lp.time, "sleep") as sleep:
            text, model = lp.chat("hi")
        self.assertEqual(model, lp.label(lp.PROVIDERS[1]))
        self.assertEqual(call.call_count, 2)
        sleep.assert_not_called()

    def test_no_configured_key_is_an_error(self):
        with mock.patch.object(lp, "configured", return_value=[]):
            with self.assertRaises(ValueError):
                lp.chat("hi")


if __name__ == "__main__":
    unittest.main()
