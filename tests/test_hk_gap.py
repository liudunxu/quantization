"""HK open-gap estimate: hit-rate math and the non-tradable caveat."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.hk_gap import CAVEAT, _us_returns, gap_stats


def _stats(close, opens, adr):
    with mock.patch("scripts.hk_gap.reference_date",
                    return_value=close.index[-1].strftime("%Y-%m-%d")):
        return gap_stats(close, opens, adr)


class TestGapStats(unittest.TestCase):
    def test_hit_rate_and_latest_direction(self):
        dates = pd.bdate_range("2026-01-01", periods=100)
        close = pd.Series(np.linspace(100, 110, 100), index=dates)
        # open gaps up exactly when the PREVIOUS ADR session rose: perfect predictor
        adr = pd.Series(np.tile([0.01, -0.01], 50), index=dates)
        opens = close.shift(1) * (1 + np.sign(adr.shift(1)) * 0.01)
        opens.iloc[0] = close.iloc[0]
        st = _stats(close, opens, adr)
        self.assertIsNotNone(st)
        self.assertGreater(st["hit_rate"], 0.9)
        # Historical scoring uses the prior ADR, but the current forecast uses
        # the same-date US session that closed after the last HK session.
        self.assertEqual(st["direction"], int(np.sign(adr.iloc[-1])))
        self.assertEqual(st["adr_ret"], adr.iloc[-1])

    def test_stale_adr_preserves_history_but_emits_no_current_direction(self):
        dates = pd.bdate_range("2026-01-01", periods=100)
        close = pd.Series(np.linspace(100, 110, 100), index=dates)
        adr = pd.Series(np.tile([0.01, -0.01], 50), index=dates)
        opens = close.shift(1) * (1 + np.sign(adr.shift(1)) * 0.01)
        opens.iloc[0] = close.iloc[0]

        fresh = _stats(close, opens, adr)
        stale = _stats(close, opens, adr.iloc[:-1])

        self.assertEqual(stale["n"], fresh["n"])
        self.assertEqual(stale["hits"], fresh["hits"])
        self.assertEqual(stale["hit_rate"], fresh["hit_rate"])
        self.assertIsNone(stale["adr_ret"])
        self.assertEqual(stale["direction"], 0)

    def test_old_hk_and_adr_histories_emit_no_current_direction(self):
        dates = pd.bdate_range("2026-01-01", periods=100)
        close = pd.Series(np.linspace(100, 110, 100), index=dates)
        adr = pd.Series(np.tile([0.01, -0.01], 50), index=dates)
        opens = close.shift(1) * (1 + np.sign(adr.shift(1)) * 0.01)
        opens.iloc[0] = close.iloc[0]
        with mock.patch("scripts.hk_gap.reference_date", return_value="2026-12-11"):
            st = gap_stats(close, opens, adr)
        self.assertEqual(st["n"], 99)
        self.assertIsNone(st["adr_ret"])
        self.assertEqual(st["direction"], 0)

    def test_too_few_samples_returns_none(self):
        dates = pd.bdate_range("2026-01-01", periods=10)
        close = pd.Series(np.arange(10, dtype=float) + 100, index=dates)
        adr = pd.Series(0.01, index=dates)
        self.assertIsNone(_stats(close, close * 1.01, adr))

    def test_caveat_states_non_tradable(self):
        self.assertIn("无法用于当日建仓", CAVEAT)
        self.assertIn("不含交易成本", CAVEAT)

    def test_reused_adr_session_not_double_counted_across_hk_holiday_gap(self):
        # HK trades while US is shut for Thanksgiving: the next HK session must
        # not reuse an ADR session that an earlier HK session already consumed.
        hk_idx = pd.bdate_range("2026-01-05", periods=120)
        close = pd.Series(100.0, index=hk_idx)
        opens = pd.Series(101.0, index=hk_idx)  # constant +1% gap != 0
        # 10 US-only closures make some HK sessions share one ADR predecessor.
        us_holidays = {pd.bdate_range("2026-01-05", periods=120)[i].strftime("%Y-%m-%d")
                       for i in range(2, 100, 9)}
        us_days = [d for d in pd.bdate_range("2026-01-01", periods=140)
                   if d.strftime("%Y-%m-%d") not in us_holidays]
        adr = pd.Series([0.01 if i % 2 == 0 else -0.01 for i in range(len(us_days))],
                        index=pd.DatetimeIndex(us_days))
        with mock.patch("scripts.hk_gap.reference_date", return_value=hk_idx[-1].strftime("%Y-%m-%d")):
            st = gap_stats(close, opens, adr)
        self.assertIsNotNone(st)
        expected_dates = []
        for t in hk_idx[1:]:  # first bar has NaN gap (no previous HK close)
            prior = adr.index[adr.index < t]
            if not len(prior):
                continue
            ad = prior[-1]
            if expected_dates and expected_dates[-1] == ad:
                continue
            expected_dates.append(ad)
        self.assertEqual(st["n"], len(expected_dates))
        self.assertLess(st["n"], len(hk_idx) - 1)

    def test_dead_smicy_replaced_by_hkex_adr(self):
        from scripts.hk_gap import ADR
        self.assertNotIn("SMICY", ADR.values())
        self.assertEqual(ADR.get("0388.HK"), "HKXCY")


class TestUsReturnsCache(unittest.TestCase):
    def test_download_serialized_without_nan_and_rebuilt(self):
        dates = pd.bdate_range("2026-01-01", periods=5)
        df = pd.DataFrame({"Close": [100.0, 101.0, 102.0, 103.0, 104.0]}, index=dates)
        captured = {}

        def fake_cache(provider, key, ttl, fetch, cache_when=None):
            payload = fetch()
            captured["payload"] = payload
            return payload

        with mock.patch("scripts.hk_gap.yf.download", return_value=df), \
             mock.patch("scripts.hk_gap.cached_json", side_effect=fake_cache):
            s = _us_returns("TCEHY")
        self.assertEqual(len(s), 4)  # leading pct_change NaN dropped before caching
        self.assertFalse(s.isna().any())
        self.assertEqual(captured["payload"]["index"][0], "2026-01-02")
        self.assertAlmostEqual(s.iloc[0], 0.01, places=9)

    def test_stale_cache_rebuilds_series_without_download(self):
        payload = {"index": ["2026-01-02", "2026-01-05"], "values": [0.01, -0.02]}
        with mock.patch("scripts.hk_gap.yf.download") as dl, \
             mock.patch("scripts.hk_gap.cached_json", return_value=payload):
            s = _us_returns("TCEHY")
        dl.assert_not_called()
        self.assertEqual(list(s.values), [0.01, -0.02])
        self.assertEqual(s.index[0], pd.Timestamp("2026-01-02"))

    def test_empty_download_returns_none(self):
        with mock.patch("scripts.hk_gap.yf.download", return_value=pd.DataFrame()), \
             mock.patch("scripts.hk_gap.cached_json",
                        side_effect=lambda p, k, t, f, cache_when=None: f()):
            self.assertIsNone(_us_returns("TCEHY"))


if __name__ == "__main__":
    unittest.main()
