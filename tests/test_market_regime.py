"""Basket regime must use every stock, not just the ones with the longest history."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.market_regime import (
    _execution_returns,
    basket_execution_stats,
    basket_regime,
    exposure_from_gap,
    suggested_exposure,
)


def _df(dates, start, end):
    return pd.DataFrame({"date": dates, "close": np.linspace(start, end, len(dates))})


class TestBasketRegime(unittest.TestCase):
    def test_short_history_stocks_still_contribute(self):
        # A covers the whole union window; B and C start 100 rows later.
        # Normalizing at the union's first row used to NaN-out B and C, so the
        # "basket" was really just stock A and flipped with the data source.
        dates = pd.bdate_range("2024-01-01", periods=300)
        dfs = {
            "A": _df(dates, 10, 30),
            "B": _df(dates[-200:], 10, 5),
            "C": _df(dates[-200:], 10, 5),
        }
        reg = basket_regime(dfs)
        self.assertEqual(reg["contributing"], 3)
        self.assertEqual(reg["n"], 3)
        # last normalized values: A=3.0, B=0.5, C=0.5 -> equal-weight mean
        self.assertAlmostEqual(reg["basket"], (3.0 + 0.5 + 0.5) / 3, places=6)

    def test_all_full_history_unchanged(self):
        dates = pd.bdate_range("2024-01-01", periods=300)
        dfs = {"A": _df(dates, 10, 30), "B": _df(dates, 10, 5)}
        reg = basket_regime(dfs)
        self.assertEqual(reg["contributing"], 2)
        self.assertAlmostEqual(reg["basket"], (3.0 + 0.5) / 2, places=6)

    def test_trailing_partial_session_is_cut(self):
        # Only A has a bar on the last date (a provider lagging one session):
        # that row must not be averaged with B/C's ffilled closes.
        dates = pd.bdate_range("2024-01-01", periods=300)
        dfs = {"A": _df(dates, 10, 30), "B": _df(dates[:-1], 10, 20),
               "C": _df(dates[:-1], 10, 20)}
        reg = basket_regime(dfs)
        # last kept date is dates[-2]: A=(10+20*298/299)/10, B=C=20/10 on base 10
        a_norm = (10 + 20 * 298 / 299) / 10
        self.assertAlmostEqual(reg["basket"], (a_norm + 2.0 + 2.0) / 3, places=6)


class TestComputeUniverse(unittest.TestCase):
    def test_default_watchlist_is_not_truncated(self):
        import scripts.market_regime as mr
        dates = pd.bdate_range("2026-01-01", periods=120)
        codes = ["000001.SH", "000002.SH", "000003.SH", "0700.HK"]
        with mock.patch("scripts.scan.load_watchlist", return_value=codes), \
             mock.patch.object(mr, "fetch_stock_data", return_value=_df(dates, 10, 20)) as fetch, \
             mock.patch.object(mr, "etf_volume_spike", return_value=[]):
            result = mr.compute_market_regime()
        self.assertEqual(fetch.call_count, len(codes))
        self.assertEqual(result["markets"]["A股"]["expected"], 3)
    def test_hk_regime_includes_hkma_context(self):
        import scripts.market_regime as mr
        dates = pd.bdate_range("2026-01-01", periods=120)
        with mock.patch.object(mr, "fetch_stock_data", return_value=_df(dates, 10, 20)), \
             mock.patch("src.data_providers.hkma_provider.fetch_liquidity",
                        return_value={"data_date": "2026-12-15", "hibor_1m": 3.74}):
            result = mr.compute_market_regime(codes=["0700.HK", "9988.HK", "1810.HK"])
        self.assertEqual(result["markets"]["港股"]["liquidity"]["hibor_1m"], 3.74)

    def test_execution_stats_are_opt_in(self):
        import scripts.market_regime as mr
        dates = pd.bdate_range("2026-01-01", periods=120)
        codes = ["000001.SH", "000002.SH", "000003.SH"]
        with mock.patch("scripts.scan.load_watchlist", return_value=codes), \
             mock.patch.object(mr, "fetch_stock_data", return_value=_df(dates, 10, 20)), \
             mock.patch.object(mr, "etf_volume_spike", return_value=[]), \
             mock.patch.object(mr, "etf_spike_dates", return_value=set()), \
             mock.patch.object(mr, "basket_execution_stats", return_value={"marker": 1}) as stats, \
             mock.patch.object(mr, "etf_research_basket", return_value={"marker": 2}):
            result = mr.compute_market_regime(execution_stats=True)
        self.assertEqual(stats.call_count, 2)  # published rule + spike-overlay comparison
        self.assertEqual(result["markets"]["A股"]["execution_research"], {"marker": 1})
        self.assertEqual(result["markets"]["A股"]["spike_overlay_research"], {"marker": 1})
        self.assertEqual(result["research_baskets"]["A股宽基ETF"], {"marker": 2})


class TestSpikeFloor(unittest.TestCase):
    def _df(self, spike):
        v = [100.0] * 30
        if spike:
            v[-1] = 300.0
        return pd.DataFrame({"date": pd.bdate_range("2026-01-01", periods=30),
                             "close": [10.0] * 30, "volume": v})

    def test_detects_spike(self):
        import scripts.market_regime as mr
        current = self._df(False)["date"].max().strftime("%Y-%m-%d")
        with mock.patch.object(mr, "fetch_stock_data",
                               side_effect=lambda code, days: self._df(spike=(code == "510300.SH"))), \
             mock.patch.object(mr, "reference_date", return_value=current):
            self.assertEqual(mr.etf_volume_spike(), ["510300.SH"])

    def test_stale_shared_session_does_not_trigger(self):
        import scripts.market_regime as mr
        stale = self._df(True)["date"].max().strftime("%Y-%m-%d")
        with mock.patch.object(mr, "fetch_stock_data", return_value=self._df(True)), \
             mock.patch.object(mr, "reference_date", return_value="2026-12-14"):
            self.assertEqual(mr.etf_volume_spike(session=stale), [])

    def test_no_spike_or_failure_returns_empty(self):
        import scripts.market_regime as mr
        current = self._df(False)["date"].max().strftime("%Y-%m-%d")
        with mock.patch.object(mr, "fetch_stock_data", return_value=self._df(False)), \
             mock.patch.object(mr, "reference_date", return_value=current):
            self.assertEqual(mr.etf_volume_spike(), [])
        with mock.patch.object(mr, "fetch_stock_data", return_value=None), \
             mock.patch.object(mr, "reference_date", return_value=current):
            self.assertEqual(mr.etf_volume_spike(), [])
class TestExecutionReturns(unittest.TestCase):
    def test_close_signal_trades_at_next_open_with_turnover_cost(self):
        dates = pd.bdate_range("2026-01-01", periods=4)
        opens = pd.Series([100.0, 110.0, 99.0, 108.9], index=dates)
        exposure = pd.Series([1.0, 0.0, 1.0, np.nan], index=dates)
        strategy, benchmark, turnover = _execution_returns(opens, exposure, 0.002)
        self.assertEqual(len(strategy), 2)
        self.assertAlmostEqual(strategy.iloc[0], -0.002)
        self.assertAlmostEqual(strategy.iloc[1], 0.098)
        self.assertAlmostEqual(benchmark.iloc[0], -0.1)
        self.assertAlmostEqual(benchmark.iloc[1], 0.1)
        self.assertEqual(turnover.tolist(), [1.0, 1.0])

    def test_historical_spike_overrides_exposure_to_full(self):
        dates = pd.bdate_range("2026-01-01", periods=120)
        df = pd.DataFrame({"date": dates, "close": [100.0] * 120,
                           "open": [100.0] * 120})
        dfs = {"A": df, "B": df.copy(), "C": df.copy()}
        with mock.patch("scripts.market_regime.suggested_exposure", return_value=0.0):
            stats = basket_execution_stats(dfs, spike_dates=[dates[-3]])
        self.assertEqual(stats["spike_days"], 1)
        self.assertTrue(stats["rule"].endswith("+etf_spike"))
        self.assertEqual(stats["strategy"]["rebalances"], 2)
        self.assertEqual(len(stats["subperiods"]), 2)
        self.assertEqual(sum(p["sessions"] for p in stats["subperiods"]), stats["sessions"])

    def test_spike_never_overrides_published_suggested_exposure(self):
        import scripts.market_regime as mr
        dates = pd.bdate_range("2025-01-01", periods=200)
        df = pd.DataFrame({"date": dates, "open": np.linspace(100, 120, 200),
                           "close": np.linspace(100, 120, 200),
                           "volume": [1000.0] * 200})
        codes = ["000001.SZ", "000002.SZ", "000003.SZ", "0700.HK"]
        with mock.patch("scripts.scan.load_watchlist", return_value=codes), \
             mock.patch.object(mr, "fetch_stock_data", return_value=df), \
             mock.patch.object(mr, "etf_volume_spike", return_value=["510300.SH"]), \
             mock.patch.object(mr, "etf_spike_dates", return_value={dates[-5].strftime("%Y-%m-%d")}), \
             mock.patch.object(mr, "etf_research_basket", wraps=mr.etf_research_basket), \
             mock.patch.object(mr, "suggested_exposure", return_value=0.0):
            result = mr.compute_market_regime(execution_stats=True)
        a_reg = result["markets"]["A股"]
        self.assertEqual(a_reg["suggested_exposure"], 0.0)
        self.assertTrue(a_reg["spike_today"])
        self.assertEqual(a_reg["execution_research"]["rule"], "trend_ramp_vol_target")
        self.assertTrue(a_reg["spike_overlay_research"]["rule"].endswith("+etf_spike"))

    def test_etf_research_basket_spike_is_info_only(self):
        import scripts.market_regime as mr
        dates = pd.bdate_range("2025-01-01", periods=200)
        df = pd.DataFrame({"date": dates, "open": np.linspace(100, 120, 200),
                           "close": np.linspace(100, 120, 200),
                           "volume": [1000.0] * 200})
        with mock.patch.object(mr, "fetch_stock_data", return_value=df), \
             mock.patch.object(mr, "etf_volume_spike", return_value=["510300.SH"]), \
             mock.patch.object(mr, "etf_spike_dates", return_value=set()), \
             mock.patch.object(mr, "suggested_exposure", return_value=0.25):
            reg = mr.etf_research_basket()
        self.assertEqual(reg["suggested_exposure"], 0.25)
        self.assertTrue(reg["spike_today"])


class TestSuggestedExposure(unittest.TestCase):
    def test_vol_targeting_only_scales_down(self):
        # full trend signal, calm market -> unchanged
        self.assertEqual(suggested_exposure(0.05, 0.10), 1.0)
        # 30% realized vol -> 15/30 = half
        self.assertEqual(suggested_exposure(0.05, 0.30), 0.5)
        # never levered, even when vol is tiny
        self.assertEqual(suggested_exposure(0.05, 0.01), 1.0)
        # ramp already zero -> stays zero
        self.assertEqual(suggested_exposure(-0.05, 0.60), 0.0)
        # unknown vol -> fall back to the trend ramp
        self.assertEqual(suggested_exposure(0.0, float("nan")), 0.5)
        self.assertEqual(suggested_exposure(0.0, None), 0.5)

    def test_basket_regime_exposes_vol_and_trend_exposure(self):
        dates = pd.bdate_range("2024-01-01", periods=300)
        dfs = {"A": _df(dates, 10, 30), "B": _df(dates, 10, 25)}
        reg = basket_regime(dfs)
        self.assertIn("vol20", reg)
        self.assertEqual(reg["trend_exposure"], exposure_from_gap(reg["gap50"]))
        self.assertLessEqual(reg["suggested_exposure"], reg["trend_exposure"])


class TestExposureFromGap(unittest.TestCase):
    def test_ramp_in_quarter_steps(self):
        self.assertEqual(exposure_from_gap(0.03), 1.0)
        self.assertEqual(exposure_from_gap(0.05), 1.0)  # clamped
        self.assertEqual(exposure_from_gap(0.015), 0.75)
        self.assertEqual(exposure_from_gap(0.0), 0.5)
        self.assertEqual(exposure_from_gap(-0.015), 0.25)
        self.assertEqual(exposure_from_gap(-0.03), 0.0)
        self.assertEqual(exposure_from_gap(-0.0392), 0.0)  # today, A-share basket


if __name__ == "__main__":
    unittest.main()
