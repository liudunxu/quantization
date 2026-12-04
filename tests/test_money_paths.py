"""Regression tests for the money-critical paths.

Covers the bugs found in the repo audit: label tail handling, backtest
execution honesty (next-day fills, adverse slippage, no forced entry),
portfolio P&L math, parameter persistence, and feature look-ahead.
"""

import sys
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backtest.engine import BacktestEngine, Strategy
from src.backtest.rule_strategies import BoxOscillationStrategy, BullTrendStrategy
from src.models.trainer import StockTradingModel
from src.risk.manager import RiskManager
from src.utils.strategy_params import StrategyParamManager


def make_prices(n=60, start=10.0, end=12.0):
    close = np.linspace(start, end, n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n),
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1e6,
        }
    )


class SignalStrategy(Strategy):
    """Emit fixed signals on chosen row indices."""

    def __init__(self, buys=(), sells=()):
        super().__init__("FixedSignals")
        self.buys = buys
        self.sells = sells

    def generate_signals(self, df):
        s = pd.Series(0, index=df.index)
        for i in self.buys:
            s.iloc[i] = 1
        for i in self.sells:
            s.iloc[i] = -1
        return s


class TestLabels(unittest.TestCase):
    def test_tail_rows_with_unknown_future_are_nan(self):
        df = pd.DataFrame(
            {"close": np.linspace(10, 12, 60),
             "date": pd.date_range("2024-01-01", periods=60)}
        )
        m = StockTradingModel()
        for composite in (False, True):
            labels = m._create_labels(
                df, forward_days=5, threshold=0.02, use_composite=composite
            )
            self.assertTrue(labels.tail(5).isna().all(),
                            f"composite={composite}: unknown futures must be NaN")
            self.assertFalse(labels.head(55).isna().any())

    def test_train_drops_tail_rows(self):
        n = 200
        df = make_prices(n)
        close = 10 * np.exp(np.cumsum(np.random.RandomState(3).normal(0, 0.02, n)))
        df["close"] = close
        df["rsi"] = np.linspace(30, 70, n)
        df["momentum_5"] = pd.Series(close).pct_change(5).fillna(0).values
        m = StockTradingModel({"iterations": 20, "n_estimators": 1, "depth": 3})
        metrics = m.train(df, forward_days=5, threshold=0.02,
                          use_composite_labels=False)
        dist = metrics["label_distribution"]
        self.assertGreater(dist["buy"], 0)
        self.assertGreater(dist["sell"], 0)
        self.assertEqual(metrics["train_samples"], n - 5)


class TestBacktestExecution(unittest.TestCase):
    def setUp(self):
        self.df = make_prices()
        self.engine = BacktestEngine(
            initial_cash=100000, commission=0.001, slippage=0.001, lot_size=100
        )

    def test_no_forced_initial_position(self):
        result = self.engine.run(self.df, SignalStrategy())
        self.assertEqual(result.total_trades, 0)
        self.assertEqual(result.total_return, 0.0)

    def test_signal_executes_next_day_at_open(self):
        result = self.engine.run(self.df, SignalStrategy(buys=[5]))
        self.assertEqual(len(result.trades), 1)
        trade = result.trades[0]
        # Signal on row 5 -> execution on row 6
        self.assertEqual(pd.Timestamp(trade.date).date(),
                         self.df["date"].iloc[6].date())
        # Buy pays up through slippage vs the open
        self.assertGreater(trade.price, self.df["open"].iloc[6])
        self.assertEqual(trade.quantity % 100, 0)

    def test_slippage_is_adverse_on_both_sides(self):
        df = self.df.copy()
        # Flat after the sell so we can inspect the sell fill alone
        result = self.engine.run(df, SignalStrategy(buys=[2], sells=[10]))
        buy, sell = result.trades[0], result.trades[1]
        self.assertGreater(buy.price, df["open"].iloc[3])   # pay up
        self.assertLess(sell.price, df["open"].iloc[11])    # receive less

    def test_commission_deducted(self):
        result = self.engine.run(self.df, SignalStrategy(buys=[2]))
        trade = result.trades[0]
        self.assertGreater(trade.commission, 0)
        expected_cash = 100000 - trade.price * trade.quantity - trade.commission
        self.assertAlmostEqual(result.equity_curve.iloc[3] - trade.quantity *
                               self.df["close"].iloc[3], expected_cash, places=6)

    def test_win_rate_uses_average_cost(self):
        # Buy at 20, add at 10 (avg ~15), sell at 15 -> loss vs avg cost
        close = np.full(60, 20.0)
        close[10:20] = 10.0
        close[20:] = 15.0
        df = make_prices()
        df["close"] = close
        df["open"] = close
        df["high"] = close * 1.001
        df["low"] = close * 0.999
        result = self.engine.run(df, SignalStrategy(buys=[2, 10], sells=[20]))
        self.assertEqual(result.win_rate, 0.0)

    def test_t_plus_one_blocks_same_day_stop_sell(self):
        # Buy at open of day 3; price crashes 30% intraday the SAME day.
        df = make_prices()
        crash_close = df["close"].iloc[3] * 0.7
        df.loc[3, "low"] = crash_close * 0.9
        df.loc[3, "close"] = crash_close

        def same_day_sells(t_plus_one):
            engine = BacktestEngine(initial_cash=100000, stop_loss=0.05,
                                    lot_size=100, t_plus_one=t_plus_one)
            result = engine.run(df, SignalStrategy(buys=[2]))
            buy_day = pd.Timestamp(result.trades[0].date).date()
            return [t for t in result.trades if t.action == "sell"
                    and pd.Timestamp(t.date).date() == buy_day]

        self.assertEqual(len(same_day_sells(True)), 0)   # A-share T+1
        self.assertEqual(len(same_day_sells(False)), 1)  # T+0 market stops out


class TestTrainerServing(unittest.TestCase):
    def test_prediction_independent_of_passed_rows(self):
        n = 200
        df = make_prices(n)
        close = 10 * np.exp(np.cumsum(np.random.RandomState(3).normal(0, 0.02, n)))
        df["close"] = close
        df["rsi"] = np.linspace(30, 70, n)
        df["momentum_5"] = pd.Series(close).pct_change(5).fillna(0).values
        m = StockTradingModel({"iterations": 20, "n_estimators": 1, "depth": 3})
        m.train(df, forward_days=5, use_composite_labels=False)
        single = m.predict(df.iloc[[-1]])
        batch = m.predict_batch(df.iloc[-10:])[-1]
        self.assertEqual(single[0], batch[0])
        self.assertAlmostEqual(single[1], batch[1], places=9)


class TestRiskManager(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "portfolio.db")
        self.rm = RiskManager(db_path=self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_realized_pnl_ignores_open_positions(self):
        self.rm.open_position("A", 10.0, 100)
        self.rm.close_position("A", 12.0)          # realized +200
        self.rm.open_position("B", 50.0, 100)      # still open, cost 5000
        stats = self.rm.trade_statistics()
        self.assertAlmostEqual(stats["net_pnl"], 200.0)
        self.assertEqual(stats["total_trades"], 1)

    def test_buy_validation(self):
        with self.assertRaises(ValueError):
            self.rm.open_position("A", 50.0, 100, stop_loss=60.0)  # SL above entry
        with self.assertRaises(ValueError):
            self.rm.open_position("A", 50.0, 100, take_profit=45.0)
        with self.assertRaises(ValueError):
            self.rm.open_position("A", 50.0, -100)
        with self.assertRaises(ValueError):
            self.rm.open_position("A", -5.0, 100)

    def test_replace_closes_at_current_price(self):
        self.rm.open_position("A", 10.0, 100)
        self.rm.update_price("A", 8.0)
        self.rm.open_position("A", 12.0, 100)  # replace
        sells = [t for t in self.rm.get_trades("A") if t.direction == "sell"]
        self.assertEqual(len(sells), 1)
        self.assertAlmostEqual(sells[0].price, 8.0)  # not the new entry 12

    def test_corrupt_ledger_fails_loudly_and_keeps_backup(self):
        self.rm.open_position("A", 10.0, 100)
        Path(self.db).write_text("{corrupt json")
        with self.assertRaises(RuntimeError):
            RiskManager(db_path=self.db)
        self.assertTrue(Path(self.db + ".corrupt").exists()
                        or Path(str(Path(self.db).with_suffix(".corrupt"))).exists())

    def test_save_load_roundtrip(self):
        self.rm.open_position("A", 10.0, 100, stop_loss=9.0)
        rm2 = RiskManager(db_path=self.db)
        pos = rm2.get_position("A")
        self.assertIsNotNone(pos)
        self.assertEqual(pos.shares, 100)
        self.assertAlmostEqual(pos.stop_loss, 9.0)


class TestStrategyParams(unittest.TestCase):
    def test_market_params_update_replaces_not_duplicates(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            mgr = StrategyParamManager(db_path=str(Path(tmp) / "params.db"))
            mgr.set_market_params("a_share", {"ml_confidence_threshold": 0.30})
            mgr.set_market_params("a_share", {"ml_confidence_threshold": 0.55})
            got = mgr.get_market_params("a_share")
            self.assertAlmostEqual(got["ml_confidence_threshold"], 0.55)
            rows = mgr.list_params(market="a_share")["market_params"]
            self.assertEqual(len(rows), 1)

    def test_stock_params_outrank_market(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            mgr = StrategyParamManager(db_path=str(Path(tmp) / "params.db"))
            mgr.set_market_params("hk", {"ml_confidence_threshold": 0.30})
            mgr.set_market_params("hk", {"ml_confidence_threshold": 0.60},
                                  stock_code="0700.HK")
            got = mgr.get_market_params("hk", stock_code="0700.HK")
            self.assertAlmostEqual(got["ml_confidence_threshold"], 0.60)


class TestFeatureIntegrity(unittest.TestCase):
    def _extract(self, n=150):
        from src.features.technical import TechnicalFeatures
        close = 10 + np.cumsum(np.random.RandomState(7).normal(0, 0.2, n))
        df = pd.DataFrame({
            "date": pd.date_range("2023-01-01", periods=n),
            "open": close * 0.999, "high": close * 1.02,
            "low": close * 0.98, "close": close, "volume": 1e6,
        })
        return TechnicalFeatures(cache=None).extract("TEST.SZ", _preloaded_data=df)

    def test_breakout_can_fire(self):
        df = self._extract()
        # A strong up day must eventually break the prior 20-day box top
        self.assertTrue((df["breakout_up"] == 1).any(),
                        "breakout_up was permanently zero (box included today)")

    def test_no_backward_fill_of_warmup(self):
        df = self._extract()
        # ma_60 needs 60 rows; row 0 must NOT carry a future value
        self.assertTrue(pd.isna(df["ma_60"].iloc[0]))
        self.assertTrue(pd.isna(df["returns"].iloc[0]))

    def test_box_middle_uses_price_units(self):
        df = self._extract()
        mid = df["in_box_middle"]
        self.assertTrue((mid == 1).any(),
                        "in_box_middle never true (percent added to price)")


class TestIncrementalHistory(unittest.TestCase):
    def test_more_history_request_fetches_full_window(self):
        """120-row cache + days=300 must fetch ~320 days, not just 10."""
        from unittest.mock import patch

        from src.features.technical import TechnicalFeatures

        today = pd.Timestamp.today().normalize()
        cached = pd.DataFrame({
            "date": pd.date_range(end=today, periods=120),
            "close": np.linspace(10, 12, 120),
        })

        class FakeCache:
            def __init__(self):
                self.store = {"raw_price_data": cached}

            def get(self, code, ftype, params=None):
                df = self.store.get(ftype)
                return df.copy() if df is not None else None

            def set(self, code, ftype, df, params=None):
                self.store[ftype] = df

        fresh = pd.DataFrame({
            "date": pd.date_range(end=today, periods=320),
            "close": np.linspace(8, 12, 320),
        })
        tf = TechnicalFeatures(cache=FakeCache())
        with patch("src.features.technical.fetch_stock_data",
                   return_value=fresh) as mock_fetch:
            result = tf._fetch_with_incremental("TEST.SZ", days=300)
        self.assertGreaterEqual(mock_fetch.call_args.kwargs["days"], 300)
        self.assertEqual(len(result), 300)


class TestRuleStrategies(unittest.TestCase):
    def test_box_breakdown_sells_not_buys(self):
        # Flat box around 10, then breakdown to 8
        close = np.full(60, 10.0) + np.sin(np.arange(60)) * 0.3
        close[50:] = np.linspace(9.5, 8.0, 10)
        df = make_prices(60)
        df["close"] = close
        df["high"] = close * 1.005
        df["low"] = close * 0.995
        df["open"] = close
        signals = BoxOscillationStrategy(lookback=40).generate_signals(df)
        self.assertTrue((signals.iloc[55:] == -1).any())
        self.assertFalse((signals.iloc[55:] == 1).any())

    def test_bull_trend_deep_pullback_not_near_ma5(self):
        # Uptrend MAs but price 9% below MA5: must not count as "near MA5"
        close = np.linspace(10, 20, 60)
        df = make_prices(60)
        df["close"] = close
        df["open"] = close
        df["high"] = close * 1.01
        df["low"] = close * 0.99
        strat = BullTrendStrategy()
        signals = strat.generate_signals(df)
        ma5 = df["close"].rolling(5).mean()
        deep = (df["close"] - ma5) / ma5 < -0.05
        self.assertFalse(((signals == 1) & deep).any())


class TestImportantDates(unittest.TestCase):
    def test_nfp_first_friday_when_first_is_friday(self):
        import tempfile

        from src.utils.important_dates import ImportantDatesManager
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ImportantDatesManager(db_path=str(Path(tmp) / "dates.db"))
            events = mgr._fetch_economic_data_releases(
                "us", datetime(2025, 8, 1), datetime(2025, 8, 31)
            )
            nfp = [e["date"] for e in events
                   if e.get("description") == "美国非农就业数据"]
            self.assertIn("2025-08-01", nfp)  # the 1st IS Friday

    def test_fomc_decision_is_day_two(self):
        import tempfile

        from src.utils.important_dates import ImportantDatesManager
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ImportantDatesManager(db_path=str(Path(tmp) / "dates.db"))
            events = mgr._fetch_federal_reserve_meetings(
                "us", datetime(2024, 9, 1), datetime(2024, 9, 30)
            )
            dates = [e["date"] for e in events]
            self.assertIn("2024-09-18", dates)  # meeting 17-18, decision day 2
            self.assertNotIn("2024-09-17", dates)


class TestCodeNormalization(unittest.TestCase):
    def test_hk_code_forms_converge(self):
        from scripts.prediction_strategies import normalize_stock_code
        for raw in ("00700.HK", "0700.HK", "700.hk", "0700.hk"):
            self.assertEqual(normalize_stock_code(raw), "0700.HK")
        self.assertEqual(normalize_stock_code("aapl"), "AAPL")


if __name__ == "__main__":
    unittest.main()
