"""Regression tests for the strategy upgrades:

1. Future-return-dominated labels (indicators can veto, never initiate)
2. Honest ensemble confidence (no fabricated bonuses, correlated sources
   counted once)
3. Unified evaluation horizon (forward_days from config)
4. Stamp duty, per-currency accounting, cash ledger with realized P&L
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backtest.engine import BacktestEngine, Strategy
from src.models.trainer import create_labels
from src.pipelines.model_pipeline import ModelPipeline
from src.predictors.ensemble_predictor import EnsemblePredictor
from src.risk.manager import RiskManager


def make_df(n=60, start=10.0, end=12.0):
    close = np.linspace(start, end, n)
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "open": close * 0.999, "high": close * 1.01,
        "low": close * 0.99, "close": close, "volume": 1e6,
    })


class FixedSignals(Strategy):
    def __init__(self, buys=(), sells=()):
        super().__init__("Fixed")
        self.buys, self.sells = buys, sells

    def generate_signals(self, df):
        s = pd.Series(0, index=df.index)
        for i in self.buys:
            s.iloc[i] = 1
        for i in self.sells:
            s.iloc[i] = -1
        return s


class TestFutureDominatedLabels(unittest.TestCase):
    def _df(self, future_ret, bullish=True):
        """One decision row whose future return is controlled."""
        n = 30
        close = np.full(n, 10.0)
        close[-1] = 10.0 * (1 + future_ret)  # 5-day forward return of row -6
        df = make_df(n)
        df["close"] = close
        idx = n - 6  # row whose +5 future is the last row
        df["ma_bullish_arrange"] = 0
        df["ma_bearish_arrange"] = 0
        df["rsi"] = 50.0
        df["macd_hist"] = 0.0
        df["index_returns"] = 0.0
        if bullish:
            df.loc[idx, "ma_bullish_arrange"] = 1
            df.loc[idx, "rsi"] = 70.0
            df.loc[idx, "macd_hist"] = 1.0
        else:
            df.loc[idx, "ma_bullish_arrange"] = 0
            df.loc[idx, "ma_bearish_arrange"] = 1
            df.loc[idx, "rsi"] = 30.0
            df.loc[idx, "macd_hist"] = -1.0
            df.loc[idx, "index_returns"] = -0.02
        return df, idx

    def test_bullish_indicators_cannot_initiate_buy_without_future_return(self):
        # Indicators fully bullish but price goes NOWHERE: old design labeled
        # this a buy (composite 0.7 >= 0.05, future gate only 0.4%).
        df, idx = self._df(future_ret=0.0, bullish=True)
        labels = create_labels(df, forward_days=5, threshold=0.02)
        self.assertEqual(labels.iloc[idx], 0)

    def test_passing_future_return_is_buy(self):
        df, idx = self._df(future_ret=0.05, bullish=True)
        labels = create_labels(df, forward_days=5, threshold=0.02)
        self.assertEqual(labels.iloc[idx], 1)

    def test_strongly_opposed_indicators_veto(self):
        # +5% future but everything bearish: composite 0.6-0.4=0.2 < 0.3
        df, idx = self._df(future_ret=0.05, bullish=False)
        labels = create_labels(df, forward_days=5, threshold=0.02)
        self.assertEqual(labels.iloc[idx], 0)

    def test_small_positive_future_not_buy(self):
        # +0.5% over 5 days is below the 2% threshold -> hold, even bullish
        df, idx = self._df(future_ret=0.005, bullish=True)
        labels = create_labels(df, forward_days=5, threshold=0.02)
        self.assertEqual(labels.iloc[idx], 0)


class TestHonestEnsemble(unittest.TestCase):
    def _inputs(self, ml_conf=0.6, up=0.6, down=0.2):
        ml = {"action": "BUY", "confidence": ml_conf,
              "up_prob": up, "down_prob": down, "hold_prob": 1 - up - down}
        tech = {"direction": "UP", "confidence": 0.7,
                "bullish_factors": [], "bearish_factors": [],
                "bullish_count": 2, "bearish_count": 0}
        mom = {"direction": "UP", "strength": 0.8, "explanation": "x",
               "momentum_5": 0.03, "momentum_10": 0.02}
        trend = {"direction": "UP", "strength": 0.8, "adx": 30,
                 "plus_di": 25, "minus_di": 10, "ma_arrangement": "bullish",
                 "explanation": "x"}
        return ml, tech, mom, trend

    def test_confidence_capped_by_model_accuracy(self):
        ml, tech, mom, trend = self._inputs()
        ep = EnsemblePredictor({"model_accuracy": 0.3})
        r = ep._combine_predictions(ml, tech, mom, None, 100.0, trend_result=trend)
        # max_confidence = min(0.3*2, 0.85) = 0.6 — no bonus can exceed it
        self.assertLessEqual(r["confidence"], 0.6 + 1e-9)

    def test_all_up_reaches_calibration_max_not_095(self):
        ml, tech, mom, trend = self._inputs(ml_conf=0.9, up=0.9, down=0.05)
        ep = EnsemblePredictor({"model_accuracy": 0.5})
        r = ep._combine_predictions(ml, tech, mom, None, 100.0, trend_result=trend)
        self.assertEqual(r["direction"], "UP")
        self.assertAlmostEqual(r["confidence"], 0.85, places=6)

    def test_stronger_ml_evidence_not_lower_confidence(self):
        ep = EnsemblePredictor({"model_accuracy": 0.5})
        weak = list(self._inputs(ml_conf=0.55, up=0.55, down=0.25))
        strong = list(self._inputs(ml_conf=0.8, up=0.8, down=0.1))
        # Keep one neutral source so the ratio (not just direction) differs
        for case in (weak, strong):
            case[1] = {**case[1], "direction": "NEUTRAL"}
        r1 = ep._combine_predictions(*weak[:3], None, 100.0, trend_result=weak[3])
        r2 = ep._combine_predictions(*strong[:3], None, 100.0, trend_result=strong[3])
        self.assertGreater(r2["confidence"], r1["confidence"])

    def test_neutral_when_no_plurality(self):
        ml = {"action": "HOLD", "confidence": 0.4,
              "up_prob": 0.33, "down_prob": 0.33, "hold_prob": 0.34}
        tech = {"direction": "NEUTRAL", "confidence": 0.5,
                "bullish_factors": [], "bearish_factors": [],
                "bullish_count": 0, "bearish_count": 0}
        mom = {"direction": "NEUTRAL", "strength": 0.5, "explanation": "x",
               "momentum_5": 0.0, "momentum_10": 0.0}
        ep = EnsemblePredictor({"model_accuracy": 0.5})
        r = ep._combine_predictions(ml, tech, mom, None, 100.0)
        self.assertEqual(r["direction"], "NEUTRAL")


class TestEvalHorizon(unittest.TestCase):
    class DummyModel:
        model_name = ""

        def predict_batch(self, df):
            return [(1, 0.9)] * len(df)

    def test_metrics_grade_forward_days_returns(self):
        n = 40
        df = make_df(n)
        df["close"] = 10 * (1.01 ** np.arange(n))  # +1%/day
        pipe = ModelPipeline()
        # 5-day return ~5.1% > 1% threshold -> UP matches dummy BUY predictions
        m5 = pipe.evaluate_metrics(self.DummyModel(), df, threshold=0.01,
                                   forward_days=5)
        self.assertAlmostEqual(m5["accuracy"], 1.0)
        self.assertEqual(m5["total"], n - 5)
        # 1-day return 1% is below a 2% threshold -> NEUTRAL, accuracy 0
        m1 = pipe.evaluate_metrics(self.DummyModel(), df, threshold=0.02,
                                   forward_days=1)
        self.assertAlmostEqual(m1["accuracy"], 0.0)


class TestStampDuty(unittest.TestCase):
    def test_sell_tax_reduces_proceeds(self):
        df = make_df()
        buys, sells = [2], [10]
        no_tax = BacktestEngine(initial_cash=100000, lot_size=100).run(
            df, FixedSignals(buys, sells))
        with_tax = BacktestEngine(initial_cash=100000, lot_size=100,
                                  sell_tax=0.0005).run(
            df, FixedSignals(buys, sells))
        sell_trade = [t for t in with_tax.trades if t.action == "sell"][0]
        self.assertGreater(sell_trade.tax, 0)
        self.assertAlmostEqual(
            sell_trade.tax,
            sell_trade.price * sell_trade.quantity * 0.0005, places=6)
        self.assertLess(with_tax.equity_curve.iloc[-1],
                        no_tax.equity_curve.iloc[-1])


class TestRiskBudget(unittest.TestCase):
    def test_higher_risk_budget_gives_larger_position(self):
        df = make_df()
        kw = dict(initial_cash=100000, lot_size=100, max_lots_per_trade=100)
        r1 = BacktestEngine(risk_per_trade=0.01, **kw).run(df, FixedSignals(buys=[2]))
        r3 = BacktestEngine(risk_per_trade=0.03, **kw).run(df, FixedSignals(buys=[2]))
        self.assertGreater(r3.trades[0].quantity, r1.trades[0].quantity)
        self.assertEqual(r3.trades[0].quantity % 100, 0)


class TestSignalCooldown(unittest.TestCase):
    def test_cooldown_suppresses_quick_reversal(self):
        df = make_df()
        # Buy signal day 2, sell signal day 4 (executes day 5, 2 days after buy)
        sig = FixedSignals(buys=[2], sells=[4])
        free = BacktestEngine(initial_cash=100000, lot_size=100).run(df, sig)
        cool = BacktestEngine(initial_cash=100000, lot_size=100,
                              signal_cooldown=10).run(df, sig)
        self.assertEqual(len(free.trades), 2)   # buy + sell
        self.assertEqual(len(cool.trades), 1)   # sell suppressed
        self.assertEqual(cool.trades[0].action, "buy")


class TestTrendMAStrategy(unittest.TestCase):
    def test_cross_signals_and_hold_between(self):
        from src.backtest.rule_strategies import TrendMAStrategy
        # flat 10 (60d) -> rise to 20 (30d) -> fall to 5 (30d)
        close = np.concatenate([
            np.full(60, 10.0), np.linspace(10, 20, 30), np.linspace(20, 5, 30)
        ])
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=len(close)),
            "close": close, "open": close, "high": close, "low": close,
        })
        sig = TrendMAStrategy(50).generate_signals(df)
        self.assertGreaterEqual((sig == 1).sum(), 1)   # entered on cross up
        self.assertGreaterEqual((sig == -1).sum(), 1)  # exited on cross down
        self.assertGreater((sig == 0).sum(), len(sig) * 0.8)  # mostly holds


class TestCurrencyAndCash(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rm = RiskManager(db_path=str(Path(self.tmp.name) / "p.db"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_per_currency_subtotals(self):
        self.rm.open_position("600036.SH", 10.0, 100, market="a_share")
        self.rm.open_position("0700.HK", 50.0, 100, market="hk")
        self.rm.open_position("AAPL", 200.0, 10, market="us")
        s = self.rm.portfolio_summary(1_000_000)
        self.assertTrue(s["mixed_currency"])
        self.assertEqual(set(s["by_currency"]), {"CNY", "HKD", "USD"})
        self.assertAlmostEqual(s["by_currency"]["HKD"]["invested"], 5000.0)
        self.assertAlmostEqual(s["by_currency"]["USD"]["invested"], 2000.0)

    def test_cash_includes_realized_pnl(self):
        self.rm.open_position("A", 10.0, 100, market="a_share")
        self.rm.close_position("A", 12.0)  # realized +200
        s = self.rm.portfolio_summary(100000)
        self.assertAlmostEqual(s["cash_available"], 100200.0)
        self.assertAlmostEqual(s["realized_pnl"], 200.0)

    def test_realized_pnl_by_currency(self):
        self.rm.open_position("600036.SH", 10.0, 100, market="a_share")
        self.rm.close_position("600036.SH", 12.0)   # +200 CNY
        self.rm.open_position("0700.HK", 50.0, 100, market="hk")
        self.rm.close_position("0700.HK", 45.0)     # -500 HKD
        stats = self.rm.trade_statistics()
        self.assertAlmostEqual(stats["net_pnl_by_currency"]["CNY"], 200.0)
        self.assertAlmostEqual(stats["net_pnl_by_currency"]["HKD"], -500.0)


if __name__ == "__main__":
    unittest.main()
