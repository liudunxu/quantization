"""Backtesting engine for stock trading strategies."""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from ..utils.config import get_config

# In a bear regime, buys require at least this confidence (sweepable)
BEAR_BUY_CONFIDENCE = 0.7


@dataclass
class Trade:
    """Represents a single trade."""

    date: pd.Timestamp
    action: str  # 'buy' or 'sell'
    price: float
    quantity: int
    commission: float = 0.0
    tax: float = 0.0  # e.g. A-share stamp duty on sells


@dataclass
class BacktestResult:
    """Results from a backtest."""

    strategy_name: str
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    total_trades: int
    buy_hold_return: float
    trades: List[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)
    daily_returns: pd.Series = field(default_factory=pd.Series)


class Strategy:
    """Base strategy class."""

    def __init__(self, name: str, description: str = ""):
        """Initialize Strategy."""
        self.name = name
        self.description = description

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate trading signals.

        Returns:
            Series with values 1 (buy), 0 (hold), -1 (sell)
        """
        raise NotImplementedError


class BuyAndHoldStrategy(Strategy):
    """Simple buy and hold strategy (benchmark, no trading costs)."""

    def __init__(self):
        """Initialize BuyAndHoldStrategy."""
        super().__init__(
            "Buy & Hold",
            "买入并持有策略：在第一天买入后长期持有，不做任何操作。作为基准策略用于比较。",
        )

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate buy signal on first day, hold thereafter."""
        signals = pd.Series(0, index=df.index)
        signals.iloc[0] = 1  # Buy on first day
        return signals

    def calculate_return(self, df: pd.DataFrame) -> float:
        """Calculate pure price return without trading costs (as benchmark)."""
        if len(df) < 2:
            return 0.0
        start_price = df["close"].iloc[0]
        end_price = df["close"].iloc[-1]
        return (end_price - start_price) / start_price


class HighSellLowBuyStrategy(Strategy):
    """Contrarian strategy: sell when price is high, buy when low."""

    def __init__(self, lookback: int = 20, threshold: float = 0.1):
        """Initialize HighSellLowBuyStrategy."""
        super().__init__(
            f"High Sell Low Buy (L:{lookback}, T:{threshold})",
            f"高抛低吸策略：基于{lookback}日价格区间，当价格处于区间底部{threshold * 100:.0f}%时买入，处于顶部{threshold * 100:.0f}%时卖出。",
        )
        self.lookback = lookback
        self.threshold = threshold

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate contrarian signals based on price range."""
        signals = pd.Series(0, index=df.index)
        close = df["close"]

        # Calculate rolling high/low
        rolling_high = close.rolling(window=self.lookback).max()
        rolling_low = close.rolling(window=self.lookback).min()

        # Position in range
        position = (close - rolling_low) / (rolling_high - rolling_low + 1e-10)

        # Buy when at bottom of range, sell when at top
        signals[position < (0.5 - self.threshold)] = 1
        signals[position > (0.5 + self.threshold)] = -1

        return signals


def _bear_market_mask(df: pd.DataFrame, threshold: float) -> np.ndarray:
    """Bear-market flag per row: mean index return of the prior up-to-3 days.

    Uses only days strictly before the signal day (no same-day look-ahead).
    """
    if "index_returns" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    recent = df["index_returns"].shift(1).rolling(3, min_periods=1).mean()
    return (recent < threshold).fillna(False).to_numpy()


def _apply_regime_filter(
    signals: pd.Series,
    preds: list,
    bear: np.ndarray,
    min_confidence: float,
    require_bull: bool,
    start: int,
) -> None:
    """Write confidence/regime-filtered ML predictions into signals in place."""
    for i in range(start, len(signals)):
        pred, confidence = preds[i]
        if confidence < min_confidence:
            continue
        if bear[i] and require_bull:
            if pred == -1 or (pred == 1 and confidence >= BEAR_BUY_CONFIDENCE):
                signals.iloc[i] = pred
        else:
            signals.iloc[i] = pred


class MLStrategy(Strategy):
    """Machine learning based strategy with market regime filter."""

    def __init__(
        self,
        model,
        name: str = "ML Strategy",
        min_samples: int = 20,
        confidence_threshold: float = 0.0,
        bear_market_threshold: float = -0.01,
        require_bull_market_for_buy: bool = True,
    ):
        """Initialize ML strategy.

        Args:
            model: Trained model with predict method
            name: Strategy name
            min_samples: Minimum samples before generating signals
            confidence_threshold: Minimum confidence to trade (0-1)
            bear_market_threshold: Index return threshold below which market is considered bearish
            require_bull_market_for_buy: If True, only buy when market is bullish (or neutral)
        """
        description = (
            f"机器学习策略：使用CatBoost模型预测买卖信号，"
            f"置信度阈值={confidence_threshold:.0%}，"
            f"熊市阈值={bear_market_threshold:.1%}，"
            f"{'熊市禁止买入' if require_bull_market_for_buy else '允许熊市买入'}。"
        )
        super().__init__(name, description)
        self.model = model
        self.min_samples = min_samples
        self.confidence_threshold = confidence_threshold
        self.bear_market_threshold = bear_market_threshold
        self.require_bull_market_for_buy = require_bull_market_for_buy

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate trading signals using ML model.

        Uses batch prediction (one pass) instead of re-predicting every
        expanding prefix; per-row results are identical because imputation
        medians are fixed at training time.
        """
        signals = pd.Series(0, index=df.index)

        if len(df) < self.min_samples:
            return signals

        try:
            preds = self.model.predict_batch(df)
        except Exception:
            return signals

        bear = _bear_market_mask(df, self.bear_market_threshold)

        for i in range(self.min_samples, len(df)):
            pred, confidence = preds[i]
            if confidence < self.confidence_threshold:
                continue
            if bear[i] and self.require_bull_market_for_buy:
                # In bear market, allow sells and high-confidence buys only
                if pred == -1 or (pred == 1 and confidence >= BEAR_BUY_CONFIDENCE):
                    signals.iloc[i] = pred
            else:
                signals.iloc[i] = pred

        return signals


class HybridStrategy(Strategy):
    """Hybrid strategy combining ML and HighSellLowBuy.

    Only trades when ML and simple strategy agree, otherwise defaults to simple.
    This provides more robust signals by requiring confirmation.
    """

    def __init__(
        self,
        model,
        lookback: int = 20,
        threshold: float = 0.1,
        min_samples: int = 20,
        ml_confidence_threshold: float = 0.50,
        bear_market_threshold: float = -0.005,
        require_bull_market_for_buy: bool = True,
    ):
        """Initialize hybrid strategy.

        Args:
            model: Trained ML model
            lookback: Lookback period for HighSellLowBuy
            threshold: Threshold for HighSellLowBuy
            min_samples: Min samples before ML generates signals
            ml_confidence_threshold: Min confidence for ML signal
            bear_market_threshold: Market return threshold for bull/bear
            require_bull_market_for_buy: Only buy in bull market
        """
        description = (
            f"混合策略：结合机器学习和高抛低吸，"
            f"ML置信度阈值={ml_confidence_threshold:.0%}，"
            f"高抛低吸回溯={lookback}日，阈值={threshold:.0%}。"
            f"当两者信号一致时才交易。"
        )
        super().__init__("Hybrid Strategy (ML+HSSLB)", description)
        self.model = model
        self.min_samples = min_samples
        self.ml_confidence_threshold = ml_confidence_threshold
        self.bear_market_threshold = bear_market_threshold
        self.require_bull_market_for_buy = require_bull_market_for_buy
        # Simple strategy for fallback
        self.simple_strategy = HighSellLowBuyStrategy(
            lookback=lookback, threshold=threshold
        )

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate trading signals using hybrid approach (batch prediction)."""
        signals = pd.Series(0, index=df.index)

        if len(df) < self.min_samples:
            return signals

        simple_signals = self.simple_strategy.generate_signals(df)
        bear = _bear_market_mask(df, self.bear_market_threshold)

        try:
            preds = self.model.predict_batch(df)
        except Exception:
            preds = None

        for i in range(self.min_samples, len(df)):
            simple_signal = simple_signals.iloc[i]
            if preds is None:
                signals.iloc[i] = simple_signal
                continue

            ml_signal, confidence = preds[i]
            if confidence >= self.ml_confidence_threshold:
                # Agree -> ML signal; disagree -> simple (more conservative)
                final_signal = ml_signal if ml_signal == simple_signal else simple_signal
                if bear[i] and self.require_bull_market_for_buy:
                    if final_signal == 1 and confidence < BEAR_BUY_CONFIDENCE:
                        final_signal = 0
            else:
                final_signal = simple_signal
                if bear[i] and self.require_bull_market_for_buy and final_signal == 1:
                    final_signal = 0
            signals.iloc[i] = final_signal

        return signals


class RollingMLStrategy(Strategy):
    """ML strategy with periodic retraining to adapt to market changes.

    Retrains the model every N days using a rolling window of training data.
    This helps the strategy adapt to changing market regimes.
    """

    def __init__(
        self,
        model_class,  # Model class (not instance)
        train_window: int = 180,  # Days of data to train on
        retrain_interval: int = 30,  # Days between retraining
        min_samples: int = 20,
        confidence_threshold: float = 0.50,
        bear_market_threshold: float = -0.005,
        require_bull_market_for_buy: bool = True,
        model_params: dict = None,  # Parameters for the model
    ):
        """Initialize rolling ML strategy.

        Args:
            model_class: CatBoost model class
            train_window: Number of days to use for training
            retrain_interval: Days between retraining
            min_samples: Min samples before generating signals
            confidence_threshold: Min confidence to trade
            bear_market_threshold: Market return threshold
            require_bull_market_for_buy: Only buy in bull market
            model_params: Dict of model parameters
        """
        description = (
            f"滚动机器学习策略：每{retrain_interval}天重新训练模型，"
            f"使用{train_window}天的滚动窗口数据，"
            f"置信度阈值={confidence_threshold:.0%}，"
            f"适应市场风格变化。"
        )
        super().__init__(f"Rolling ML ({train_window}/{retrain_interval})", description)
        self.model_class = model_class
        self.train_window = train_window
        self.retrain_interval = retrain_interval
        self.min_samples = min_samples
        self.confidence_threshold = confidence_threshold
        self.bear_market_threshold = bear_market_threshold
        self.require_bull_market_for_buy = require_bull_market_for_buy
        self.model_params = model_params or {}
        self.model = None
        self.last_train_idx = 0

    def _retrain_model(self, df: pd.DataFrame, end_idx: int) -> bool:
        """Retrain using data whose labels are fully known before end_idx.

        Labels look forward_days ahead, so the last forward_days rows before
        end_idx must be excluded or the model trains on future prices.
        """
        try:
            forward_days = 5
            start_idx = max(0, end_idx - self.train_window)
            train_data = df.iloc[start_idx : end_idx - forward_days].copy()

            if len(train_data) < 50:  # trainer's own minimum
                return False

            self.model = self.model_class()
            for key, value in self.model_params.items():
                setattr(self.model, key, value)

            self.model.train(train_data, forward_days=forward_days, threshold=0.01)
            self.last_train_idx = end_idx
            return True
        except Exception:
            return False

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate trading signals using rolling ML model."""
        signals = pd.Series(0, index=df.index)

        if len(df) < self.min_samples:
            return signals

        bear = _bear_market_mask(df, self.bear_market_threshold)

        # Initial training
        self._retrain_model(df, self.min_samples)

        i = self.min_samples
        while i < len(df):
            if i - self.last_train_idx >= self.retrain_interval:
                self._retrain_model(df, i)

            # Predict one retrain-interval segment at a time (batch)
            seg_end = min(len(df), max(i + 1, self.last_train_idx + self.retrain_interval))
            if self.model is not None:
                try:
                    preds = self.model.predict_batch(df.iloc[i:seg_end])
                    for j, (pred, confidence) in enumerate(preds):
                        row = i + j
                        if confidence < self.confidence_threshold:
                            continue
                        if bear[row] and self.require_bull_market_for_buy:
                            if pred == -1 or (pred == 1 and confidence >= BEAR_BUY_CONFIDENCE):
                                signals.iloc[row] = pred
                        else:
                            signals.iloc[row] = pred
                except Exception:
                    pass
            i = seg_end

        return signals


class RollingHybridStrategy(Strategy):
    """Rolling ML strategy with hybrid confirmation.

    Combines rolling training with the hybrid approach:
    - Retrains model periodically to adapt to market changes
    - Uses HighSellLowBuy as fallback/confirmation
    - Only trades when ML and simple strategy agree
    - More trades than pure RollingML due to fallback behavior
    """

    def __init__(
        self,
        model_class,  # Model class (not instance)
        train_window: int = 180,  # Days of data to train on
        retrain_interval: int = 20,  # Days between retraining
        lookback: int = 10,  # Lookback for HighSellLowBuy
        threshold: float = 0.10,  # Threshold for HighSellLowBuy
        min_samples: int = 20,
        ml_confidence_threshold: float = 0.45,  # Lower than pure ML for more trades
        bear_market_threshold: float = -0.005,
        require_bull_market_for_buy: bool = True,
        model_params: dict = None,  # Parameters for the model
    ):
        """Initialize rolling hybrid strategy.

        Args:
            model_class: CatBoost model class
            train_window: Number of days to use for training
            retrain_interval: Days between retraining
            lookback: Lookback period for HighSellLowBuy
            threshold: Threshold for HighSellLowBuy
            min_samples: Min samples before generating signals
            ml_confidence_threshold: Min confidence for ML signal
            bear_market_threshold: Market return threshold
            require_bull_market_for_buy: Only buy in bull market
            model_params: Dict of model parameters
        """
        description = (
            f"滚动混合策略：每{retrain_interval}天重新训练模型，"
            f"结合高抛低吸策略，"
            f"ML置信度阈值={ml_confidence_threshold:.0%}，"
            f"高抛低吸回溯={lookback}日。"
        )
        super().__init__(
            f"Rolling Hybrid ({train_window}/{retrain_interval})", description
        )
        self.model_class = model_class
        self.train_window = train_window
        self.retrain_interval = retrain_interval
        self.lookback = lookback
        self.threshold = threshold
        self.min_samples = min_samples
        self.ml_confidence_threshold = ml_confidence_threshold
        self.bear_market_threshold = bear_market_threshold
        self.require_bull_market_for_buy = require_bull_market_for_buy
        self.model_params = model_params or {}
        self.model = None
        self.last_train_idx = 0
        # Simple strategy for fallback
        self.simple_strategy = HighSellLowBuyStrategy(
            lookback=lookback, threshold=threshold
        )

    def _retrain_model(self, df: pd.DataFrame, end_idx: int) -> bool:
        """Retrain using data whose labels are fully known before end_idx."""
        try:
            forward_days = 5
            start_idx = max(0, end_idx - self.train_window)
            train_data = df.iloc[start_idx : end_idx - forward_days].copy()

            if len(train_data) < 50:  # trainer's own minimum
                return False

            self.model = self.model_class()
            for key, value in self.model_params.items():
                setattr(self.model, key, value)

            self.model.train(train_data, forward_days=forward_days, threshold=0.01)
            self.last_train_idx = end_idx
            return True
        except Exception:
            return False

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate trading signals using rolling hybrid approach."""
        signals = pd.Series(0, index=df.index)

        if len(df) < self.min_samples:
            return signals

        simple_signals = self.simple_strategy.generate_signals(df)
        bear = _bear_market_mask(df, self.bear_market_threshold)

        # Initial training
        self._retrain_model(df, self.min_samples)

        i = self.min_samples
        while i < len(df):
            if i - self.last_train_idx >= self.retrain_interval:
                self._retrain_model(df, i)

            seg_end = min(len(df), max(i + 1, self.last_train_idx + self.retrain_interval))
            preds = None
            if self.model is not None:
                try:
                    preds = self.model.predict_batch(df.iloc[i:seg_end])
                except Exception:
                    preds = None

            for j in range(seg_end - i):
                row = i + j
                simple_signal = simple_signals.iloc[row]
                if preds is None:
                    signals.iloc[row] = simple_signal
                    continue

                ml_pred, ml_confidence = preds[j]
                if ml_confidence >= self.ml_confidence_threshold:
                    final_signal = ml_pred if ml_pred == simple_signal else simple_signal
                    if bear[row] and self.require_bull_market_for_buy:
                        if final_signal == 1 and ml_confidence < BEAR_BUY_CONFIDENCE:
                            final_signal = 0
                else:
                    final_signal = simple_signal
                    if bear[row] and self.require_bull_market_for_buy and final_signal == 1:
                        final_signal = 0
                signals.iloc[row] = final_signal

            i = seg_end

        return signals


class BacktestEngine:
    """Backtesting engine with dynamic position sizing."""

    def __init__(
        self,
        initial_cash: float = 100000,
        commission: float = 0.001,
        slippage: float = 0.001,
        stop_loss: float = 0.0,
        take_profit: float = 0.0,
        max_lots_per_trade: int = 3,  # Max 3 lots (300 shares) per trade
        lot_size: int = 100,  # 1 lot = 100 shares (use 1 for US stocks)
        max_drawdown_threshold: float = 0.20,  # Max 20% drawdown before stopping
        t_plus_one: bool = False,  # True for A-shares: no same-day sell of new buys
        sell_tax: float = 0.0,  # Tax on sell proceeds (A-share stamp duty 0.0005)
        risk_per_trade: float = 0.01,  # Fraction of account risked per trade
        atr_multiplier: float = 1.2,  # Stop distance in ATR units
        signal_cooldown: int = 0,  # Suppress opposite signals N days after a trade
    ):
        """Initialize BacktestEngine."""
        self.initial_cash = initial_cash
        self.commission = commission
        self.slippage = slippage
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.max_lots_per_trade = max_lots_per_trade
        self.lot_size = lot_size
        self.max_shares_per_trade = max_lots_per_trade * lot_size
        self.max_drawdown_threshold = max_drawdown_threshold  # Risk control
        self.t_plus_one = t_plus_one
        self.sell_tax = sell_tax
        self.risk_per_trade = risk_per_trade
        self.atr_multiplier = atr_multiplier
        self.signal_cooldown = signal_cooldown

    def _calculate_position_size(
        self,
        signal: int,
        cash: float,
        current_price: float,
        prev_price: float,
        position: int,
        entry_price: float,
        avg_cost: float,
        atr: float = None,
        shares: int = 0,
    ) -> int:
        """Calculate position size using professional volatility-based approach.

        This implements the industry-standard ATR-based position sizing used by
        top quant funds (Bridgewater, Renaissance, etc.):

        Position Size = Risk Amount / (ATR * Multiplier)

        Where Risk Amount = Account * Risk Percentage (typically 1-2%)

        Benefits:
        - Automatically adjusts for volatility (high vol = smaller position)
        - Ensures equal risk contribution per trade
        - Prevents outsized losses in volatile periods

        Args:
            signal: Trading signal (1=buy, 0=hold, -1=sell)
            cash: Available cash
            current_price: Current price
            prev_price: Previous day's close
            position: Current position (0 or 1)
            entry_price: Entry price for current position
            avg_cost: Average cost basis
            atr: Average True Range (volatility measure)

        Returns:
            Number of shares to trade
        """
        if signal == 0:
            return 0

        max_shares = self.max_shares_per_trade

        # Default ATR if not provided (assume 2% of price)
        if atr is None or atr <= 0:
            atr = current_price * 0.02

        # Risk parameters (configurable via config backtest.risk_per_trade /
        # backtest.atr_multiplier; defaults 1% of account, stop at 1.2*ATR)
        risk_per_trade_pct = self.risk_per_trade
        atr_multiplier = self.atr_multiplier

        # Calculate dollar risk amount from actual account value
        account_value = cash + shares * current_price
        risk_amount = account_value * risk_per_trade_pct

        # Maximum position based on ATR stop distance
        atr_stop_distance = atr * atr_multiplier
        if atr_stop_distance > 0:
            max_position_by_risk = int(risk_amount / atr_stop_distance)
        else:
            max_position_by_risk = max_shares

        # Maximum position based on cash
        max_position_by_cash = int(cash / (current_price * (1 + self.commission)))

        # Calculate price momentum
        if prev_price > 0:
            daily_change = (current_price - prev_price) / prev_price
        else:
            daily_change = 0

        if signal == 1:
            # Buy signal - support both new position and adding to existing position

            # Base position from risk model
            base_position = min(max_position_by_risk, max_position_by_cash)

            # Momentum adjustment (mean reversion factor)
            if daily_change < -0.02:  # Price dropped significantly
                # Strong buy signal - increase position (contrarian)
                momentum_multiplier = 1.3
            elif daily_change < 0:
                # Slight drop - normal buy
                momentum_multiplier = 1.0
            elif daily_change > 0.02:  # Price rose significantly
                # Weak signal - reduce position (avoid chasing)
                momentum_multiplier = 0.7
            else:
                # Normal - slight increase
                momentum_multiplier = 0.9

            target_shares = int(base_position * momentum_multiplier)

            # Ensure within limits. Lot rounding happens in run(); if the
            # risk model affords less than one lot, we do not trade (no
            # forced minimum that would exceed the risk budget).
            return min(target_shares, max_shares, max_position_by_cash)

        elif signal == -1 and position == 1:
            # Sell signal - use P&L and momentum

            # Use actual shares passed from caller
            current_shares = (
                shares if shares > 0 else int(account_value * 0.3 / current_price)
            )

            # Calculate unrealized P&L
            if avg_cost > 0:
                unrealized_pnl = (current_price - avg_cost) / avg_cost
            else:
                unrealized_pnl = 0

            # Base sell from risk model
            base_sell = min(max_position_by_risk, current_shares)

            # P&L and momentum adjustment
            if unrealized_pnl > 0.08:  # Good profit (>8%)
                if daily_change > 0:
                    # Rising with profit - sell more (take profit)
                    multiplier = 1.5
                else:
                    multiplier = 1.2
            elif unrealized_pnl > 0.03:  # Small profit
                if daily_change > 0.01:
                    multiplier = 1.2
                else:
                    multiplier = 0.9
            elif unrealized_pnl < -0.05:  # Large loss
                if daily_change < -0.01:
                    # Falling further - hold more (average down)
                    multiplier = 0.3
                else:
                    multiplier = 0.6
            elif unrealized_pnl < -0.02:  # Small loss
                multiplier = 0.7
            else:
                multiplier = 1.0

            target_shares = int(base_sell * multiplier)

            # Ensure within limits (exits may trade odd lots)
            return min(target_shares, current_shares, max_shares)

        return 0

    def run(
        self,
        df: pd.DataFrame,
        strategy: Strategy,
        benchmark: Optional[Strategy] = None,
        precomputed_signals: Optional[pd.Series] = None,
    ) -> BacktestResult:
        """Run backtest for a strategy.

        Execution model (causal, no same-bar fills):
        - A signal computed from data through day i's close executes at day
          i+1's OPEN (fallback: close if open is unavailable).
        - Buys pay open*(1+slippage); sells receive open*(1-slippage).
        - Equity is marked at the raw close each day.
        - Stop-loss/take-profit are checked intraday against avg cost,
          gap-aware (open beyond the level fills at the open).
        - Drawdown reductions measured at close execute at the next open;
          a full liquidation latches trading off for the remainder.

        Args:
            df: DataFrame with price data
            strategy: Strategy to use
            benchmark: Optional benchmark strategy (unused, kept for API)
            precomputed_signals: Optional pre-generated signals aligned to df
        """
        if df.empty:
            raise ValueError("Empty DataFrame")

        signals = (
            precomputed_signals
            if precomputed_signals is not None
            else strategy.generate_signals(df)
        )
        prices = df["close"].values
        opens = df["open"].values if "open" in df.columns else prices
        highs = df["high"].values if "high" in df.columns else prices
        lows = df["low"].values if "low" in df.columns else prices
        dates = df["date"].values if "date" in df.columns else df.index

        # ATR for volatility sizing: only information known before the trade
        if "atr" in df.columns:
            atr_values = df["atr"].values
        else:
            tr = np.maximum(
                highs - lows,
                np.maximum(
                    np.abs(highs - np.roll(prices, 1)),
                    np.abs(lows - np.roll(prices, 1)),
                ),
            )
            tr[0] = highs[0] - lows[0]
            atr_values = pd.Series(tr).rolling(14, min_periods=1).mean().values

        def trade_date(i):
            d = dates[i]
            return d if hasattr(d, "date") else pd.Timestamp(d)

        cash = self.initial_cash
        shares = 0
        avg_cost = 0.0
        trades: List[Trade] = []
        equity = [self.initial_cash]
        max_drawdown = 0.0
        peak_equity = self.initial_cash
        pending_risk_frac = 0.0  # Drawdown reduction queued for next open
        trading_halted = False
        locked_today = 0  # Shares bought today (T+1: not sellable same day)
        winning_sells = 0
        total_sells = 0
        last_trade_i = -10**9
        last_trade_action = 0

        buy_hold_shares = self.initial_cash / prices[0]
        buy_hold_equity = [buy_hold_shares * p for p in prices]

        def do_sell(qty: int, base_price: float, i: int) -> None:
            nonlocal cash, shares, avg_cost, winning_sells, total_sells
            nonlocal last_trade_i, last_trade_action
            qty = min(qty, shares - locked_today)
            if qty <= 0:
                return
            last_trade_i, last_trade_action = i, -1
            exec_price = base_price * (1 - self.slippage)
            proceeds = qty * exec_price
            comm = proceeds * self.commission
            tax = proceeds * self.sell_tax
            cash += proceeds - comm - tax
            if avg_cost > 0 and exec_price > avg_cost:
                winning_sells += 1
            total_sells += 1
            trades.append(Trade(trade_date(i), "sell", exec_price, qty, comm, tax))
            shares -= qty
            if shares == 0:
                avg_cost = 0.0

        def do_buy(qty: int, base_price: float, i: int) -> None:
            nonlocal cash, shares, avg_cost, locked_today
            nonlocal last_trade_i, last_trade_action
            if qty <= 0:
                return
            last_trade_i, last_trade_action = i, 1
            exec_price = base_price * (1 + self.slippage)
            cost = qty * exec_price
            comm = cost * self.commission
            if cost + comm > cash:
                return
            cash -= cost + comm
            avg_cost = (shares * avg_cost + qty * exec_price) / (shares + qty)
            shares += qty
            if self.t_plus_one:
                locked_today += qty
            trades.append(Trade(trade_date(i), "buy", exec_price, qty, comm))

        for i in range(1, len(prices)):
            open_price = opens[i]
            locked_today = 0

            # 1) Execute drawdown reduction queued at yesterday's close
            if pending_risk_frac > 0 and shares > 0:
                qty = shares if pending_risk_frac >= 1.0 else int(shares * pending_risk_frac)
                do_sell(qty, open_price, i)
                if pending_risk_frac >= 1.0:
                    trading_halted = True
            pending_risk_frac = 0.0

            # 2) Execute yesterday's signal at today's open
            if not trading_halted:
                sig = signals.iloc[i - 1]
                # Cooldown: ignore opposite signals shortly after a trade
                if (
                    self.signal_cooldown > 0
                    and sig != 0
                    and sig != last_trade_action
                    and (i - last_trade_i) < self.signal_cooldown
                ):
                    sig = 0
                prev_atr = atr_values[i - 1] if i - 1 < len(atr_values) else open_price * 0.02
                if sig == 1:
                    target = self._calculate_position_size(
                        signal=1,
                        cash=cash,
                        current_price=open_price,
                        prev_price=prices[i - 1],
                        position=1 if shares > 0 else 0,
                        entry_price=avg_cost,
                        avg_cost=avg_cost,
                        atr=prev_atr,
                        shares=shares,
                    )
                    max_affordable = int(
                        cash / (open_price * (1 + self.slippage) * (1 + self.commission))
                    )
                    qty = min(target, max_affordable, self.max_shares_per_trade)
                    qty = (qty // self.lot_size) * self.lot_size
                    do_buy(qty, open_price, i)
                elif sig == -1 and shares > 0:
                    target = self._calculate_position_size(
                        signal=-1,
                        cash=cash,
                        current_price=open_price,
                        prev_price=prices[i - 1],
                        position=1,
                        entry_price=avg_cost,
                        avg_cost=avg_cost,
                        atr=prev_atr,
                        shares=shares,
                    )
                    qty = min(target, shares - locked_today, self.max_shares_per_trade)
                    if qty <= 0:
                        qty = shares - locked_today  # Exit intent: sell what we can
                    do_sell(qty, open_price, i)

            # 3) Intraday stop-loss / take-profit vs average cost (gap-aware)
            if shares > locked_today and avg_cost > 0:
                if self.stop_loss > 0:
                    stop_price = avg_cost * (1 - self.stop_loss)
                    if open_price <= stop_price:
                        do_sell(shares, open_price, i)
                    elif lows[i] <= stop_price:
                        do_sell(shares, stop_price, i)
                if shares > locked_today and self.take_profit > 0:
                    tp_price = avg_cost * (1 + self.take_profit)
                    if open_price >= tp_price:
                        do_sell(shares, open_price, i)
                    elif highs[i] >= tp_price:
                        do_sell(shares, tp_price, i)

            # 4) Mark equity at the raw close; queue drawdown actions
            equity_value = cash + shares * prices[i]
            equity.append(equity_value)
            peak_equity = max(peak_equity, equity_value)
            current_drawdown = (peak_equity - equity_value) / peak_equity
            max_drawdown = max(max_drawdown, current_drawdown)

            if self.max_drawdown_threshold > 0 and shares > 0:
                if current_drawdown >= self.max_drawdown_threshold:
                    pending_risk_frac = 1.0
                elif current_drawdown >= self.max_drawdown_threshold * 0.75:
                    pending_risk_frac = 0.5
                elif current_drawdown >= self.max_drawdown_threshold * 0.5:
                    pending_risk_frac = 0.25

        final_equity = cash + shares * prices[-1]

        strategy_returns = pd.Series(equity).pct_change().dropna()
        if len(strategy_returns) > 0 and strategy_returns.std() > 0:
            sharpe = (strategy_returns.mean() / strategy_returns.std()) * np.sqrt(252)
        else:
            sharpe = 0

        win_rate = winning_sells / total_sells if total_sells else 0

        # Buy & Hold benchmark reports pure price return (cost-free by design)
        if isinstance(strategy, BuyAndHoldStrategy):
            total_return = strategy.calculate_return(df)
        else:
            total_return = (final_equity - self.initial_cash) / self.initial_cash
        buy_hold_return = (buy_hold_equity[-1] - self.initial_cash) / self.initial_cash

        return BacktestResult(
            strategy_name=strategy.name,
            total_return=total_return,
            sharpe_ratio=sharpe,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            total_trades=len(trades),
            buy_hold_return=buy_hold_return,
            trades=trades,
            equity_curve=pd.Series(equity, index=dates[: len(equity)]),
            daily_returns=strategy_returns,
        )

    def compare_strategies(
        self,
        df: pd.DataFrame,
        strategies: List[Strategy],
        full_history_df: Optional[pd.DataFrame] = None,
        signals_cache: Optional[dict] = None,
    ) -> pd.DataFrame:
        """Compare multiple strategies.

        Args:
            df: DataFrame with backtest period data
            strategies: List of strategies to compare
            full_history_df: Full history DataFrame for signal generation.
                All strategies (not just ML) get full history so indicator
                warm-up is consistent; a 40-day box strategy otherwise emits
                nothing inside a 30-day backtest window.
            signals_cache: Optional dict; full-history signals are stored per
                strategy name so callers can reuse them without retraining.
        """
        results = []

        for strategy in strategies:
            if full_history_df is not None and not isinstance(
                strategy, BuyAndHoldStrategy
            ):
                signals = strategy.generate_signals(full_history_df)
                if signals_cache is not None:
                    signals_cache[strategy.name] = signals
                # Extract only signals for the backtest period
                signals = signals.iloc[-len(df) :]
                result = self.run(df, strategy, precomputed_signals=signals)
            else:
                result = self.run(df, strategy)
            results.append(
                {
                    "Strategy": result.strategy_name,
                    "Total Return": result.total_return,
                    "Total Return Str": f"{result.total_return:.2%}",
                    "Buy & Hold": f"{result.buy_hold_return:.2%}",
                    "Sharpe Ratio": f"{result.sharpe_ratio:.2f}",
                    "Max Drawdown": f"{result.max_drawdown:.2%}",
                    "Win Rate": f"{result.win_rate:.2%}",
                    "Trades": result.total_trades,
                }
            )

        # Create DataFrame and sort by Total Return (descending)
        df_results = pd.DataFrame(results)
        df_results = df_results.sort_values("Total Return", ascending=False)

        # Drop the numeric column for display
        df_results = df_results.drop(columns=["Total Return"])
        df_results = df_results.rename(columns={"Total Return Str": "Total Return"})

        # Reorder columns
        cols = [
            "Strategy",
            "Total Return",
            "Buy & Hold",
            "Sharpe Ratio",
            "Max Drawdown",
            "Win Rate",
            "Trades",
        ]
        df_results = df_results[cols]

        return df_results


def run_backtest(
    df: pd.DataFrame, strategy: Strategy, initial_cash: float = 100000
) -> BacktestResult:
    """Convenience function to run a backtest."""
    config = get_config().get_section("backtest")
    engine = BacktestEngine(
        initial_cash=initial_cash or config.get("initial_cash", 100000),
        commission=config.get("commission", 0.001),
        slippage=config.get("slippage", 0.001),
        max_drawdown_threshold=config.get("max_drawdown_threshold", 0.20),
    )
    return engine.run(df, strategy)
