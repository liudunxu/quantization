"""技术信号生成器 - 基于技术指标生成交易信号"""

import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from .indicator_guide import factor_detail

logger = logging.getLogger(__name__)

SIGNAL_GROUPS = (
    ("trend", "趋势", {"ma", "adx", "dmi", "ichimoku"}),
    ("momentum", "动量/震荡", {
        "rsi", "macd", "momentum", "kdj", "cci", "willr", "rsi_div", "streak",
    }),
    ("channel", "价格通道", {"boll"}),
    ("volume", "量价/资金", {"volume", "mfi", "obv", "vol_price"}),
)

# (indicator key, check method, passes df, included in fast_mode).
# Order matters: the report shows the first factors of each list.
CHECKS = (
    ("ma", "_check_moving_averages", True, True),
    ("rsi", "_check_rsi", False, True),
    ("macd", "_check_macd", True, True),
    ("boll", "_check_bollinger_bands", False, True),
    ("volume", "_check_volume", True, False),
    ("momentum", "_check_momentum", False, False),
    ("kdj", "_check_kdj", False, False),
    ("atr", "_check_atr", True, False),
    ("adx", "_check_adx", False, False),
    ("mfi", "_check_mfi", False, False),
    ("cci", "_check_cci", False, False),
    ("dmi", "_check_dmi", False, False),
    ("rsi_div", "_check_rsi_divergence", True, False),
    ("vol_price", "_check_volume_price_divergence", True, False),
    ("ichimoku", "_check_ichimoku", False, False),
    ("willr", "_check_williams_r", False, False),
    ("obv", "_check_obv", True, False),
    ("streak", "_check_streak", False, False),
)


def _date_at(df: pd.DataFrame, position: int) -> str:
    value = df["date"].iloc[position] if "date" in df else df.index[position]
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return str(value)


def _risk_flag(key: str, label: str, detail: str, category: str,
               df: pd.DataFrame, position: int) -> Dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "detail": detail,
        "category": category,
        "date": _date_at(df, position),
        "age_sessions": len(df) - 1 - position,
        "status": "confirmed_close",
    }


def detect_price_pattern_risks(df: pd.DataFrame, lookback: int = 5) -> list:
    """Detect recent completed-bar reversal structures without scoring direction."""
    required = {"open", "high", "low", "close"}
    if len(df) < 21 or not required.issubset(df.columns):
        return []
    o, h, low, c = (pd.to_numeric(df[k], errors="coerce") for k in
                    ("open", "high", "low", "close"))
    ma20 = (pd.to_numeric(df["ma_20"], errors="coerce")
            if "ma_20" in df else pd.Series(np.nan, index=df.index))
    atr = (pd.to_numeric(df["atr"], errors="coerce")
           if "atr" in df else pd.Series(np.nan, index=df.index))
    latest_by_key = {}

    def add(key, label, detail, position):
        latest_by_key[key] = _risk_flag(
            key, label, detail, "price_pattern", df, position,
        )

    for i in range(max(20, len(df) - lookback), len(df)):
        if any(pd.isna(v) for v in (o.iloc[i], h.iloc[i], low.iloc[i], c.iloc[i],
                                    o.iloc[i-1], c.iloc[i-1])):
            continue
        previous = i - 1
        uptrend = bool(c.iloc[previous] > c.iloc[previous-5] and
                       (pd.isna(ma20.iloc[previous]) or
                        c.iloc[previous] > ma20.iloc[previous]))
        if not uptrend:
            continue
        candle_range = h.iloc[i] - low.iloc[i]
        close_position = ((c.iloc[i] - low.iloc[i]) / candle_range
                          if candle_range > 0 else 0.5)
        bearish = c.iloc[i] < o.iloc[i]
        if (bearish and c.iloc[previous] > o.iloc[previous] and
                o.iloc[i] >= c.iloc[previous] and c.iloc[i] <= o.iloc[previous]):
            add("bearish_engulfing", "高位看跌吞没",
                "上涨后阴线实体吞没前一交易日阳线实体，显示短线抛压增强", i)
        if (bearish and h.iloc[i] > h.iloc[previous] and low.iloc[i] < low.iloc[previous]
                and c.iloc[i] < c.iloc[previous] and close_position <= 0.35):
            add("bearish_outside_bar", "高位看跌外包线",
                "当日高低点覆盖前一交易日全振幅，且收盘靠近低位", i)
        if (bearish and h.iloc[i] > h.iloc[i-20:i].max() and
                c.iloc[i] < c.iloc[previous] and close_position <= 0.35):
            add("failed_breakout", "创新高后回落",
                "盘中创20日新高后收回前收盘下方，突破未能维持", i)

        if i < 8:
            continue
        idx = [i-2, i-1, i]
        three_bearish = all(c.iloc[j] < o.iloc[j] for j in idx)
        lower_closes = c.iloc[i] < c.iloc[i-1] < c.iloc[i-2]
        start = i - 3
        prior_uptrend = bool(c.iloc[start] > c.iloc[start-5] and
                             (pd.isna(ma20.iloc[start]) or
                              c.iloc[start] > ma20.iloc[start]))
        if not (three_bearish and lower_closes and prior_uptrend):
            continue
        bodies = (c - o).abs()
        long_bodies = all(
            pd.notna(atr.iloc[j]) and bodies.iloc[j] > 0.5 * atr.iloc[j] for j in idx
        )
        opens_inside = all(
            min(o.iloc[j-1], c.iloc[j-1]) <= o.iloc[j] <= max(o.iloc[j-1], c.iloc[j-1])
            for j in (i, i-1)
        )
        if long_bodies and opens_inside:
            add("three_black_crows", "三只乌鸦",
                "上涨后出现三根较长阴线，开盘位置与逐级降低的收盘价均符合严格定义", i)
        else:
            add("three_bearish_candles", "上涨后三连阴",
                "连续三根阴线且收盘逐级降低；开盘位置或实体长度未满足严格三只乌鸦定义", i)
    return list(latest_by_key.values())


def detect_risk_flags(df: pd.DataFrame) -> list:
    """Explain price, momentum, trend and volatility risks independently of votes."""
    if df.empty:
        return []
    flags = detect_price_pattern_risks(df)
    latest = df.iloc[-1]
    i = len(df) - 1

    if len(df) >= 3:
        hist = pd.to_numeric(df.get("macd_hist"), errors="coerce")
        macd = pd.to_numeric(df.get("macd"), errors="coerce")
        signal = pd.to_numeric(df.get("macd_signal"), errors="coerce")
        if hist is not None and macd is not None and signal is not None:
            values = hist.iloc[-3:]
            if (not values.isna().any() and values.iloc[0] > 0 and
                    values.iloc[0] > values.iloc[1] > values.iloc[2] > 0 and
                    macd.iloc[-1] > signal.iloc[-1]):
                flags.append(_risk_flag(
                    "macd_hist_contraction", "上涨动能减弱",
                    f"MACD仍为多头，但红柱连续收缩（{values.iloc[0]:.2f}→"
                    f"{values.iloc[1]:.2f}→{values.iloc[2]:.2f}）",
                    "momentum", df, i,
                ))

    if latest.get("pattern_reversal_down", 0) == 1:
        flags.append(_risk_flag(
            "pattern_reversal_down", "上涨后反转",
            "前期涨幅较大，近3个交易日收益已转负", "price_pattern", df, i,
        ))

    close = latest.get("close")
    ma5, ma10 = latest.get("ma_5"), latest.get("ma_10")
    if close is not None and pd.notna(ma5) and close < ma5:
        if pd.notna(ma10) and close < ma10:
            detail = f"收盘跌破MA5和MA10（{close:.2f} < {ma5:.2f} / {ma10:.2f}）"
        else:
            detail = f"收盘跌破MA5（{close:.2f} < {ma5:.2f}），短期走势转弱"
        flags.append(_risk_flag(
            "below_short_ma", "短期均线转弱", detail, "short_trend", df, i,
        ))

    if len(df) >= 4 and close is not None and latest.get("open") is not None:
        prior_low = pd.to_numeric(df["low"].iloc[-4:-1], errors="coerce").min()
        if pd.notna(prior_low) and close < prior_low and close < latest["open"]:
            flags.append(_risk_flag(
                "support_break", "跌破短期支撑",
                f"收盘低于此前3个交易日最低价的最低值 {prior_low:.2f}",
                "support", df, i,
            ))

    atr, price = latest.get("atr"), latest.get("close")
    if atr is not None and price:
        atr_pct = atr / price
        if pd.notna(atr_pct) and atr_pct > 0.05:
            flags.append(_risk_flag(
                "high_volatility", "高波动风险",
                f"ATR占股价 {atr_pct:.1%}，只提示风险，不代表看跌方向",
                "volatility", df, i,
            ))
    return flags


class TechnicalSignalGenerator:
    """技术信号生成器

    基于多种技术指标生成买入/卖出信号，并提供信号解释。
    """

    def __init__(self):
        """Initialize TechnicalSignalsAnalyzer."""
        self.signals = []
        self.explanations = []

    def analyze(self, df: pd.DataFrame, fast_mode: bool = False) -> Dict[str, Any]:
        """分析技术指标并生成信号

        Args:
            df: 包含技术指标的 DataFrame
            fast_mode: 极速模式，只检查核心指标以减少 CPU 开销

        Returns:
            包含信号、解释和置信度的字典
        """
        if df.empty:
            return {
                "direction": "NEUTRAL",
                "confidence": 0.0,
                "signals": [],
                "bullish_factors": [],
                "bearish_factors": [],
                "neutral_factors": [],
                "bullish_details": [],
                "bearish_details": [],
                "technical_groups": [],
                "risk_flags": [],
                "atr_pct": None,
                "confidence_basis": "signal_groups",
                "risk_data_basis": "completed_bars",
            }

        latest = df.iloc[-1]
        self.signals = []
        self.explanations = []

        bullish_factors = []
        bearish_factors = []
        neutral_factors = []
        bullish_details = []
        bearish_details = []
        observed = []

        for key, method, needs_df, in_fast in CHECKS:
            if fast_mode and not in_fast:
                continue
            check = getattr(self, method)
            signal, explanation = check(latest, df) if needs_df else check(latest)
            observed.append((key, signal))
            if signal == "BULLISH":
                bullish_factors.append(explanation)
                bullish_details.append(factor_detail(key, explanation))
            elif signal == "BEARISH":
                bearish_factors.append(explanation)
                bearish_details.append(factor_detail(key, explanation))
            else:
                neutral_factors.append(explanation)

        observed_by_key = dict(observed)
        groups = []
        for group_key, label, keys in SIGNAL_GROUPS:
            signals = [observed_by_key[key] for key in keys if key in observed_by_key]
            if not signals:
                continue
            group_up = signals.count("BULLISH")
            group_down = signals.count("BEARISH")
            group_direction = ("UP" if group_up > group_down else
                               "DOWN" if group_down > group_up else "NEUTRAL")
            groups.append({
                "key": group_key,
                "label": label,
                "direction": group_direction,
                "bullish_count": group_up,
                "bearish_count": group_down,
            })

        group_up = sum(g["direction"] == "UP" for g in groups)
        group_down = sum(g["direction"] == "DOWN" for g in groups)
        direction = ("UP" if group_up > group_down else
                     "DOWN" if group_down > group_up else "NEUTRAL")
        confidence = 0.5 + abs(group_up - group_down) / max(len(groups), 1) * 0.5
        if direction == "NEUTRAL":
            confidence = 0.5
        signal_strength = abs(group_up - group_down)
        atr, price = latest.get("atr"), latest.get("close")
        atr_pct = (float(atr / price)
                   if atr is not None and price and pd.notna(atr) else None)

        return {
            "direction": direction,
            "confidence": confidence,
            "confidence_basis": "signal_groups",
            "bullish_count": len(bullish_factors),
            "bearish_count": len(bearish_factors),
            "neutral_count": len(neutral_factors),
            "bullish_factors": bullish_factors,
            "bearish_factors": bearish_factors,
            "neutral_factors": neutral_factors,
            "bullish_details": bullish_details,
            "bearish_details": bearish_details,
            "signal_strength": signal_strength,
            "technical_groups": groups,
            "risk_flags": detect_risk_flags(df),
            "atr_pct": atr_pct,
            "risk_data_basis": "completed_bars",
        }

    def _check_moving_averages(
        self, latest: pd.Series, df: pd.DataFrame
    ) -> Tuple[str, str]:
        """检查均线信号"""
        price = latest.get("close", 0)
        ma5 = latest.get("ma_5", None)
        ma10 = latest.get("ma_10", None)
        ma20 = latest.get("ma_20", None)
        latest.get("ma_60", None)

        if ma5 is None or ma20 is None:
            return "NEUTRAL", "均线数据不足"

        # 价格在均线上方
        above_ma5 = price > ma5 if ma5 else False
        above_ma20 = price > ma20 if ma20 else False

        # 均线排列
        ma_bullish = (ma5 > ma10 > ma20) if (ma5 and ma10 and ma20) else False
        ma_bearish = (ma5 < ma10 < ma20) if (ma5 and ma10 and ma20) else False

        if ma_bullish and above_ma5:
            return (
                "BULLISH",
                f"均线多头排列 (MA5>{ma5:.2f}>MA10>{ma10:.2f}>MA20>{ma20:.2f})",
            )
        elif ma_bearish and not above_ma20:
            return (
                "BEARISH",
                f"均线空头排列 (MA5<{ma5:.2f}<MA10<{ma10:.2f}<MA20<{ma20:.2f})",
            )
        elif above_ma20:
            return "BULLISH", f"价格在MA20上方 ({price:.2f} > {ma20:.2f})"
        elif not above_ma20:
            return "BEARISH", f"价格跌破MA20 ({price:.2f} < {ma20:.2f})"
        else:
            return "NEUTRAL", "均线系统中性"

    def _check_rsi(self, latest: pd.Series) -> Tuple[str, str]:
        """检查RSI信号 - 优化阈值"""
        rsi = latest.get("rsi", None)
        if rsi is None:
            return "NEUTRAL", "RSI数据不足"

        if rsi < 25:
            return "BULLISH", f"RSI极度超卖 ({rsi:.1f}<25)，强反转信号"
        elif rsi < 35:
            return "BULLISH", f"RSI超卖 ({rsi:.1f}<35)，反弹概率大"
        elif rsi > 75:
            return "BEARISH", f"RSI极度超买 ({rsi:.1f}>75)，回调风险高"
        elif rsi > 65:
            return "BEARISH", f"RSI超买 ({rsi:.1f}>65)，需谨慎"
        elif rsi < 45:
            return "BULLISH", f"RSI偏低有反弹机会 ({rsi:.1f})"
        elif rsi > 55:
            return "BEARISH", f"RSI偏强注意风险 ({rsi:.1f})"
        else:
            return "NEUTRAL", f"RSI中性区域 ({rsi:.1f})"

    def _check_macd(self, latest: pd.Series, df: pd.DataFrame) -> Tuple[str, str]:
        """检查MACD信号 - 增强背离检测"""
        macd = latest.get("macd", None)
        signal = latest.get("macd_signal", None)
        hist = latest.get("macd_hist", None)

        if macd is None or signal is None:
            return "NEUTRAL", "MACD数据不足"

        # 金叉死叉检测 (检查最近2天)
        if len(df) >= 2:
            prev_hist = df.iloc[-2].get("macd_hist", 0)
            curr_hist = hist if hist else 0

            if prev_hist < 0 and curr_hist > 0:
                return "BULLISH", "MACD金叉 (柱状图由负转正)"
            elif prev_hist > 0 and curr_hist < 0:
                return "BEARISH", "MACD死叉 (柱状图由正转负)"

        # 柱状图连续放大检测 (趋势确认)
        if len(df) >= 3 and hist is not None:
            hist_2d = df.iloc[-2].get("macd_hist", 0)
            hist_3d = df.iloc[-3].get("macd_hist", 0)
            if not pd.isna(hist_2d) and not pd.isna(hist_3d):
                if hist > 0 and hist > hist_2d > hist_3d:
                    return "BULLISH", f"MACD柱状图连续放大 (DIF={macd:.4f})"
                elif hist < 0 and hist < hist_2d < hist_3d:
                    return "BEARISH", f"MACD柱状图连续放大 (DIF={macd:.4f})"
                elif hist > 0 and hist_3d > hist_2d > hist:
                    return "BULLISH", (
                        f"MACD仍为多头，但红柱连续收缩 ({hist_3d:.2f}→"
                        f"{hist_2d:.2f}→{hist:.2f})"
                    )

        # MACD方向
        if hist is not None:
            if hist > 0 and macd > signal:
                return "BULLISH", f"MACD多头 (DIF>{macd:.4f}, DEA>{signal:.4f})"
            elif hist < 0 and macd < signal:
                return "BEARISH", f"MACD空头 (DIF<{macd:.4f}, DEA<{signal:.4f})"

        return "NEUTRAL", "MACD中性"

    def _check_bollinger_bands(self, latest: pd.Series) -> Tuple[str, str]:
        """检查布林带信号"""
        price = latest.get("close", 0)
        bb_upper = latest.get("bb_upper", None)
        bb_lower = latest.get("bb_lower", None)
        bb_position = latest.get("bb_position", None)

        if bb_upper is None or bb_lower is None:
            return "NEUTRAL", "布林带数据不足"

        if price <= bb_lower:
            return "BULLISH", f"价格触及布林带下轨 ({price:.2f} <= {bb_lower:.2f})"
        elif price >= bb_upper:
            return "BEARISH", f"价格触及布林带上轨 ({price:.2f} >= {bb_upper:.2f})"
        elif bb_position is not None:
            if bb_position < 0.2:
                return "BULLISH", f"价格位于布林带低位 ({bb_position:.1%})"
            elif bb_position > 0.8:
                return "BEARISH", f"价格位于布林带高位 ({bb_position:.1%})"

        return "NEUTRAL", "布林带位置中性"

    def _check_volume(self, latest: pd.Series, df: pd.DataFrame) -> Tuple[str, str]:
        """检查成交量信号 - 优化阈值"""
        volume_ratio = latest.get("volume_ratio", None)
        price_change = latest.get("returns", 0) if "returns" in latest else 0

        if volume_ratio is None:
            return "NEUTRAL", "成交量数据不足"

        if volume_ratio > 2.5 and price_change > 0.01:
            return (
                "BULLISH",
                f"放量大涨 (量比{volume_ratio:.1f}，涨幅{price_change:.1%})",
            )
        elif volume_ratio > 2.0 and price_change < -0.01:
            return (
                "BEARISH",
                f"放量大跌 (量比{volume_ratio:.1f}，跌幅{abs(price_change):.1%})",
            )
        elif volume_ratio < 0.5 and price_change < 0:
            return "BULLISH", f"缩量下跌，抛压减轻 (量比{volume_ratio:.1f})"
        elif volume_ratio > 1.5 and price_change > 0:
            return (
                "BULLISH",
                f"温和放量上涨 (量比{volume_ratio:.1f}，涨幅{price_change:.1%})",
            )
        elif volume_ratio < 0.3:
            return "NEUTRAL", f"极度缩量，等待变盘 (量比{volume_ratio:.1f})"

        return "NEUTRAL", f"成交量正常 (量比{volume_ratio:.1f})"

    def _check_momentum(self, latest: pd.Series) -> Tuple[str, str]:
        """检查动量信号"""
        momentum_5 = latest.get("momentum_5", None)
        momentum_10 = latest.get("momentum_10", None)
        momentum_20 = latest.get("momentum_20", None)

        if momentum_5 is None:
            return "NEUTRAL", "动量数据不足"

        if momentum_5 is not None and momentum_5 > 0.03:
            return "BULLISH", f"5日动量强劲 ({momentum_5:.1%})"
        elif momentum_5 is not None and momentum_5 < -0.03:
            return "BEARISH", f"5日动量疲弱 ({momentum_5:.1%})"
        elif momentum_10 is not None and momentum_20 is not None:
            if momentum_5 > momentum_10 > momentum_20:
                return "BULLISH", "动量加速上升"
            elif momentum_5 < momentum_10 < momentum_20:
                return "BEARISH", "动量加速下降"

        return "NEUTRAL", "动量中性"

    def _check_kdj(self, latest: pd.Series) -> Tuple[str, str]:
        """检查KDJ信号"""
        k = latest.get("stoch_k", None)
        d = latest.get("stoch_d", None)

        if k is None or d is None:
            return "NEUTRAL", "KDJ数据不足"

        if k < 20 and d < 20:
            return "BULLISH", f"KDJ超卖 (K={k:.1f}, D={d:.1f})"
        elif k > 80 and d > 80:
            return "BEARISH", f"KDJ超买 (K={k:.1f}, D={d:.1f})"
        elif k > d and k < 50:
            return "BULLISH", f"KDJ金叉向上 (K={k:.1f} > D={d:.1f})"
        elif k < d and k > 50:
            return "BEARISH", f"KDJ死叉向下 (K={k:.1f} < D={d:.1f})"

        return "NEUTRAL", f"KDJ中性 (K={k:.1f}, D={d:.1f})"

    def _check_atr(self, latest: pd.Series, df: pd.DataFrame) -> Tuple[str, str]:
        """检查ATR波动率信号"""
        atr = latest.get("atr", None)
        price = latest.get("close", 0)

        if atr is None or price == 0:
            return "NEUTRAL", "ATR数据不足"

        atr_pct = atr / price * 100

        if atr_pct < 2:
            return "NEUTRAL", f"低波动率 (ATR {atr_pct:.1f}%)，等待突破"
        elif atr_pct > 5:
            return "NEUTRAL", f"高波动率 (ATR {atr_pct:.1f}%)，仅提示风险，不计方向票"

        return "NEUTRAL", f"波动率正常 (ATR {atr_pct:.1f}%)"

    def _check_adx(self, latest: pd.Series) -> Tuple[str, str]:
        """检查ADX趋势强度信号"""
        adx = latest.get("adx", None)
        plus_di = latest.get("dmi_plus_di", None)
        minus_di = latest.get("dmi_minus_di", None)

        if adx is None:
            return "NEUTRAL", "ADX数据不足"

        if adx > 25:
            if plus_di is not None and minus_di is not None:
                if plus_di > minus_di:
                    return (
                        "BULLISH",
                        f"ADX趋势强劲 (ADX={adx:.1f}, +DI>{plus_di:.1f}>-DI>{minus_di:.1f})",
                    )
                elif minus_di > plus_di:
                    return (
                        "BEARISH",
                        f"ADX趋势强劲 (ADX={adx:.1f}, -DI>{minus_di:.1f}>+DI>{plus_di:.1f})",
                    )
            return "NEUTRAL", f"ADX趋势中等 (ADX={adx:.1f})"
        elif adx < 20:
            return "NEUTRAL", f"ADX无明确趋势 (ADX={adx:.1f})，观望"

        return "NEUTRAL", f"ADX趋势一般 (ADX={adx:.1f})"

    def _check_mfi(self, latest: pd.Series) -> Tuple[str, str]:
        """检查MFI资金流信号"""
        mfi = latest.get("mfi", None)

        if mfi is None:
            return "NEUTRAL", "MFI数据不足"

        if mfi < 20:
            return "BULLISH", f"MFI严重超卖 (MFI={mfi:.1f}<20)，资金流出极端"
        elif mfi < 30:
            return "BULLISH", f"MFI超卖 (MFI={mfi:.1f})，可能出现反弹"
        elif mfi > 80:
            return "BEARISH", f"MFI严重超买 (MFI={mfi:.1f}>80)，资金流入极端"
        elif mfi > 70:
            return "BEARISH", f"MFI超买 (MFI={mfi:.1f})，需警惕回调"

        return "NEUTRAL", f"MFI正常 (MFI={mfi:.1f})"

    def _check_cci(self, latest: pd.Series) -> Tuple[str, str]:
        """检查CCI信号"""
        cci = latest.get("cci", None)

        if cci is None:
            return "NEUTRAL", "CCI数据不足"

        if cci < -150:
            return "BULLISH", f"CCI极度超卖 (CCI={cci:.0f}<-150)，强反转信号"
        elif cci < -100:
            return "BULLISH", f"CCI超卖 (CCI={cci:.0f})，关注反弹"
        elif cci > 150:
            return "BEARISH", f"CCI极度超买 (CCI={cci:.0f}>150)，注意风险"
        elif cci > 100:
            return "BEARISH", f"CCI超买 (CCI={cci:.0f})，需谨慎"

        return "NEUTRAL", f"CCI正常 (CCI={cci:.0f})"

    def _check_dmi(self, latest: pd.Series) -> Tuple[str, str]:
        """检查DMI方向运动指标信号"""
        plus_di = latest.get("dmi_plus_di", None)
        minus_di = latest.get("dmi_minus_di", None)

        if plus_di is None or minus_di is None:
            return "NEUTRAL", "DMI数据不足"

        diff = plus_di - minus_di

        if diff > 10:
            return (
                "BULLISH",
                f"DMI多头优势 (+DI={plus_di:.1f}, -DI={minus_di:.1f}, 差值={diff:.1f})",
            )
        elif diff < -10:
            return (
                "BEARISH",
                f"DMI空头优势 (+DI={plus_di:.1f}, -DI={minus_di:.1f}, 差值={diff:.1f})",
            )
        elif diff > 0:
            return "BULLISH", f"DMI略偏多头 (+DI={plus_di:.1f}>-DI={minus_di:.1f})"
        elif diff < 0:
            return "BEARISH", f"DMI略偏空头 (+DI={plus_di:.1f}<-DI={minus_di:.1f})"

        return "NEUTRAL", f"DMI均衡 (+DI={plus_di:.1f}, -DI={minus_di:.1f})"

    def _check_rsi_divergence(
        self, latest: pd.Series, df: pd.DataFrame
    ) -> Tuple[str, str]:
        """检查RSI背离信号 - 价格新低但RSI未创新低"""
        if len(df) < 20:
            return "NEUTRAL", "RSI背离检测数据不足"

        rsi = latest.get("rsi", None)
        if rsi is None:
            return "NEUTRAL", "RSI数据不足"

        # 查找近20日的价格和RSI最低点
        recent = df.iloc[-20:]
        price_min_idx = recent["close"].idxmin()
        price_min = recent["close"].min()

        current_price = latest["close"]

        # 底背离：价格接近新低但RSI明显高于之前的RSI低点
        if current_price <= price_min * 1.02:  # 价格在低点附近2%内
            # 找到价格低点时的RSI
            rsi_at_low = recent.loc[price_min_idx, "rsi"]
            if not pd.isna(rsi_at_low) and rsi > rsi_at_low + 5:
                return (
                    "BULLISH",
                    f"RSI底背离 (RSI={rsi:.1f} > 低点RSI={rsi_at_low:.1f})",
                )

        # 顶背离：价格接近新高但RSI未创新高
        price_max_idx = recent["close"].idxmax()
        price_max = recent["close"].max()

        if current_price >= price_max * 0.98:  # 价格在高点附近2%内
            rsi_at_high = recent.loc[price_max_idx, "rsi"]
            if not pd.isna(rsi_at_high) and rsi < rsi_at_high - 5:
                return (
                    "BEARISH",
                    f"RSI顶背离 (RSI={rsi:.1f} < 高点RSI={rsi_at_high:.1f})",
                )

        return "NEUTRAL", f"RSI无明显背离 (RSI={rsi:.1f})"

    def _check_volume_price_divergence(
        self, latest: pd.Series, df: pd.DataFrame
    ) -> Tuple[str, str]:
        """检查量价背离信号 - 价格涨但量缩，或价格跌但量缩"""
        if len(df) < 5:
            return "NEUTRAL", "量价背离检测数据不足"

        price_change_5d = (latest["close"] - df["close"].iloc[-5]) / df["close"].iloc[
            -5
        ]
        vol_ratio = latest.get("volume_ratio", None)

        if vol_ratio is None:
            return "NEUTRAL", "成交量数据不足"

        # 价涨量缩 - 上涨乏力
        if price_change_5d > 0.02 and vol_ratio < 0.7:
            return (
                "BEARISH",
                f"量价背离(价涨量缩) - 5日涨{price_change_5d:.1%}但量比仅{vol_ratio:.1f}",
            )
        # 价跌量缩 - 抛压减轻
        elif price_change_5d < -0.02 and vol_ratio < 0.7:
            return (
                "BULLISH",
                f"量价背离(价跌量缩) - 5日跌{abs(price_change_5d):.1%}且量比仅{vol_ratio:.1f}",
            )
        # 价跌量增 - 主力出逃
        elif price_change_5d < -0.02 and vol_ratio > 1.5:
            return (
                "BEARISH",
                f"放量下跌 - 5日跌{abs(price_change_5d):.1%}且量比{vol_ratio:.1f}",
            )
        # 价涨量增 - 健康上涨
        elif price_change_5d > 0.02 and vol_ratio > 1.2:
            return (
                "BULLISH",
                f"价量齐升 - 5日涨{price_change_5d:.1%}且量比{vol_ratio:.1f}",
            )

        return "NEUTRAL", "量价关系正常"

    def _check_ichimoku(self, latest: pd.Series) -> Tuple[str, str]:
        """检查Ichimoku云信号 - 使用已有指标模拟"""
        # Ichimoku参数: 转换线(9), 基准线(26), 先行带A(26), 先行带B(52)
        # 使用均线近似: MA5 ~ 转换线, MA20 ~ 基准线
        price = latest.get("close", 0)
        ma5 = latest.get("ma_5", None)
        ma10 = latest.get("ma_10", None)
        ma20 = latest.get("ma_20", None)
        ma60 = latest.get("ma_60", None)

        if ma5 is None or ma20 is None:
            return "NEUTRAL", "Ichimoku数据不足"

        # 价格在云层上方 (多头)
        if ma10 is not None and ma60 is not None:
            cloud_top = max(ma10, ma60)  # 模拟先行带上沿
            cloud_bottom = min(ma10, ma60)  # 模拟先行带下沿

            if price > cloud_top and ma5 > ma20:
                return "BULLISH", f"价格在云层上方 (价格>{cloud_top:.2f}>云层)"
            elif price < cloud_bottom and ma5 < ma20:
                return "BEARISH", f"价格在云层下方 (价格<{cloud_bottom:.2f}<云层)"

        # 转换线与基准线交叉
        if ma5 > ma20:
            return "BULLISH", f"Ichimoku多头 (转换线>{ma5:.2f}>基准线>{ma20:.2f})"
        elif ma5 < ma20:
            return "BEARISH", f"Ichimoku空头 (转换线<{ma5:.2f}<基准线<{ma20:.2f})"

        return "NEUTRAL", "Ichimoku中性"

    def _check_williams_r(self, latest: pd.Series) -> Tuple[str, str]:
        """检查Williams %R信号 - 使用RSI和KDJ近似"""
        # Williams %R: -100到0, 超卖<-80, 超买>-20
        # 使用stoch_k近似: willr = stoch_k - 100
        stoch_k = latest.get("stoch_k", None)
        if stoch_k is None:
            return "NEUTRAL", "Williams %R数据不足"

        willr = stoch_k - 100  # 转换为Williams %R范围

        if willr < -80:
            return "BULLISH", f"Williams %R超卖 ({willr:.0f}<-80)"
        elif willr > -20:
            return "BEARISH", f"Williams %R超买 ({willr:.0f}>-20)"
        elif willr < -50:
            return "BULLISH", f"Williams %R偏弱 ({willr:.0f})"
        elif willr > -50:
            return "BEARISH", f"Williams %R偏强 ({willr:.0f})"

        return "NEUTRAL", f"Williams %R中性 ({willr:.0f})"

    def _check_obv(self, latest: pd.Series, df: pd.DataFrame) -> Tuple[str, str]:
        """检查OBV量能信号 - 通过A/D线判断"""
        ad_oscillator = latest.get("ad_oscillator", None)
        if ad_oscillator is None:
            return "NEUTRAL", "OBV数据不足"

        if pd.isna(ad_oscillator):
            return "NEUTRAL", "OBV数据不足"

        if ad_oscillator > 0:
            return "BULLISH", "OBV/A-D线向上 (资金流入)"
        elif ad_oscillator < 0:
            return "BEARISH", "OBV/A-D线向下 (资金流出)"

        return "NEUTRAL", "OBV/A-D线中性"

    def _check_streak(self, latest: pd.Series) -> Tuple[str, str]:
        """检查连续涨跌信号"""
        streak_up_3 = latest.get("streak_up_3", 0)
        streak_down_3 = latest.get("streak_down_3", 0)

        if streak_up_3 == 1:
            return "BEARISH", "连续3日上涨，可能回调"
        elif streak_down_3 == 1:
            return "BULLISH", "连续3日下跌，可能反弹"

        return "NEUTRAL", "无明显连续涨跌"
