"""Plain-language guide for the technical indicators used in signals.

Each indicator gets an importance (3 高 / 2 中 / 1 低) and a one-line "why we
look at it", so non-professional readers can weigh the factors themselves.

Importance is a heuristic grounded in docs/TRADING_LOGIC.md §8: trend/MA and
momentum are the signals that actually beat the ML baseline out of sample;
oscillators (RSI/KDJ/CCI/...) are non-stationary and only corroborate. It is
NOT a per-indicator backtest — do not read it as measured edge.
"""

IMPORTANCE_LABEL = {3: "高", 2: "中", 1: "低"}

INDICATORS = {
    "ma": {
        "name": "均线系统", "importance": 3,
        "why": "均线是一段时间的平均持仓成本。价格站上均线、短均线在长均线上方，说明近期买入者多数盈利、趋势向上；实测价格相对 MA50 的位置比 ML 模型更准。",
    },
    "momentum": {
        "name": "动量", "importance": 3,
        "why": "涨跌的惯性。近 5/10/20 日涨幅同向放大说明趋势在延续；实测 20 日视角下动量/趋势比模型更可靠。",
    },
    "macd": {
        "name": "MACD", "importance": 2,
        "why": "快慢两条指数均线之差，看趋势的加速度。金叉/死叉与柱状图放大用来确认趋势是否还在加强，单独用偏滞后。",
    },
    "adx": {
        "name": "ADX 趋势强度", "importance": 2,
        "why": "只衡量趋势有多强、不指方向。ADX>25 说明不是震荡市，趋势类信号更可信；方向要看 +DI/-DI。",
    },
    "dmi": {
        "name": "DMI 方向动能", "importance": 2,
        "why": "+DI/-DI 分别代表上涨/下跌动能，差值给出方向倾向；需与 ADX 一起看，弱趋势里的方向差意义不大。",
    },
    "atr": {
        "name": "ATR 波动率", "importance": 2,
        "why": "平均每日真实波幅，衡量风险而非方向。波动率高意味着同样仓位承受更大回撤，用来提醒控制仓位。",
    },
    "volume": {
        "name": "成交量", "importance": 2,
        "why": "量是价的确认。上涨放量说明有资金跟进，下跌缩量说明抛压减轻；无量上涨往往不可持续。",
    },
    "vol_price": {
        "name": "量价关系", "importance": 2,
        "why": "把 5 日涨跌与量比一起看：价涨量缩是乏力，价跌量缩是抛压减轻，价量齐升才健康。",
    },
    "obv": {
        "name": "OBV/A-D 资金流", "importance": 2,
        "why": "把成交量按涨跌方向累加，近似资金流入/流出，确认价格变动背后有没有量支持。",
    },
    "ichimoku": {
        "name": "一目均衡云", "importance": 2,
        "why": "多条均线围成云层，价格在云上方偏多、云下方偏空；本项目用均线近似，作趋势的另一种确认。",
    },
    "rsi_div": {
        "name": "RSI 背离", "importance": 2,
        "why": "价格创新低但 RSI 未创新低（底背离）说明下跌动能衰减，是反转的早期线索，比单纯超买超卖更有信息量。",
    },
    "rsi": {
        "name": "RSI", "importance": 1,
        "why": "14 日涨跌力量对比，>65 超买、<35 超卖。震荡市有用，但强趋势里会长期钝化；实测这类震荡指标符号不稳，只作辅助。",
    },
    "kdj": {
        "name": "KDJ", "importance": 1,
        "why": "随机指标，看收盘价在近期区间的位置。超买超卖与金叉死叉反应快、噪声也大，只作辅助。",
    },
    "boll": {
        "name": "布林带", "importance": 1,
        "why": "价格相对 ±2 倍标准差通道的位置。触轨常被视为超买超卖，但强趋势里价格可沿轨走很久，只作辅助。",
    },
    "mfi": {
        "name": "MFI 资金流", "importance": 1,
        "why": "带成交量的 RSI，衡量资金流入流出的极端程度；阈值信号在趋势市里同样钝化，只作辅助。",
    },
    "cci": {
        "name": "CCI", "importance": 1,
        "why": "价格偏离统计平均的程度，±100 外视为超买超卖；非平稳，只作辅助。",
    },
    "willr": {
        "name": "Williams %R", "importance": 1,
        "why": "与 KDJ 同源的超买超卖指标（本项目用 stoch_k 近似），信息重复，只作辅助。",
    },
    "streak": {
        "name": "连续涨跌", "importance": 1,
        "why": "连涨 3 日提示短期回调、连跌 3 日提示反弹，是经验性均值回归线索，证据弱。",
    },
}


def factor_detail(key: str, text: str) -> dict:
    """Attach the guide entry to one factor string (unknown key -> no meta)."""
    info = INDICATORS.get(key)
    if not info:
        return {"text": text}
    return {
        "text": text,
        "key": key,
        "indicator": info["name"],
        "importance": info["importance"],
        "why": info["why"],
    }
