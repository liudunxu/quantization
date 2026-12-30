"""预测结果格式化器 - 支持多种输出格式

The text output used to print an ML probability distribution, model
accuracy/precision/recall and a "low risk / consider buying" rating. The ML
model was removed from the direction path, so every one of those numbers was a
0.5 placeholder (or a stale metric file) and the rating contradicted the
project's own finding that next-day direction is ~52% accurate. This version
prints only fields that are actually populated.
"""

import json
from typing import Any, Dict


class PredictionFormatter:
    """预测结果格式化器

    支持输出格式：text (默认), json, csv
    """

    def format(self, prediction: Dict[str, Any], fmt: str = "text") -> str:
        """根据格式输出

        Args:
            prediction: 预测结果字典
            fmt: 输出格式 ('text', 'json', 'csv')

        Returns:
            格式化后的字符串
        """
        formatters = {
            "text": self._format_text,
            "json": self._format_json,
            "csv": self._format_csv,
        }
        formatter = formatters.get(fmt, self._format_text)
        return formatter(prediction)

    def _format_text(self, p: Dict[str, Any]) -> str:
        """纯文本格式 - 带详细解释"""
        direction_emoji = {"UP": "↑", "DOWN": "↓", "NEUTRAL": "→"}
        direction_label = {
            "UP": "看涨 (BULLISH)",
            "DOWN": "看跌 (BEARISH)",
            "NEUTRAL": "中性 (NEUTRAL)",
        }

        stock_name = p.get("stock_name", p.get("stock_code", "N/A"))
        stock_code = p.get("stock_code", "N/A")
        direction = p.get("direction", "NEUTRAL")
        rule = p.get("strategy_rule")
        source = f"MA50趋势基线 {rule}" if rule else "价格 vs MA50"

        trend = p.get("trend_ma50")
        gap = p.get("trend_gap")
        gap_str = f"{gap * 100:+.1f}%" if gap is not None else "-"
        if trend in ("up", "down"):
            trend_str = f"{'站上' if trend == 'up' else '跌破'} MA50"
            if gap is not None:
                trend_str += f" ({gap * 100:+.1f}%)"
        else:
            trend_str = "-"

        m20 = p.get("momentum_20d")
        m20_str = f"{m20 * 100:+.1f}%" if m20 is not None else "-"

        tech_dir = p.get("technical_direction", "NEUTRAL")
        tech_conf = p.get("technical_confidence")
        tech_str = tech_dir + (f"（一致度 {tech_conf:.0%}）" if tech_conf is not None else "")

        computed = p.get("computed_at", "N/A") + ("（缓存）" if p.get("from_cache") else "")

        lines = [
            "=" * 60,
            f"  STOCK PREDICTION - {stock_name} ({stock_code})",
            "=" * 60,
            "",
            f"  现价 (Price)        : {p.get('current_price', 0):.2f}",
            f"  数据截至 (Data)     : {p.get('prediction_date', 'N/A')}",
            f"  预测日 (Target)     : {p.get('target_date', 'N/A')}",
            f"  计算时间            : {computed}",
            "",
            "  ══════════════════════════════════════════════════════",
            "  预测结果 (PREDICTION RESULT)",
            "  ══════════════════════════════════════════════════════",
            "",
            f"  中期趋势方向        : {direction} {direction_emoji.get(direction, '')}",
            f"  信号 (Signal)       : {direction_label.get(direction, 'N/A')}",
            f"  方向来源            : {source}",
            f"  MA50乖离            : {gap_str}",
            "                        （实际偏离幅度，不是上涨概率）",
            "",
            "  ══════════════════════════════════════════════════════",
            "  趋势信号 (TREND SIGNALS)",
            "  ══════════════════════════════════════════════════════",
            "",
            f"  价格 vs MA50        : {trend_str}",
            f"  20日动量            : {m20_str}",
            f"  技术面分组投票      : {tech_str}",
            "",
        ]

        risk_flags = p.get("risk_flags") or []
        if risk_flags:
            lines.extend([
                "  ══════════════════════════════════════════════════════",
                "  短期风险（仅基于已完成收盘K线，不改MA50主方向）",
                "  ══════════════════════════════════════════════════════",
                "",
            ])
            for flag in risk_flags[:8]:
                age = flag.get("age_sessions", 0)
                when = flag.get("date") or "最近"
                if age:
                    when += f"（{age}个交易日前）"
                lines.append(f"  - [{when}] {flag.get('label', '风险提示')}："
                             f"{flag.get('detail', '')}")
            lines.append("")

        for key, title in (("bullish_factors", "看涨因素 (BULLISH FACTORS)"),
                           ("bearish_factors", "看跌因素 (BEARISH FACTORS)")):
            factors = p.get(key) or []
            if not factors:
                continue
            lines.extend([
                "  ══════════════════════════════════════════════════════",
                f"  {title}",
                "  ══════════════════════════════════════════════════════",
                "",
            ])
            for i, factor in enumerate(factors[:6], 1):
                lines.append(f"  {i}. {factor}")
            lines.append("")

        lines.extend([
            "  ══════════════════════════════════════════════════════",
            "  ⚠️  单股方向尚未证明扣费后具有正收益；ML 模型已从方向路径",
            "     移除（历史实测约 50%）。信号一致或高置信筛选也未能稳定提高命中率。",
            "     历史收盘到收盘命中率不等于次日开盘可执行收益。仅供研究参考。",
            "     投资有风险，入市需谨慎",
            "=" * 60,
        ])

        return "\n".join(lines)

    def _format_json(self, p: Dict[str, Any]) -> str:
        """JSON格式"""
        # 处理不可序列化的对象
        clean_data = {}
        for key, value in p.items():
            if isinstance(value, (list, dict)):
                clean_data[key] = value
            elif hasattr(value, "item"):  # numpy scalar
                clean_data[key] = value.item()
            elif hasattr(value, "tolist"):  # numpy array
                clean_data[key] = value.tolist()
            else:
                clean_data[key] = value
        return json.dumps(clean_data, indent=2, default=str)

    def _format_csv(self, p: Dict[str, Any]) -> str:
        """CSV格式（只含实际有值的字段）"""
        headers = [
            "stock_code",
            "stock_name",
            "prediction_date",
            "target_date",
            "current_price",
            "direction",
            "strategy_rule",
            "confidence",
            "confidence_basis",
            "trend_ma50",
            "trend_gap",
            "momentum_20d",
            "technical_direction",
            "technical_confidence",
            "computed_at",
            "from_cache",
        ]

        values = []
        for h in headers:
            val = p.get(h, "")
            if isinstance(val, float):
                values.append(f"{val:.4f}")
            else:
                values.append(str(val))

        return ",".join(headers) + "\n" + ",".join(values)
