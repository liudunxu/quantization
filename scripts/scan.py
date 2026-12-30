#!/usr/bin/env python
"""股票扫描器 - 根据预测信号和技术指标筛选符合条件的股票

扫描 watchlist (stocks.txt) 中的股票，按照预测置信度、方向、
技术信号强度等条件进行筛选，输出可操作的交易信号列表。

适合中线交易风格：每日盘前/盘后运行一次。

Usage:
    python scripts/scan.py                            # 默认扫描全部 (fast_mode)
    python scripts/scan.py --zone cn                 # 只扫描 A 股
    python scripts/scan.py --zone hk                 # 只扫描港股
    python scripts/scan.py --zone us                 # 只扫描美股
    python scripts/scan.py --direction up            # 只看看多信号
    python scripts/scan.py --min-confidence 0.70     # 最低置信度 70%
    python scripts/scan.py --top 10                  # 只显示前 10 只
    python scripts/scan.py --output json              # JSON 格式输出
    python scripts/scan.py --watchlist my_stocks.txt  # 自定义 watchlist
"""

import argparse
import json
import logging
import os
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.notification.notifier import Notifier
from src.utils.stock_info import STOCK_NAMES, ZONE_SUFFIX

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_WATCHLIST = "stocks.txt"


def load_watchlist(path: str = DEFAULT_WATCHLIST) -> List[str]:
    """Load stock codes from watchlist file (canonical form)."""
    from scripts.prediction_strategies import normalize_stock_code

    watchlist_path = project_root / path
    if not watchlist_path.exists():
        logger.warning(f"Watchlist not found: {watchlist_path}")
        return []
    codes = []
    with open(watchlist_path, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                # stocks.txt uses 00700.HK while names/strategies/positions
                # use 0700.HK; normalize so lookups and matching work.
                codes.append(normalize_stock_code(line))
    return codes


def filter_by_zone(codes: List[str], zone: Optional[str] = None) -> List[str]:
    """Filter stock codes by market zone."""
    if zone is None:
        return codes
    suffixes = ZONE_SUFFIX.get(zone, [])
    filtered = []
    for code in codes:
        if zone == "us":
            if "." not in code:
                filtered.append(code)
        else:
            if any(code.endswith(s) for s in suffixes):
                filtered.append(code)
    return filtered


def _prewarm_js_engine() -> None:
    """Initialize the V8 engine once, before any scan thread starts.

    akshare decodes its trading calendar with py_mini_racer. The first V8
    context initializes a process-global address pool, and two threads doing
    that at the same time abort the process (a fatal native assert, not a
    catchable exception). Creating one context up front makes later
    concurrent creations safe.
    """
    try:
        import py_mini_racer

        py_mini_racer.MiniRacer().eval("1+1")
    except Exception as e:  # not installed, or no JS engine: nothing to warm
        logger.debug(f"JS engine prewarm skipped: {e}")


def scan_stocks(
    codes: List[str],
    fast_mode: bool = True,
    min_confidence: float = 0.0,
    direction: Optional[str] = None,
    slow: bool = False,
    jobs: int = 1,
) -> List[Dict]:
    """Run prediction on each stock and collect results.

    Args:
        codes: List of stock codes to scan
        fast_mode: Use fast mode (skip training, use cached models)
        min_confidence: Minimum confidence threshold
        direction: Filter by direction ('up', 'down', or None for all)
        slow: Re-train models (--slow). Previously skip_training was always
            True, so --slow never actually retrained.
        jobs: Scan this many stocks concurrently (1 = serial).

    Returns:
        List of scan result dicts sorted by confidence descending
    """
    from concurrent.futures import ThreadPoolExecutor

    from scripts.predict import run_prediction

    total = len(codes)

    def one(i_code):
        i, code = i_code
        name = STOCK_NAMES.get(code, code)
        logger.info(f"Scanning [{i}/{total}] {code} {name}")

        try:
            pred = run_prediction(
                code=code,
                fast_mode=fast_mode,
                skip_training=not slow,
                skip_eval=True,
                skip_realtime=True,
            )

            if "error" in pred:
                logger.warning(f"  {code}: {pred['error']}")
                return None

            confidence = pred.get("confidence", 0)
            pred_direction = pred.get("direction", "NEUTRAL")

            if confidence < min_confidence:
                return None

            if direction and pred_direction.upper() != direction.upper():
                return None

            result = {
                "stock_code": code,
                "stock_name": name,
                "market": pred.get("market", ""),
                "direction": pred_direction,
                "confidence": confidence,
                "ma50_strength": pred.get("ma50_strength", confidence),
                "confidence_basis": pred.get("confidence_basis"),
                "current_price": pred.get("current_price", 0),
                "prediction_date": pred.get("prediction_date", ""),
                "target_date": pred.get("target_date", ""),
                "ml_prob_up": pred.get("ml_prob_up"),
                "technical_signal": pred.get("technical_signal", "NEUTRAL"),
                "momentum_signal": pred.get("momentum_signal", "NEUTRAL"),
                "bullish_factors": pred.get("bullish_factors", []),
                "bearish_factors": pred.get("bearish_factors", []),
                "bullish_details": pred.get("bullish_details", []),
                "bearish_details": pred.get("bearish_details", []),
                "trend_ma50": pred.get("trend_ma50", ""),
                "trend_gap": pred.get("trend_gap"),
                "momentum_20d": pred.get("momentum_20d"),
                "technical_groups": pred.get("technical_groups", []),
                "risk_flags": pred.get("risk_flags", []),
                "atr_pct": pred.get("atr_pct"),
                "risk_data_basis": pred.get("risk_data_basis", "completed_bars"),
                "technical_confidence_basis": pred.get("technical_confidence_basis"),
                # which rule actually produced the direction (A-shares pick one
                # per stock; HK/US fall back to price vs MA50) so the page can say so
                "strategy_rule": pred.get("strategy_rule"),
                "rule_status": pred.get("rule_status"),
            }
            if os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY") \
                    and result["prediction_date"]:
                try:
                    from src.data_providers.supabase_store import upsert_rows
                    upsert_rows("predictions", [{
                        "date": result["prediction_date"], "code": code,
                        "direction": pred_direction, "confidence": confidence,
                        "rule": pred.get("strategy_rule") or pred.get("trend_ma50"),
                        "rule_hit_rate": pred.get("rule_hit_rate"),
                    }])
                except Exception as e:
                    logger.debug(f"supabase prediction upsert failed: {e}")
            return result

        except Exception as e:
            logger.warning(f"  {code} failed: {e}")
            return None

    pairs = list(enumerate(codes, 1))
    if jobs > 1:
        _prewarm_js_engine()
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            collected = list(pool.map(one, pairs))
    else:
        collected = [one(pair) for pair in pairs]
    results = [r for r in collected if r]
    results.sort(key=lambda x: x["confidence"], reverse=True)
    return results


def format_scan_report(results: List[Dict], scan_date: str = "") -> str:
    """Format scan results as a readable report."""
    if not results:
        return f"扫描日期: {scan_date}\n未发现符合条件的股票"

    lines = [
        f"扫描日期: {scan_date or date.today().isoformat()}",
        f"扫描结果: {len(results)} 只股票符合条件",
        "",
        "=" * 90,
        f"{'#':>3}  {'代码':<13} {'名称':<12} {'方向':<6} {'置信度':>7} {'价格':>9}  {'技术':<6} {'动量':<6}",
        "-" * 90,
    ]

    for i, r in enumerate(results, 1):
        direction = r["direction"]
        arrow = {"UP": "↑", "DOWN": "↓", "NEUTRAL": "→"}.get(direction, "?")
        lines.append(
            f"{i:3d}  {r['stock_code']:<13} {r['stock_name']:<10} "
            f" {arrow} {direction:<4} {r['confidence']:>6.1%} "
            f"{r['current_price']:>9.2f}  "
            f"{r.get('technical_signal', '?'):<6} "
            f"{r.get('momentum_signal', '?'):<6}"
        )

    lines.append("=" * 90)

    up_count = sum(1 for r in results if r["direction"] == "UP")
    down_count = sum(1 for r in results if r["direction"] == "DOWN")
    neutral_count = len(results) - up_count - down_count
    lines.append(f"\n汇总: ↑看多 {up_count}  ↓看空 {down_count}  →中性 {neutral_count}")

    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(
        description="股票扫描器 - 扫描 watchlist 中的股票信号",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/scan.py                         # 默认扫描全部 (fast_mode)
  python scripts/scan.py --zone cn               # 只扫描 A 股
  python scripts/scan.py --direction up           # 只看看多信号
  python scripts/scan.py --min-confidence 0.70   # 最低置信度 70%
  python scripts/scan.py --top 10                # 只显示前 10 只
  python scripts/scan.py --output json           # JSON 格式输出
        """,
    )
    parser.add_argument("--zone", type=str, choices=["cn", "hk", "us"], help="只扫描指定市场")
    parser.add_argument("--direction", type=str, choices=["up", "down"], help="只看指定方向信号")
    parser.add_argument("--min-confidence", type=float, default=0.0,
                        help="最低趋势强度阈值（默认 0=不过滤；趋势强度是价格偏离 MA50 的幅度，"
                             "不是上涨概率，按它过滤不会提高命中率）")
    parser.add_argument("--top", type=int, default=20, help="最多显示几只股票 (默认: 20)")
    parser.add_argument("--output", choices=["text", "json"], default="text", help="输出格式 (默认: text)")
    parser.add_argument("--watchlist", type=str, default=DEFAULT_WATCHLIST, help="Watchlist 文件路径")
    parser.add_argument("--slow", action="store_true", help="慢速模式 (重新训练模型)")
    parser.add_argument("--jobs", type=int, default=1,
                        help="并发扫描的股票数 (默认 1=串行；每日 CI 用 4 可显著缩短耗时)")
    parser.add_argument("--notify", action="store_true", help="发送通知")
    parser.add_argument("--verbose", action="store_true", help="详细输出")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # JSON mode: keep stdout pure JSON (banners go to stderr) so callers
    # can redirect stdout straight into a file.
    def info(*a, **k):
        if args.output == "json":
            k.setdefault("file", sys.stderr)
        print(*a, **k)

    codes = load_watchlist(args.watchlist)
    if not codes:
        print("Error: No stock codes found in watchlist")
        sys.exit(1)

    if args.zone:
        codes = filter_by_zone(codes, args.zone)
        info(f"\n  Zone filter: {args.zone} -> {len(codes)} stocks")

    info()
    info("=" * 60)
    info(f"  STOCK SCANNER - {date.today().isoformat()}")
    info(f"  Scanning {len(codes)} stocks...")
    info("=" * 60)

    # JSON mode: library prints (e.g. baostock "login success!") must not
    # pollute stdout, or the redirected JSON file becomes unparseable.
    if args.output == "json":
        import contextlib
        import io as _io

        stray = _io.StringIO()
        with contextlib.redirect_stdout(stray):
            results = scan_stocks(
                codes=codes,
                fast_mode=not args.slow,
                min_confidence=args.min_confidence,
                direction=args.direction,
                slow=args.slow,
                jobs=args.jobs,
            )
        if stray.getvalue():
            print(stray.getvalue(), file=sys.stderr, end="")
    else:
        results = scan_stocks(
            codes=codes,
            fast_mode=not args.slow,
            min_confidence=args.min_confidence,
            direction=args.direction,
            slow=args.slow,
            jobs=args.jobs,
        )

    results = results[:args.top]

    # Persist the full daily scan so a later failed run can fall back to it.
    # Empty results never overwrite a good snapshot; zone-filtered scans are
    # subsets and must not replace the full-watchlist artifact either.
    if results and not args.zone and os.environ.get("SUPABASE_URL") \
            and os.environ.get("SUPABASE_KEY"):
        try:
            from src.data_providers.supabase_store import save_snapshot
            save_snapshot("signals", results)
        except Exception as e:
            print(f"warning: signals snapshot failed: {type(e).__name__}: {e}",
                  file=sys.stderr)

    if args.output == "json":
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        report = format_scan_report(results)
        print(report)

    if args.notify and results:
        notifier = Notifier(console=True, file=True)
        notifier.send_scan_result(
            scan_type=f"{'_' + args.zone if args.zone else ''} scan",
            results=results,
            limit=args.top,
        )

    return results


if __name__ == "__main__":
    main()

