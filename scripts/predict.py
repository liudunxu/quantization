#!/usr/bin/env python
"""
股票下个交易日涨跌预测脚本

预测股票下个交易日的涨跌方向，输出概率和置信度。
结合ML模型、技术分析和动量分析进行综合预测。

Usage:
    python scripts/predict.py --stock 000001.SZ
    python scripts/predict.py --stock 0700.HK --train-days 365
    python scripts/predict.py --stock AAPL --threshold 0.01
    python scripts/predict.py --stock 000001.SZ --output json
    python scripts/predict.py --stock 000001.SZ --output csv
    python scripts/predict.py --list cn
    python scripts/predict.py --batch "000001.SZ,0700.HK,AAPL"
    python scripts/predict.py --serve                    # Start HTTP API server
    python scripts/predict.py --serve --host 0.0.0.0 --port 8000
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_providers.fetch_stock_data import reference_date
from src.display import PredictionFormatter
from src.features.index_features import extract_index_features, get_index_name
from src.pipelines import DataPipeline, ModelPipeline
from src.predictors import EnsemblePredictor
from src.utils import (
    StockInfo,
    StockInfoResolver,
    get_cache,
    get_config,
    get_important_dates_manager,
)
from src.utils.stock_info import STOCK_NAMES, ZONE_SUFFIX
from src.utils.trading_calendar import shift_trading_days

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


class PredictionService:
    """Centralized prediction service with caching and pipeline reuse.

    Consolidates module-level caches into a single thread-safe service.
    Reuses DataPipeline/ModelPipeline instances across requests.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._config = None
        self._cache = None
        self._dates_manager = None
        self._data_pipeline = None
        self._model_pipeline = None
        self._stock_info_cache: Dict[str, StockInfo] = {}
        self._pred_cache: Dict[str, tuple] = {}
        # Signals and models must not outlive one trading day: a 14-day TTL
        # served two-week-old predictions as today's.
        self._pred_ttl = 24 * 3600
        self._model_cache: Dict[str, Any] = {}
        self._model_timestamp: Dict[str, float] = {}
        self._model_ttl = 24 * 3600

    @property
    def config(self):
        if self._config is None:
            with self._lock:
                if self._config is None:
                    self._config = get_config()
        return self._config

    @property
    def cache(self):
        if self._cache is None:
            with self._lock:
                if self._cache is None:
                    self._cache = get_cache(self.config.get("data.cache_dir", "cache"))
        return self._cache

    @property
    def dates_manager(self):
        if self._dates_manager is None:
            with self._lock:
                if self._dates_manager is None:
                    self._dates_manager = get_important_dates_manager()
        return self._dates_manager

    @property
    def data_pipeline(self):
        if self._data_pipeline is None:
            with self._lock:
                if self._data_pipeline is None:
                    self._data_pipeline = DataPipeline(self.cache, self.config)
        return self._data_pipeline

    @property
    def model_pipeline(self):
        if self._model_pipeline is None:
            with self._lock:
                if self._model_pipeline is None:
                    self._model_pipeline = ModelPipeline(self.config)
        return self._model_pipeline

    def resolve_stock(self, code: str) -> StockInfo:
        if code not in self._stock_info_cache:
            with self._lock:
                if code not in self._stock_info_cache:
                    self._stock_info_cache[code] = StockInfoResolver.resolve(code)
        return self._stock_info_cache[code]

    def get_cached_prediction(self, code: str, params_key: Optional[str] = None) -> Optional[dict]:
        """params_key=None returns any cached prediction for the code;
        otherwise the entry must have been computed with the same params."""
        if code in self._pred_cache:
            result, ts, key = self._pred_cache[code]
            if time.time() - ts < self._pred_ttl:
                if params_key is None or key == params_key:
                    return result
            else:
                del self._pred_cache[code]
        return None

    def cache_prediction(self, code: str, result: dict, params_key: str = ""):
        self._pred_cache[code] = (result, time.time(), params_key)
        # Unbounded growth on a long-lived instance: evict the oldest entries.
        while len(self._pred_cache) > 512:
            self._pred_cache.pop(next(iter(self._pred_cache)))

    def get_cached_model(self, code: str, horizon: int = 5):
        key = f"{code}|{horizon}d"
        now = time.time()
        if key in self._model_cache:
            if now - self._model_timestamp.get(key, 0) < self._model_ttl:
                return self._model_cache[key]
            del self._model_cache[key]
            self._model_timestamp.pop(key, None)
        return None

    def cache_model(self, code: str, model, horizon: int = 5):
        key = f"{code}|{horizon}d"
        self._model_cache[key] = model
        self._model_timestamp[key] = time.time()

    def _get_model_dir(self) -> Path:
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)
        return model_dir

    def load_disk_model(self, code: str, horizon: int = 5):
        model_path = self._get_model_dir() / f"{code.replace('.', '_')}_{horizon}d_model.pkl"
        if not model_path.exists():
            return None
        if time.time() - model_path.stat().st_mtime > self._model_ttl:
            logger.info(f"Disk model for {code} is older than 24h, ignoring")
            return None
        try:
            import pickle
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            logger.info(f"Loaded disk model for {code}")
            return model
        except Exception as e:
            logger.warning(f"Failed to load disk model for {code}: {e}")
            return None

    def save_disk_model(self, code: str, model, horizon: int = 5) -> bool:
        model_path = self._get_model_dir() / f"{code.replace('.', '_')}_{horizon}d_model.pkl"
        try:
            import pickle
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
            logger.info(f"Saved disk model for {code}")
            return True
        except Exception as e:
            logger.warning(f"Failed to save disk model for {code}: {e}")
            return False

    def load_disk_metrics(self, code: str, horizon: int = 5) -> Optional[dict]:
        metrics_path = self._get_model_dir() / f"{code.replace('.', '_')}_{horizon}d_metrics.json"
        if not metrics_path.exists():
            return None
        try:
            with open(metrics_path, "r") as f:
                return json.load(f)
        except Exception:
            return None

    def save_disk_metrics(self, code: str, metrics: dict, horizon: int = 5) -> bool:
        metrics_path = self._get_model_dir() / f"{code.replace('.', '_')}_{horizon}d_metrics.json"
        try:
            with open(metrics_path, "w") as f:
                json.dump(metrics, f)
            return True
        except Exception as e:
            logger.warning(f"Failed to save metrics for {code}: {e}")
            return False

    def resolve_strategy(self, code: str):
        try:
            from scripts.prediction_strategies import get_strategy_for_stock
            return get_strategy_for_stock(code)
        except Exception as e:
            logger.debug(f"Could not load strategy: {e}")
            return None

    def warmup(self):
        logger.info("Warming up PredictionService...")
        try:
            _ = self.config
            _ = self.cache
            _ = self.data_pipeline
            _ = self.model_pipeline
            logger.info("Warmup complete")
        except Exception as e:
            logger.warning(f"Warmup failed (non-fatal): {e}")


_service = PredictionService()


def _apply_strategy(args, stock_strategy, code: str, market: str):
    if stock_strategy is None:
        return args

    defaults = {
        "threshold": (None, stock_strategy.threshold),
        "ml_weight": (0.35, stock_strategy.ml_weight),
        "technical_weight": (0.25, stock_strategy.technical_weight),
        "momentum_weight": (0.15, stock_strategy.momentum_weight),
    }
    for attr, (default_val, strategy_val) in defaults.items():
        if getattr(args, attr, default_val) == default_val:
            setattr(args, attr, strategy_val)

    if not getattr(args, "exclude_dates", False) and stock_strategy.exclude_dates:
        args.exclude_dates = True

    return args


def _expected_latest_bar(code: str) -> pd.Timestamp:
    """Latest completed bar: CN/HK close-aware, US previous weekday."""
    if code.endswith((".SZ", ".SH", ".HK")):
        return pd.Timestamp(reference_date(code))
    d = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    return d


def _cache_is_current(result: dict, code: str) -> bool:
    """A cached prediction is stale as soon as a newer bar should exist.

    The 24h TTL alone served yesterday's prediction after today's close.
    """
    pd_ = (result or {}).get("prediction_date")
    if not pd_:
        return False
    try:
        return pd.Timestamp(pd_) >= _expected_latest_bar(code)
    except Exception:
        return False


def run_prediction(
    code: str,
    is_index: bool = False,
    train_days: int = 365,
    threshold: Optional[float] = None,
    refresh: bool = False,
    multi_model: bool = True,
    ml_weight: float = 0.35,
    technical_weight: float = 0.25,
    momentum_weight: float = 0.15,
    exclude_dates: bool = False,
    exclude_threshold: float = 2.0,
    fast_mode: bool = False,
    skip_training: bool = False,
    skip_eval: bool = False,
    skip_realtime: bool = False,
    skip_params: bool = False,
) -> dict:
    """Run prediction and return result as dict.

    Args:
        code: Stock or index code
        is_index: Whether code is an index
        train_days: Training days
        threshold: Up/down threshold
        refresh: Force refresh data cache
        multi_model: Use multi-model ensemble
        ml_weight: ML model weight
        technical_weight: Technical analysis weight
        momentum_weight: Momentum analysis weight
        exclude_dates: Exclude extreme volatility dates
        exclude_threshold: Extreme volatility detection threshold
        fast_mode: Fast mode (skip training, eval, realtime, use cache)
        skip_training: Skip model training (use cached model)
        skip_eval: Skip model evaluation
        skip_realtime: Skip realtime price (use last close)
        skip_params: Skip optimized params lookup

    Returns:
        Prediction result dict
    """
    # Cache key includes the params that change the result (captured before
    # per-stock strategy overrides below). The horizon is global (config).
    _horizon = _service.config.get_section("model").get("training", {}).get("forward_days", 5)
    pred_params_key = f"{threshold}|{fast_mode}|{_horizon}|{train_days}"
    if (fast_mode or skip_training) and not refresh:
        cached = _service.get_cached_prediction(code, params_key=pred_params_key)
        if cached is not None and _cache_is_current(cached, code):
            logger.info(f"Returning cached prediction for {code}")
            return {**cached, "from_cache": True}

    # No window clamp: a 90-day window cannot satisfy the per-stock rule's
    # >=100-sample requirement, so fast mode silently fell back to MA50 and
    # disagreed with the daily page for the same stock.

    market = "a_share"
    if not is_index:
        try:
            stock_info = _service.resolve_stock(code)
            # Canonical market key (a_share / hk / us). The old
            # .replace("_share", "") turned "a_share" into "a", so the
            # per-stock rule branch and the extreme-date vocabulary never
            # matched and A-shares silently fell back to plain MA50.
            market = {"a_share": "a_share", "hk_share": "hk",
                      "us_share": "us"}.get(stock_info.market, stock_info.market)
        except ValueError as e:
            return {"error": str(e)}

    # Canonical label config (config model.training).
    # Per-stock strategies may override the threshold; the horizon is global.
    training_cfg = _service.config.get_section("model").get("training", {})
    forward_days = int(training_cfg.get("forward_days", 5))

    stock_strategy = None
    if not is_index and not skip_params:
        stock_strategy = _service.resolve_strategy(code)
        if stock_strategy:
            if threshold is None:
                threshold = stock_strategy.threshold
            if ml_weight == 0.35:
                ml_weight = stock_strategy.ml_weight
            if technical_weight == 0.25:
                technical_weight = stock_strategy.technical_weight
            if momentum_weight == 0.15:
                momentum_weight = stock_strategy.momentum_weight
            if not exclude_dates and stock_strategy.exclude_dates:
                exclude_dates = True

    if threshold is None:
        threshold = float(training_cfg.get("threshold", 0.01))

    if is_index:
        total_days = train_days + 30
        df = extract_index_features(code, days=total_days)
        if df.empty or len(df) < 50:
            return {"error": f"Insufficient index data for {code} (need >=50 bars)"}
    else:
        df = _service.data_pipeline.fetch_features(code, train_days + 30, refresh)
        if df.empty or len(df) < 50:
            return {"error": f"Insufficient data for {code} (need >=50 bars)"}

    excluded_dates = []
    if exclude_dates:
        start_date = df["date"].min().strftime("%Y-%m-%d") if "date" in df.columns else None
        end_date = df["date"].max().strftime("%Y-%m-%d") if "date" in df.columns else None

        excluded_dates = _service.dates_manager.get_or_detect_dates(
            df=df, market=market, start_date=start_date, end_date=end_date,
            auto_detect=True, threshold_std=exclude_threshold,
        )

        if excluded_dates:
            # Extreme-date filtering existed to clean ML training rows. There is
            # no training any more, and dropping rows from the inference frame
            # can silently move the prediction onto an older bar — prediction_date
            # would then point at yesterday while the page claims "latest close".
            logger.info(
                f"{code}: {len(excluded_dates)} extreme dates detected; not applied "
                "to the inference frame (no training, and dropping the latest bar "
                "would mislabel prediction_date)"
            )

    if is_index:
        train_df = df.iloc[:-30]
        eval_df = df.iloc[-30:]
    else:
        train_df, eval_df = _service.data_pipeline.split_train_eval(
            df, backtest_days=30, purge_days=forward_days
        )

    # ML removed from the direction path: no training, no cached model.
    model = None

    if skip_eval or fast_mode or model is None:
        # ML is gone, so there is nothing to evaluate. Do NOT fall back to
        # metrics files on disk: they were written before the model was removed
        # (one still reports accuracy 0.34) and were being served as
        # "模型准确率" with no TTL check.
        eval_metrics = {
            "accuracy": None, "precision_up": None, "recall_up": None, "f1_up": None,
            "precision_down": None, "recall_down": None, "f1_down": None,
        }
    else:
        eval_metrics = _service.model_pipeline.evaluate_metrics(
            model, eval_df, threshold=threshold, forward_days=forward_days
        )
        _service.save_disk_metrics(code, eval_metrics, forward_days)

    accuracy = eval_metrics["accuracy"]

    if is_index:
        current_price = df["close"].iloc[-1]
    else:
        if skip_realtime or fast_mode:
            current_price = df["close"].iloc[-1]
        else:
            current_price = _service.data_pipeline.get_realtime_price(code)
            if current_price is None:
                current_price = df["close"].iloc[-1]

    ensemble_predictor = EnsemblePredictor({
        "ml_weight": ml_weight,
        "technical_weight": technical_weight,
        "momentum_weight": momentum_weight,
        "model_accuracy": accuracy,
    })

    prediction = (ensemble_predictor.predict(model, df, current_price, fast_mode=fast_mode)
                  if model is not None else {})
    # current_price (and support/resistance) used to be emitted only by
    # EnsemblePredictor, which is never called now that model is None — every
    # page showed 0.00 / "-". Write it here.
    prediction["current_price"] = current_price
    # Technical factors are independent of the ML model and must still be emitted
    # even though the model itself is removed. Always run the full check set so
    # the interactive app and the daily page show the same factors.
    try:
        from src.predictors.technical_signals import TechnicalSignalGenerator
        tech = TechnicalSignalGenerator().analyze(df, fast_mode=False)
        for k in ("bullish_factors", "bearish_factors",
                  "bullish_details", "bearish_details"):
            prediction[k] = tech.get(k, [])
        prediction["technical_direction"] = tech.get("direction", "NEUTRAL")
        prediction["technical_confidence"] = tech.get("confidence", 0.0)
        prediction["technical_signal"] = tech.get("direction", "NEUTRAL")
    except Exception as e:
        logger.warning(f"technical analysis failed for {code}: {e}")

    prediction["stock_code"] = code
    prediction["market"] = market
    prediction["stock_name"] = STOCK_NAMES.get(code, code)
    if is_index:
        prediction["index_name"] = get_index_name(code)

    if "date" in df.columns and not df.empty:
        last_date = pd.to_datetime(df["date"].max())
        prediction["prediction_date"] = last_date.strftime("%Y-%m-%d")
        prediction["horizon_days"] = forward_days
        # Target = end of the prediction window (forward_days trading days),
        # NOT just the next day — the model predicts the cumulative move over
        # forward_days, so showing +1 day was misleading.
        target = shift_trading_days(last_date, forward_days)
        prediction["target_date"] = target.strftime("%Y-%m-%d")
    else:
        now = pd.Timestamp.now()
        prediction["prediction_date"] = now.strftime("%Y-%m-%d")
        prediction["horizon_days"] = forward_days
        prediction["target_date"] = shift_trading_days(now, forward_days).strftime("%Y-%m-%d")

    prediction["model_accuracy"] = accuracy
    prediction["precision_up"] = eval_metrics["precision_up"]
    prediction["recall_up"] = eval_metrics["recall_up"]
    prediction["f1_up"] = eval_metrics["f1_up"]
    prediction["precision_down"] = eval_metrics["precision_down"]
    prediction["recall_down"] = eval_metrics["recall_down"]
    prediction["f1_down"] = eval_metrics["f1_down"]

    # Validated trend signal: for single-stock DIRECTION, price vs its own
    # MA50 over a ~20d horizon beats the ML model (dir acc 0.59 vs 0.51).
    # Shown alongside ML so the user sees the more reliable signal.
    try:
        close = df["close"]
        ma50 = close.rolling(50).mean()
        if len(close) >= 50 and not pd.isna(ma50.iloc[-1]) and ma50.iloc[-1] > 0:
            gap = float(close.iloc[-1] / ma50.iloc[-1] - 1)
            prediction["trend_ma50"] = "up" if gap > 0 else "down"
            prediction["trend_gap"] = gap
        if len(close) >= 21:
            m20 = float(close.iloc[-1] / close.iloc[-21] - 1)
            prediction["momentum_20d"] = m20
            prediction["momentum_20d_dir"] = "up" if m20 > 0 else "down"
            prediction["momentum_signal"] = "UP" if m20 > 0 else "DOWN"
    except Exception as e:
        logger.warning(f"trend signal failed for {code}: {e}")

    # Measured: CatBoost direction ~50%, price vs MA50 ~52%. ML removed entirely;
    # direction = trend only; confidence is a trend-strength score, NOT a probability.
    trend = prediction.get("trend_ma50")
    gap = prediction.get("trend_gap")
    if market == "a_share":
        # measured: per-stock rule selection beats a uniform MA50 call by ~1-1.5pp
        # out of sample in both halves. HK stays on the MA50 baseline (unstable).
        from src.predictors.per_stock_strategy import select_rule
        rule, direction, rule_hit = select_rule(df)
        prediction["rule_hit_rate"] = rule_hit
        if rule:
            prediction["direction"] = ("UP" if direction > 0 else
                                       "DOWN" if direction < 0 else "NEUTRAL")
            prediction["strategy_rule"] = rule
            prediction["rule_status"] = "selected" if direction else "abstain"
        elif trend in ("up", "down"):
            prediction["direction"] = "UP" if trend == "up" else "DOWN"
            prediction["rule_status"] = "fallback_ma50"
    elif trend in ("up", "down"):
        prediction["direction"] = "UP" if trend == "up" else "DOWN"
    # NOT a probability: how far the price sits from its own MA50, capped.
    prediction["confidence"] = min(0.5 + abs(gap or 0.0), 0.75)
    prediction["ma50_strength"] = prediction["confidence"]
    prediction["confidence_basis"] = "ma50_gap"
    prediction["computed_at"] = datetime.now(timezone(timedelta(hours=8))).strftime(
        "%Y-%m-%d %H:%M")
    prediction["from_cache"] = False
    # ML removed: explicit nulls prevent placeholders being read as measurements.
    prediction["ml_removed"] = True
    prediction["ml_action"] = "HOLD"
    prediction["ml_confidence"] = None
    for k in ("ml_up_prob", "ml_down_prob", "ml_hold_prob"):
        prediction[k] = None

    clean_data = {}
    for key, value in prediction.items():
        if isinstance(value, (list, dict)):
            clean_data[key] = value
        elif hasattr(value, "item"):
            clean_data[key] = value.item()
        elif hasattr(value, "tolist"):
            clean_data[key] = value.tolist()
        else:
            clean_data[key] = value

    if fast_mode or skip_training:
        _service.cache_prediction(code, clean_data, params_key=pred_params_key)

    return clean_data


def run_batch_prediction(codes: List[str], **kwargs) -> List[dict]:
    """Run prediction for multiple stocks concurrently (order preserved).

    Serial execution inside one worker made a 4-stock batch take 4x a single
    prediction and routinely hit the endpoint timeout.
    """
    clean = [c.strip() for c in codes if c.strip()]
    if not clean:
        return []

    def one(code: str) -> dict:
        try:
            return run_prediction(code=code, **kwargs)
        except Exception as e:
            return {"error": f"Prediction failed for {code}: {str(e)}", "stock_code": code}

    workers = min(len(clean), 4)
    if workers <= 1:
        return [one(c) for c in clean]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, clean))


def parse_args():
    parser = argparse.ArgumentParser(
        description="股票下个交易日涨跌预测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/predict.py --stock 000001.SZ
  python scripts/predict.py --stock 0700.HK --train-days 365
  python scripts/predict.py --stock AAPL --output json
  python scripts/predict.py --list cn
  python scripts/predict.py --batch "000001.SZ,0700.HK,AAPL"
  python scripts/predict.py --serve
        """,
    )
    parser.add_argument("--stock", type=str, help="股票代码 (如 000001.SZ, 0700.HK, AAPL)")
    parser.add_argument("--index", type=str, help="A股指数代码")
    parser.add_argument("--train-days", type=int, default=365, help="训练天数 (默认: 365)")
    parser.add_argument("--threshold", type=float, default=None, help="涨跌阈值 (默认读 config model.training)")
    parser.add_argument("--output", choices=["text", "json", "csv"], default="text", help="输出格式 (默认: text)")
    parser.add_argument("--refresh", action="store_true", help="强制刷新数据缓存")
    parser.add_argument("--verbose", action="store_true", help="详细输出")
    # The knobs below are kept for CLI compatibility only: ML was removed from
    # the direction path, so they no longer change the result.
    parser.add_argument("--multi-model", action="store_true", default=True, help="[已废弃] 不再影响结果")
    parser.add_argument("--single-model", action="store_true", help="[已废弃] 不再影响结果")
    parser.add_argument("--ml-weight", type=float, default=0.35, help="[已废弃] 不再影响结果")
    parser.add_argument("--technical-weight", type=float, default=0.25, help="[已废弃] 不再影响结果")
    parser.add_argument("--momentum-weight", type=float, default=0.15, help="[已废弃] 不再影响结果")
    parser.add_argument("--min-confidence", type=float, default=0.0,
                        help="[已废弃] 未使用；如需过滤请用 scan.py --min-confidence")
    parser.add_argument("--exclude-dates", action="store_true", help="排除极端波动日期")
    parser.add_argument("--exclude-threshold", type=float, default=2.0, help="极端波动检测阈值(标准差倍数)")
    parser.add_argument("--list", type=str, choices=["cn", "hk", "us"], help="列出指定区域的股票列表")
    parser.add_argument("--batch", type=str, help="批量预测，逗号分隔股票代码 (如 '000001.SZ,0700.HK')")
    parser.add_argument("--serve", action="store_true", help="启动 HTTP API 服务 (FastAPI)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="HTTP 服务监听地址")
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("PORT", "8000")),
        help="HTTP 服务监听端口 (默认读 PORT 环境变量，兼容 Render/HF Spaces)",
    )
    return parser.parse_args()


def print_stock_list(zone: str):
    suffixes = ZONE_SUFFIX[zone]
    stocks = []
    for code, name in STOCK_NAMES.items():
        if zone == "us":
            if "." not in code:
                stocks.append((code, name))
        else:
            if any(code.endswith(s) for s in suffixes):
                stocks.append((code, name))
    print(f"\n  {zone.upper()} Stocks ({len(stocks)}):")
    print("  " + "-" * 50)
    for code, name in sorted(stocks, key=lambda x: x[0]):
        print(f"  {code:<15} {name}")
    print()


def main():
    args = parse_args()

    if args.list:
        print_stock_list(args.list)
        return

    if not args.stock and not args.index and not args.batch:
        print("  Error: Please specify --stock, --index, --batch, or --list")
        return

    Path("logs").mkdir(exist_ok=True)

    if args.batch:
        codes = [c.strip() for c in args.batch.split(",") if c.strip()]
        if not codes:
            print("  Error: No valid stock codes in batch")
            return
        print("=" * 60)
        print("  BATCH PREDICTION")
        print("=" * 60)
        results = run_batch_prediction(
            codes=codes,
            train_days=args.train_days,
            threshold=args.threshold,
            refresh=args.refresh,
            multi_model=args.multi_model and not args.single_model,
            ml_weight=args.ml_weight,
            technical_weight=args.technical_weight,
            momentum_weight=args.momentum_weight,
            exclude_dates=args.exclude_dates,
            exclude_threshold=args.exclude_threshold,
        )
        formatter = PredictionFormatter()
        for result in results:
            output = formatter.format(result, args.output)
            print("\n" + output)
        print("\n" + "=" * 60)
        return

    if args.stock and args.index:
        print("  Error: Please specify only one of --stock or --index")
        return

    is_index = args.index is not None
    code = args.index if is_index else args.stock

    print("=" * 60)
    print("  STOCK PREDICTION SYSTEM (Enhanced)")
    print("=" * 60)

    if is_index:
        print(f"  Index Code   : {code}")
        print(f"  Index Name   : {get_index_name(code)}")
        market = "a_share"
    else:
        try:
            stock_info = StockInfoResolver.resolve(code)
            market = stock_info.market.replace("_share", "")
            name = STOCK_NAMES.get(code, code)
            print(f"  Stock Code : {code}")
            print(f"  Stock Name : {name}")
            print(f"  Market     : {market}")
        except ValueError as e:
            print(f"  Error: {e}")
            return

    stock_strategy = _service.resolve_strategy(code)
    if stock_strategy and not is_index:
        print(f"\n  Strategy: {stock_strategy.name}")
        print(f"  Description: {stock_strategy.description}")
        args = _apply_strategy(args, stock_strategy, code, market)

    use_multi_model = args.multi_model and not args.single_model

    print("\n  Fetching data...")
    result = run_prediction(
        code=code,
        is_index=is_index,
        train_days=args.train_days,
        threshold=args.threshold,
        refresh=args.refresh,
        multi_model=use_multi_model,
        ml_weight=args.ml_weight,
        technical_weight=args.technical_weight,
        momentum_weight=args.momentum_weight,
        exclude_dates=args.exclude_dates,
        exclude_threshold=args.exclude_threshold,
    )

    if "error" in result:
        print(f"  Error: {result['error']}")
        return

    formatter = PredictionFormatter()
    output = formatter.format(result, args.output)
    print("\n" + output)

    if args.verbose:
        print("\n  === Verbose Info ===")
        print(f"  Threshold: {args.threshold}")
        print(f"  Train days: {args.train_days}")
        print(f"  Data range: {result.get('prediction_date', 'N/A')}")
        print(f"  ML weight: {args.ml_weight}")
        print(f"  Technical weight: {args.technical_weight}")
        print(f"  Momentum weight: {args.momentum_weight}")
        if is_index:
            print(f"  Index: {code} ({get_index_name(code)})")

    print("\n" + "=" * 60)
    print("  PREDICTION COMPLETE")
    print("=" * 60)


_executor = ThreadPoolExecutor(max_workers=8)
# The regime basket fetch is slow and was sharing the prediction pool, so the
# startup pre-warm could occupy a worker for the whole first minute.
_regime_executor = ThreadPoolExecutor(max_workers=2)
_regime_cache = {"data": None, "ts": 0.0, "future": None}  # market regime cached 1h


def _regime_worker():
    # cache inside the worker so a timed-out/disconnected request still populates it
    from scripts.market_regime import compute_market_regime

    data = compute_market_regime()
    _regime_cache["data"] = data
    _regime_cache["ts"] = time.time()
    return data


# --- Daily-report watchdog -------------------------------------------------
# GitHub's `schedule` trigger is unreliable (it silently skipped every run for
# days). This app already runs 24/7, so it doubles as a backup: on weekday
# mornings, if today's report is missing, dispatch the workflow via the API.
# Inert unless GITHUB_TOKEN (fine-grained PAT, Actions:write) is set.
_REPORT_URL = "https://liudunxu.github.io/quantization/"
_DISPATCH_URL = (
    "https://api.github.com/repos/liudunxu/quantization/"
    "actions/workflows/daily-signals.yml/dispatches"
)
_CST = timezone(timedelta(hours=8))


def _next_watchdog_run(now):
    """Next weekday 06:40 Beijing time strictly after `now` (a CST datetime)."""
    target = now.replace(hour=6, minute=40, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    while target.weekday() >= 5:  # skip Sat/Sun
        target += timedelta(days=1)
    return target


def _report_is_fresh(today):
    import urllib.request

    url = _REPORT_URL + "?nocache=" + str(int(time.time()))
    html = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", "ignore")
    return ("生成时间：" + today) in html


def _dispatch_daily_signals(token):
    import urllib.request

    req = urllib.request.Request(
        _DISPATCH_URL,
        data=json.dumps({"ref": "main"}).encode(),
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "User-Agent": "daily-report-watchdog",
        },
        method="POST",
    )
    urllib.request.urlopen(req, timeout=30)


def _report_watchdog():
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        logger.info("[watchdog] GITHUB_TOKEN not set; daily-report backup disabled")
        return
    logger.info("[watchdog] daily-report backup armed (weekday 06:40 CST)")
    while True:
        target = _next_watchdog_run(datetime.now(_CST))
        time.sleep(max(0.0, (target - datetime.now(_CST)).total_seconds()))
        try:
            today = datetime.now(_CST).strftime("%Y-%m-%d")
            if _report_is_fresh(today):
                logger.info("[watchdog] report already fresh; nothing to do")
                continue
            _dispatch_daily_signals(token)
            logger.info("[watchdog] report stale -> dispatched daily-signals")
        except Exception as e:
            logger.warning(f"[watchdog] {e}")


def start_server(host: str = "127.0.0.1", port: int = 8000):
    try:
        import uvicorn
        from fastapi import FastAPI, HTTPException, Query
        from fastapi.middleware.cors import CORSMiddleware
    except ImportError:
        print("Error: fastapi and uvicorn are required. Install with: pip install fastapi uvicorn")
        sys.exit(1)

    app = FastAPI(
        title="Stock Prediction API",
        description="股票预测 HTTP API - 趋势信号（价格 vs MA50）+ 逐股规则，ML 已从方向路径移除",
        version="2.0.0",
    )

    # Internal auth middleware - protects all routes except /health
    INTERNAL_SECRET = os.environ.get("INTERNAL_API_SECRET")

    @app.middleware("http")
    async def internal_auth_middleware(request, call_next):
        if request.url.path in ("/", "/health", "/docs", "/openapi.json", "/favicon.ico", "/watchlist", "/market-regime"):
            return await call_next(request)
        if INTERNAL_SECRET:
            auth = request.headers.get("X-Internal-Auth")
            if auth != INTERNAL_SECRET:
                from fastapi.responses import JSONResponse
                return JSONResponse({"error": "Forbidden"}, status_code=403)
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "service": "stock-prediction-api",
            "version": "2.0.0",
            "watchdog_armed": bool(os.environ.get("GITHUB_TOKEN")),
        }

    @app.get("/watchlist")
    async def watchlist():
        """Current watchlist (stocks.txt) with display names — the web UI
        loads this so the page always matches the configured list."""
        from scripts.scan import load_watchlist

        codes = load_watchlist()
        return {
            "stocks": [{"code": c, "name": STOCK_NAMES.get(c, c)} for c in codes],
            "count": len(codes),
        }

    @app.get("/market-regime")
    async def market_regime():
        """Per-market basket trend regime + suggested exposure (cached 1h).

        The validated risk-management edge: equal-weight basket vs MA50.
        """
        now = time.time()
        if _regime_cache["data"] is not None and now - _regime_cache["ts"] < 3600:
            return _regime_cache["data"]
        fut = _regime_cache["future"]
        if fut is None or fut.done():
            fut = _regime_executor.submit(_regime_worker)
            _regime_cache["future"] = fut
        return await asyncio.wrap_future(fut)

    @app.get("/")
    async def web_ui():
        """Single-file web UI (no build step, no extra dependencies)."""
        from fastapi.responses import HTMLResponse

        page = Path(__file__).parent.parent / "src" / "web" / "index.html"
        if not page.exists():
            raise HTTPException(status_code=404, detail="Web UI not found")
        return HTMLResponse(page.read_text(encoding="utf-8"))

    @app.get("/predict")
    async def predict(
        stock: str = Query(None, description="股票代码 (如 000001.SZ, 0700.HK, AAPL)"),
        index: str = Query(None, description="A股指数代码"),
        train_days: int = Query(365, description="训练天数"),
        threshold: Optional[float] = Query(None, description="涨跌阈值 (默认读 config)"),
        refresh: bool = Query(False, description="强制刷新数据"),
        multi_model: bool = Query(True, description="使用多模型集成"),
        ml_weight: float = Query(0.35, description="ML模型权重"),
        technical_weight: float = Query(0.25, description="技术分析权重"),
        momentum_weight: float = Query(0.15, description="动量分析权重"),
        exclude_dates: bool = Query(False, description="排除极端波动日期"),
        fast_mode: bool = Query(True, description="快速模式"),
        skip_training: bool = Query(True, description="跳过模型训练"),
        skip_eval: bool = Query(True, description="跳过模型评估"),
        skip_realtime: bool = Query(True, description="跳过实时价格"),
        skip_params: bool = Query(False, description="跳过优化参数查找"),
    ):
        if not stock and not index:
            raise HTTPException(status_code=400, detail="Please provide stock or index parameter")
        if stock and index:
            raise HTTPException(status_code=400, detail="Please provide only one of stock or index")

        code = index if index else stock
        is_index = index is not None

        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    _executor, run_prediction,
                    code, is_index, train_days, threshold, refresh,
                    multi_model, ml_weight, technical_weight, momentum_weight,
                    exclude_dates, 2.0, fast_mode, skip_training, skip_eval,
                    skip_realtime, skip_params,
                ),
                timeout=150,
            )
        except asyncio.TimeoutError:
            logger.error(f"Prediction timeout for {code}")
            raise HTTPException(status_code=504, detail="Prediction timed out")
        except Exception as e:
            logger.exception(f"Prediction failed for {code}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])

        return result

    @app.get("/predict/cache")
    async def predict_cache(
        stock: str = Query(None, description="股票代码"),
        index: str = Query(None, description="指数代码"),
    ):
        if not stock and not index:
            raise HTTPException(status_code=400, detail="Please provide stock or index")
        code = index if index else stock
        cached = _service.get_cached_prediction(code)
        if cached:
            return cached
        raise HTTPException(status_code=404, detail=f"No cached prediction for {code}")

    @app.get("/predict/quick")
    async def predict_quick(
        stock: str = Query(None, description="股票代码"),
        index: str = Query(None, description="指数代码"),
    ):
        if not stock and not index:
            raise HTTPException(status_code=400, detail="Please provide stock or index")
        if stock and index:
            raise HTTPException(status_code=400, detail="Please provide only one of stock or index")

        code = index if index else stock
        is_index = index is not None

        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    _executor, run_prediction,
                    code, is_index, 250, None, False,
                    False, 0.35, 0.25, 0.15,
                    False, 2.0, True, True, True, True, True,
                ),
                timeout=120,
            )
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="Quick prediction timed out")
        except Exception as e:
            logger.exception(f"Quick prediction failed for {code}")
            raise HTTPException(status_code=500, detail=str(e))

        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        return result

    @app.get("/predict/batch")
    async def predict_batch(
        stocks: str = Query(..., description="逗号分隔的股票代码 (如 000001.SZ,0700.HK)"),
        train_days: int = Query(365, description="训练天数"),
        threshold: Optional[float] = Query(None, description="涨跌阈值 (默认读 config)"),
        fast_mode: bool = Query(True, description="快速模式"),
    ):
        codes = [c.strip() for c in stocks.split(",") if c.strip()]
        if not codes:
            raise HTTPException(status_code=400, detail="No valid stock codes provided")

        loop = asyncio.get_event_loop()
        try:
            # Forward the query params; dropping them ran full training per
            # stock even with fast_mode=true (usually a 504 timeout).
            from functools import partial

            results = await asyncio.wait_for(
                loop.run_in_executor(
                    _executor,
                    partial(
                        run_batch_prediction, codes,
                        train_days=train_days, threshold=threshold,
                        fast_mode=fast_mode,
                    ),
                ),
                timeout=180,
            )
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="Batch prediction timed out")

        return {"results": results, "count": len(results)}

    @app.get("/stocks/{code}/info")
    async def stock_info(code: str):
        try:
            info = _service.resolve_stock(code)
            name = STOCK_NAMES.get(code.upper(), code)
            return {"code": code, "name": name, "market": info.market, "exchange": info.exchange}
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.get("/stocks")
    async def list_stocks(zone: str = Query(..., description="区域: cn, hk, us")):
        zone = zone.lower()
        if zone not in ZONE_SUFFIX:
            raise HTTPException(status_code=400, detail="Invalid zone. Must be one of: cn, hk, us")

        suffixes = ZONE_SUFFIX[zone]
        stocks = []
        for code, name in STOCK_NAMES.items():
            if zone == "us":
                if "." not in code:
                    stocks.append({"code": code, "name": name})
            else:
                if any(code.endswith(s) for s in suffixes):
                    stocks.append({"code": code, "name": name})

        return {"zone": zone, "count": len(stocks), "stocks": stocks}

    @app.on_event("startup")
    async def startup_event():
        _service.warmup()

    @app.on_event("shutdown")
    async def shutdown_event():
        _executor.shutdown(wait=False)

    print("\n  Starting Stock Prediction API v2.0...")
    print(f"  Web UI : http://{host}:{port}/")
    print(f"  Server : http://{host}:{port}")
    print(f"  Docs   : http://{host}:{port}/docs")
    print(f"  Health : http://{host}:{port}/health")
    print(f"  Predict: http://{host}:{port}/predict?stock=000001.SZ")
    print(f"  Quick  : http://{host}:{port}/predict/quick?stock=000001.SZ")
    print(f"  Batch  : http://{host}:{port}/predict/batch?stocks=000001.SZ,0700.HK")
    print(f"  Stocks : http://{host}:{port}/stocks?zone=cn")
    print()

    # pre-warm regime cache so the first page load doesn't wait for the basket compute
    _regime_cache["future"] = _regime_executor.submit(_regime_worker)
    # backup trigger for the daily report (GitHub cron is unreliable)
    threading.Thread(target=_report_watchdog, daemon=True).start()
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    args = parse_args()

    if args.serve:
        start_server(host=args.host, port=args.port)
    else:
        main()
