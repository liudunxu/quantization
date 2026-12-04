"""Feature combinator that merges all features."""

import gc
import logging
from typing import Any, Dict, Optional

import pandas as pd

from ..utils.cache import FeatureCache
from .alpha_features import AlphaFeatures
from .company_events import CompanyEventsFeatures
from .fundamental import FundamentalFeatures
from .industry import IndustryFeatures
from .market import MarketFeatures
from .money_flow import MoneyFlowFeatures
from .sentiment import SentimentFeatures
from .southbound_flow import SouthboundFlowFeatures
from .technical import TechnicalFeatures
from .us_market_sentiment import USMarketSentimentFeatures

logger = logging.getLogger(__name__)


def _normalize_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Make the date column tz-naive midnight so frames from different
    providers (yfinance tz-aware vs akshare naive) can merge."""
    frame = frame.copy()
    frame["date"] = (
        pd.to_datetime(frame["date"]).dt.tz_localize(None).dt.normalize()
    )
    return frame


class FeatureCombinator:
    """Combine all features into a single DataFrame."""

    def __init__(self, cache: Optional[FeatureCache] = None):
        """Initialize FeatureCombinator with all feature extractors."""
        self.cache = cache
        self.extractors = {
            "technical": TechnicalFeatures(cache),
            "fundamental": FundamentalFeatures(cache),
            "market": MarketFeatures(cache),
            "industry": IndustryFeatures(cache),
            "money_flow": MoneyFlowFeatures(cache),
            "sentiment": SentimentFeatures(cache),
            "southbound_flow": SouthboundFlowFeatures(cache),
            "company_events": CompanyEventsFeatures(cache),
            "alpha": AlphaFeatures(cache),
            "us_market_sentiment": USMarketSentimentFeatures(cache),
        }

    def get_combined_features(
        self, stock_code: str, days: int = 120, force_refresh: bool = False
    ) -> pd.DataFrame:
        """Get combined features for a stock."""
        features = {}

        # Technical features (time series) - required base
        tech_df = self.extractors["technical"].get_or_extract(
            stock_code, force_refresh=force_refresh, days=days
        )
        if tech_df.empty:
            logger.warning(f"Technical features empty for {stock_code}, cannot proceed")
            return pd.DataFrame()
        features["technical"] = tech_df

        # Market features (time series)
        market_df = self.extractors["market"].get_or_extract(
            stock_code, force_refresh=force_refresh, days=days
        )
        if not market_df.empty:
            features["market"] = market_df

        # Fundamental features (point in time - latest)
        fund_df = self.extractors["fundamental"].get_or_extract(
            stock_code, force_refresh=force_refresh
        )
        if not fund_df.empty:
            features["fundamental"] = fund_df

        # Industry features (time series)
        industry_df = self.extractors["industry"].get_or_extract(
            stock_code, force_refresh=force_refresh, days=days
        )
        if not industry_df.empty:
            features["industry"] = industry_df

        # Sentiment features (time series)
        sentiment_df = self.extractors["sentiment"].get_or_extract(
            stock_code, force_refresh=force_refresh, days=days
        )
        if not sentiment_df.empty:
            features["sentiment"] = sentiment_df

        # Money flow features (time series) - A-share only
        if not stock_code.endswith(".HK"):
            mf_df = self.extractors["money_flow"].get_or_extract(
                stock_code, force_refresh=force_refresh, days=days
            )
            if not mf_df.empty:
                features["money_flow"] = mf_df

        # Southbound flow features (time series) - HK only
        if stock_code.endswith(".HK"):
            sb_df = self.extractors["southbound_flow"].get_or_extract(
                stock_code, force_refresh=force_refresh, days=days
            )
            if not sb_df.empty:
                features["southbound_flow"] = sb_df

        # Company events features (time series) - All markets
        events_df = self.extractors["company_events"].get_or_extract(
            stock_code, force_refresh=force_refresh, days=days
        )
        if not events_df.empty:
            features["company_events"] = events_df

        # Alpha features (Qlib-style) - All markets
        # 需要先获取technical features中的原始数据
        if "technical" in features:
            tech_df = features["technical"]
            if not tech_df.empty and len(tech_df) >= 60:
                alpha_df = self.extractors["alpha"].extract(
                    stock_code, df=tech_df, days=days
                )
                if not alpha_df.empty:
                    features["alpha"] = alpha_df

        # US market sentiment features - US stocks only
        if not stock_code.endswith((".SZ", ".SH", ".HK")):
            us_sent_df = self.extractors["us_market_sentiment"].get_or_extract(
                stock_code, force_refresh=force_refresh, days=days
            )
            if not us_sent_df.empty:
                features["us_market_sentiment"] = us_sent_df

        if not features:
            return pd.DataFrame()

        # Start with technical features
        combined = _normalize_dates(features["technical"])

        # Merge time-series frames. Suffix is bound to the feature TYPE, not
        # the list position (a missing frame used to shift every suffix).
        merge_specs = [
            ("market", "_market", ["stock_code", "date"]),
            ("industry", "_industry", ["stock_code", "date", "sector", "industry"]),
            ("money_flow", "_mf", ["stock_code", "date"]),
            ("sentiment", "_sentiment", ["stock_code", "date"]),
            ("us_market_sentiment", "_us_sentiment", ["stock_code", "date"]),
            ("alpha", "_alpha", ["stock_code", "date"]),
            ("southbound_flow", "_sb", ["stock_code", "date"]),
            ("company_events", "_events", ["stock_code", "date"]),
        ]
        for name, suffix, exclude in merge_specs:
            frame = features.get(name)
            if frame is None or frame.empty or "date" not in frame.columns:
                continue
            cols = [c for c in frame.columns if c not in exclude]
            frame = _normalize_dates(frame[["date"] + cols])
            combined = combined.merge(
                frame, on="date", how="left", suffixes=("", suffix)
            )

        gc.collect()

        # NOTE: fundamental features are a TODAY snapshot (PE/ROE/growth...).
        # Broadcasting them onto historical rows is look-ahead bias, so they
        # are excluded from the training frame. get_latest_features() still
        # exposes them for display/live use.

        # Add sector and industry if available
        if "industry" in features and not features["industry"].empty:
            combined["sector"] = features["industry"]["sector"].iloc[0]
            combined["industry"] = features["industry"]["industry"].iloc[0]

        # Clean up source DataFrames to free memory
        del features
        gc.collect()

        # ========== Relative performance features (相对表现) ==========
        # Stock vs market (Alpha). Only subtract index/sector momentum when
        # the column actually exists (defaulting to 0 silently redefined
        # alpha as raw momentum).
        if "returns" in combined.columns and "index_returns" in combined.columns:
            combined["alpha"] = combined["returns"] - combined["index_returns"]
            if "index_momentum_5" in combined.columns:
                combined["alpha_5d"] = (
                    combined["momentum_5"] - combined["index_momentum_5"]
                )
            if "index_momentum_10" in combined.columns:
                combined["alpha_10d"] = (
                    combined["momentum_10"] - combined["index_momentum_10"]
                )

        # Stock vs sector
        if "returns" in combined.columns and "sector_returns" in combined.columns:
            combined["sector_relative"] = (
                combined["returns"] - combined["sector_returns"]
            )
            if "sector_momentum_5" in combined.columns:
                combined["sector_relative_5d"] = (
                    combined["momentum_5"] - combined["sector_momentum_5"]
                )

        # Market correlation (rolling)
        if "returns" in combined.columns and "index_returns" in combined.columns:
            combined["market_corr_5"] = (
                combined["returns"].rolling(window=5).corr(combined["index_returns"])
            )
            combined["market_corr_10"] = (
                combined["returns"].rolling(window=10).corr(combined["index_returns"])
            )

        # Beta = cov(stock, market) / var(market)  (dividing by std is not beta)
        if "returns" in combined.columns and "index_returns" in combined.columns:
            combined["beta_5"] = combined["returns"].rolling(window=5).cov(
                combined["index_returns"]
            ) / (combined["index_returns"].rolling(window=5).var() + 1e-8)
            combined["beta_20"] = combined["returns"].rolling(window=20).cov(
                combined["index_returns"]
            ) / (combined["index_returns"].rolling(window=20).var() + 1e-8)

        # Volume vs market volume
        if (
            "volume_change" in combined.columns
            and "index_volume_ratio" in combined.columns
        ):
            combined["volume_vs_market"] = (
                combined["volume_change"] - combined["index_volume_ratio"]
            )

        # Clean up column names (more precise approach to avoid accidental renaming)
        # Only remove suffixes that were added during merge operations
        new_columns = []
        for col in combined.columns:
            # Check if column ends with _market or _industry suffix from merge
            # Only remove if it's clearly a suffix (not part of the original name)
            if col.endswith("_market") and not any(
                col.startswith(prefix) for prefix in ["market_", "index_"]
            ):
                # Check if removing suffix creates a valid column name
                base_name = col[:-7]  # Remove "_market"
                if base_name in combined.columns or base_name + "_x" in combined.columns:
                    new_columns.append(base_name)
                else:
                    new_columns.append(col)
            elif col.endswith("_industry") and not any(
                col.startswith(prefix) for prefix in ["industry_", "sector_"]
            ):
                base_name = col[:-9]  # Remove "_industry"
                if base_name in combined.columns or base_name + "_x" in combined.columns:
                    new_columns.append(base_name)
                else:
                    new_columns.append(col)
            else:
                new_columns.append(col)

        # Handle duplicate column names by adding suffix
        seen = {}
        final_columns = []
        for col in new_columns:
            if col in seen:
                seen[col] += 1
                final_columns.append(f"{col}_{seen[col]}")
            else:
                seen[col] = 0
                final_columns.append(col)

        combined.columns = final_columns

        return combined

    def get_latest_features(
        self, stock_code: str, force_refresh: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Get latest features for a stock as a dictionary."""
        df = self.get_combined_features(
            stock_code, days=120, force_refresh=force_refresh
        )
        if df.empty:
            return None

        latest = df.iloc[-1].to_dict()

        # Get latest fundamental separately
        fund_df = self.extractors["fundamental"].get_or_extract(
            stock_code, force_refresh=force_refresh
        )
        if not fund_df.empty:
            for col in fund_df.columns:
                if col not in ["stock_code", "date"]:
                    latest[col] = fund_df[col].iloc[0]

        return latest


# Global instance
_combinator: Optional[FeatureCombinator] = None


def get_feature_combinator(cache: Optional[FeatureCache] = None) -> FeatureCombinator:
    """Get global feature combinator instance."""
    global _combinator
    if _combinator is None:
        _combinator = FeatureCombinator(cache)
    return _combinator
