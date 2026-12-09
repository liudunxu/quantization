"""Features package."""

from .alpha_features import (
    AlphaFeatures,
    calculate_ic,
    normalize_features,
    select_features_by_ic,
)
from .base import BaseFeatureExtractor
from .combinator import FeatureCombinator, get_feature_combinator
from .company_events import CompanyEventsFeatures
from .industry import IndustryFeatures
from .market import MarketFeatures
from .sentiment import SentimentFeatures
from .technical import TechnicalFeatures

__all__ = [
    "BaseFeatureExtractor",
    "TechnicalFeatures",
    "MarketFeatures",
    "IndustryFeatures",
    "SentimentFeatures",
    "CompanyEventsFeatures",
    "AlphaFeatures",
    "calculate_ic",
    "select_features_by_ic",
    "normalize_features",
    "FeatureCombinator",
    "get_feature_combinator",
]
