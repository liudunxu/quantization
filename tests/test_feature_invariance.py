"""Feature invariance tests.

Three properties are checked on synthetic (offline) data:

1. Truncation invariance - a feature computed on a prefix of the series
   must equal the same feature computed on the full series. This catches
   look-ahead (wrong shift direction, rolling windows that include the
   current bar where they should not, full-sample rank/quantile).
2. Adjustment invariance - splicing a cached forward-adjusted segment
   with a freshly fetched segment must not invent a price jump when the
   adjustment basis changed in between.
3. Merge fill direction - industry/sentiment/event blocks are forward
   filled after the merge; they are never back filled.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import technical
from src.features.combinator import FeatureCombinator
from src.features.technical import TechnicalFeatures

STOCK_CODE = "TEST.SZ"


def _make_ohlcv(n: int = 400, seed: int = 20240101) -> pd.DataFrame:
    """Synthetic OHLCV random walk with a fixed seed (no network)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(
        end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1), periods=n
    )
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, n)))
    open_ = close * (1.0 + rng.normal(0.0, 0.004, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.003, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.003, n)))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


class _StubCache:
    """Minimal stand-in for FeatureCache (raw price segment only)."""

    def __init__(self, raw: pd.DataFrame = None):
        self.raw = raw

    def get(self, stock_code, feature_type, params=None):
        if feature_type == "raw_price_data":
            return self.raw
        return None

    def set(self, stock_code, feature_type, df, params=None):
        if feature_type == "raw_price_data":
            self.raw = df


class _StubExtractor:
    """Feature extractor stub returning a fixed frame (no network)."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame

    def get_or_extract(self, stock_code, force_refresh=False, **kwargs):
        return self.frame

    def extract(self, stock_code, **kwargs):
        return self.frame


def test_technical_features_are_truncation_invariant():
    """A prefix of the series must yield exactly the same feature rows."""
    data = _make_ohlcv(n=400)
    full = TechnicalFeatures().extract(STOCK_CODE, _preloaded_data=data)
    assert not full.empty
    assert len(full) == len(data)

    for k in (120, 200):
        prefix = TechnicalFeatures().extract(
            STOCK_CODE, _preloaded_data=data.head(k).copy()
        )
        assert len(prefix) == k
        # check_dtype=False: pandas upcasts an int block to float when
        # replace(inf -> NaN) touches it, which is a dtype artefact and not
        # a value difference.
        pd.testing.assert_frame_equal(
            full.head(k).reset_index(drop=True),
            prefix.reset_index(drop=True),
            check_dtype=False,
        )


def test_adjustment_change_refetches_instead_of_splicing(monkeypatch, caplog):
    """A re-based (qfq) segment must not be spliced onto the cached one."""
    data = _make_ohlcv(n=300)
    ex_div = 288
    dividend = 0.03
    # Unadjusted (raw) prices: the bars before the ex-dividend still carry
    # the dividend, so they are scaled up by 1 / (1 - d).
    scale = np.where(np.arange(len(data)) < ex_div, 1.0 / (1.0 - dividend), 1.0)
    raw = data.copy()
    for col in ("open", "high", "low", "close"):
        raw[col] = data[col] * scale

    # The cached segment was written before the ex-dividend (old basis),
    # the fresh fetch is forward adjusted (new basis): the pre-ex-dividend
    # bars are scaled down by (1 - d), which makes the two bases differ by
    # ~3% on the overlapping dates.
    new_basis = data.copy()
    cached = raw.head(285).copy()  # cached on the OLD basis
    cache = _StubCache(cached)

    calls = []

    def fake_fetch(stock_code, days=120, **kwargs):
        calls.append(days)
        return new_basis.tail(days).reset_index(drop=True)

    monkeypatch.setattr(technical, "fetch_stock_data", fake_fetch)

    with caplog.at_level(logging.WARNING):
        result = TechnicalFeatures(cache=cache).extract(STOCK_CODE, days=200)

    # The cached segment was detected as stale and the window refetched.
    assert len(calls) >= 2, "expected a full refetch after the basis change"
    assert calls[-1] >= 200
    assert any(
        "adjustment basis changed" in record.message for record in caplog.records
    )

    # The returned prices are the new-basis prices: the old segment is gone
    # and no seam was introduced.
    expected = new_basis.tail(200).reset_index(drop=True)
    pd.testing.assert_series_equal(
        result["close"].reset_index(drop=True),
        expected["close"],
        check_names=False,
    )

    # The naive splice (what the old code did) really did fake a jump.
    fresh_tail = new_basis.tail(calls[0]).reset_index(drop=True)
    naive = (
        pd.concat([cached, fresh_tail], ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    seam_pos = naive.index[naive["date"] == fresh_tail["date"].min()][0]
    naive_jump = naive["close"].pct_change().iloc[seam_pos]
    assert abs(naive_jump) > 0.02, "the fixture must expose a fake seam jump"

    # The fixed path introduces no discontinuity: every return equals the
    # return of the continuous underlying series.
    expected_returns = (
        data["close"].tail(200).reset_index(drop=True).pct_change()
    )
    pd.testing.assert_series_equal(
        result["close"].pct_change().reset_index(drop=True),
        expected_returns,
        check_names=False,
    )

    # The cache was rewritten with the new-basis window.
    assert cache.raw is not None
    assert len(cache.raw) >= 200


def test_industry_merge_is_forward_filled_only():
    """Merged calendar blocks are forward filled, never back filled."""
    dates = pd.bdate_range("2024-01-01", periods=10)
    returns = [0.001 * i for i in range(10)]
    technical_frame = pd.DataFrame(
        {
            "date": dates,
            "stock_code": STOCK_CODE,
            "close": [100.0 + i for i in range(10)],
            "returns": returns,
        }
    )
    # Sector proxy observed on day 2, 3 and 5 only (day 4 is a gap).
    industry_frame = pd.DataFrame(
        {
            "date": dates[[2, 3, 5]],
            "stock_code": STOCK_CODE,
            "sector": "Technology",
            "industry": "Software",
            "sector_close": [10.0, 11.0, 12.0],
            "sector_returns": [0.01, 0.02, 0.03],
        }
    )
    # Sentiment observed on day 4 only.
    sentiment_frame = pd.DataFrame(
        {
            "date": dates[[4]],
            "stock_code": STOCK_CODE,
            "sentiment_score": [0.5],
            "news_count": [3],
        }
    )

    combinator = FeatureCombinator()
    combinator.extractors = {
        "technical": _StubExtractor(technical_frame),
        "market": _StubExtractor(pd.DataFrame()),
        "industry": _StubExtractor(industry_frame),
        "sentiment": _StubExtractor(sentiment_frame),
        "company_events": _StubExtractor(pd.DataFrame()),
        "alpha": _StubExtractor(pd.DataFrame()),
    }

    combined = combinator.get_combined_features(STOCK_CODE, days=10)
    assert not combined.empty
    assert len(combined) == 10

    sector_returns = combined["sector_returns"].reset_index(drop=True)
    # Before the first observation: no value (a back fill would leak it).
    assert sector_returns.iloc[0] != sector_returns.iloc[0]
    assert sector_returns.iloc[1] != sector_returns.iloc[1]
    # Observations are kept as they are.
    assert sector_returns.iloc[2] == pytest.approx(0.01)
    assert sector_returns.iloc[3] == pytest.approx(0.02)
    # The gap is filled from the last known value (forward only).
    assert sector_returns.iloc[4] == pytest.approx(0.02)
    assert sector_returns.iloc[5] == pytest.approx(0.03)
    # Nothing is carried past the last observation of the block.
    for i in range(6, 10):
        assert sector_returns.iloc[i] != sector_returns.iloc[i]

    sentiment = combined["sentiment_score"].reset_index(drop=True)
    for i in range(4):
        assert sentiment.iloc[i] != sentiment.iloc[i]
    assert sentiment.iloc[4] == pytest.approx(0.5)
    # The last observation is at day 4: later days stay empty.
    for i in range(5, 10):
        assert sentiment.iloc[i] != sentiment.iloc[i]

    # Derived relative features use the filled values (fill happens first).
    relative = combined["sector_relative"].reset_index(drop=True)
    assert relative.iloc[4] == pytest.approx(returns[4] - 0.02)
    assert relative.iloc[3] == pytest.approx(returns[3] - 0.02)
