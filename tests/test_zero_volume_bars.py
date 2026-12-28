"""Zero-volume HK half-day placeholder bars are excluded end-to-end."""

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_providers import supabase_store as store
from src.data_providers.base import drop_zero_volume_bars
from src.data_providers.fetch_stock_data import StockDataFetcher
from src.data_providers.yfinance_provider import YFinanceProvider


def _bars(last, volumes):
    n = len(volumes)
    dates = pd.bdate_range(end=last, periods=n)
    closes = np.linspace(100, 110, n)
    return pd.DataFrame({
        "date": dates, "open": closes, "high": closes, "low": closes,
        "close": closes, "volume": volumes,
    })


class TestDropZeroVolume:
    def test_drops_hk_zero_volume_rows(self):
        df = _bars("2026-12-24", [1000, 0, 2000])
        out = drop_zero_volume_bars(df, "0700.HK")
        assert len(out) == 2
        assert (out["volume"] > 0).all()

    def test_leaves_a_share_and_missing_volume_column_alone(self):
        df_a = _bars("2026-12-24", [1000, 0, 2000])
        assert len(drop_zero_volume_bars(df_a, "600887.SH")) == 3
        no_vol = pd.DataFrame({"date": [pd.Timestamp("2026-12-24")], "close": [10.0]})
        assert len(drop_zero_volume_bars(no_vol, "0700.HK")) == 1

    def test_index_codes_not_filtered(self):
        df = _bars("2026-12-24", [0])
        assert len(drop_zero_volume_bars(df, "^HSI")) == 1


class TestProviderAndFetcher:
    def test_yfinance_provider_repairs_recent_half_day_and_drops_old_fake(self):
        last_day = pd.Timestamp.now().normalize()
        dates = pd.DatetimeIndex([last_day - pd.Timedelta(days=80), last_day])
        mid_day = last_day - pd.tseries.offsets.BDay(1)
        raw = pd.DataFrame({
            "Open": [100.0, 111.0, 999.0], "High": [100.0, 111.0, 999.0],
            "Low": [100.0, 111.0, 999.0], "Close": [100.0, 111.0, 999.0],
            "Volume": [0.0, 5550000.0, 0.0],
        }, index=pd.DatetimeIndex([dates[0], mid_day, dates[1]]))
        raw.index.name = "Date"
        m30 = pd.DataFrame({
            "Open": [110.0, 254.0, 257.8], "High": [112.0, 258.0, 263.8],
            "Low": [109.0, 250.0, 257.0], "Close": [110.5, 257.8, 258.8],
            "Volume": [5000000.0, 10000000.0, 7370000.0],
        }, index=pd.DatetimeIndex([
            mid_day.tz_localize("Asia/Hong_Kong") + pd.Timedelta(hours=9, minutes=30),
            last_day.tz_localize("Asia/Hong_Kong") + pd.Timedelta(hours=9, minutes=30),
            last_day.tz_localize("Asia/Hong_Kong") + pd.Timedelta(hours=11, minutes=30),
        ]))

        def fake_dl(symbol, *args, **kwargs):
            if kwargs.get("interval") == "30m":
                return m30
            return raw

        with mock.patch("src.data_providers.yfinance_provider.yf.download", side_effect=fake_dl), \
             mock.patch("src.data_providers.yfinance_provider.time.sleep", return_value=None):
            df = YFinanceProvider().fetch("0700.HK", days=5)
        # Old fake bar dropped; recent fake bar repaired; normal mid_day untouched.
        assert len(df) == 2
        assert set(df["date"]) == {mid_day, last_day}
        mid_row = df.loc[df["date"] == mid_day].iloc[0]
        assert mid_row["volume"] == 5550000.0 and mid_row["close"] == 111.0
        recent = df.loc[df["date"] == last_day].iloc[0]
        assert recent["open"] == 254.0 and recent["high"] == 263.8 and recent["close"] == 258.8
        assert recent["volume"] == 17370000.0

    def test_network_fallback_prefers_real_bar_over_zero_volume_primary(self):
        good = _bars("2026-12-24", [1000, 2000])
        fake = _bars("2026-12-24", [1000, 0])
        f = StockDataFetcher(providers=[])
        p_y = mock.Mock(name="yfinance", fetch=lambda *a: fake)
        p_y.name = "yfinance"
        p_t = mock.Mock(name="tencent", fetch=lambda *a: good)
        p_t.name = "tencent"
        with mock.patch.object(f, "_get_provider_by_name",
                               side_effect=lambda n: {"yfinance": p_y, "tencent": p_t}[n]):
            df = f._fetch_network("0700.HK", days=2, providers=["yfinance", "tencent"],
                                  as_of="2026-12-24")
        assert len(df) == 2
        assert (df["volume"] > 0).all()
        assert df["date"].max() == pd.Timestamp("2026-12-24")

    def test_stored_bad_trailing_bar_does_not_satisfy_watermark(self):
        from src.data_providers.fetch_stock_data import _through_session
        stored = _bars("2026-12-24", [1000, 0])
        fresh = _bars("2026-12-24", [1000, 2000])
        f = StockDataFetcher(providers=[])
        with mock.patch.dict("os.environ", {"SUPABASE_URL": "https://example",
                                            "SUPABASE_KEY": "key"}), \
             mock.patch("src.data_providers.supabase_store.get_bars", return_value=stored), \
             mock.patch("src.data_providers.supabase_store.upsert_bars"), \
             mock.patch.object(f, "_fetch_network", return_value=fresh) as net:
            out = f._fetch_with_store("0700.HK", 10, None, "2026-12-24")
        assert net.called
        assert len(out) == 2
        assert out["volume"].min() > 0
        assert _through_session(out, "2026-12-24")["date"].max() == pd.Timestamp("2026-12-24")

    def test_supabase_only_read_filters_zero_volume_rows(self):
        stored = _bars("2026-12-24", [1000, 0, 2000])
        f = StockDataFetcher(providers=[])
        with mock.patch.dict("os.environ", {"SUPABASE_ONLY": "1",
                                            "SUPABASE_URL": "https://example",
                                            "SUPABASE_KEY": "key"}), \
             mock.patch("src.data_providers.supabase_store.get_bars", return_value=stored):
            out = f.fetch("0700.HK", days=10, as_of="2026-12-24")
        assert len(out) == 2
        assert (out["volume"] > 0).all()

    def test_upsert_bars_skips_hk_zero_volume(self):
        df = _bars("2026-12-24", [1000, 0])
        with mock.patch.object(store, "_req", return_value=None) as rq:
            n = store.upsert_bars("0700.HK", df, source="yfinance")
        assert n == 1
        assert len(rq.call_args.args[2]) == 1


class TestRepairCleanup:
    def test_clean_hk_zero_volume_rows_queries_only_hk_codes(self):
        from scripts import repair_bars
        with mock.patch.dict("os.environ", {"SUPABASE_URL": "https://example",
                                            "SUPABASE_KEY": "key"}), \
             mock.patch.object(repair_bars, "delete_rows", return_value=[{"id": 1}]) as dr:
            n = repair_bars.clean_hk_zero_volume_rows(["0700.HK", "600887.SH"])
        assert n == 1
        query = dr.call_args.args[1]
        assert "0700.HK" in query and "600887.SH" not in query and "volume=eq.0" in query
