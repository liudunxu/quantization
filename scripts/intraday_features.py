"""Intraday 5-min features at 1-day horizon, larger sample + Supabase persistence."""
import os
import sys
import warnings
from pathlib import Path

ROOT = Path("/Users/dunxu.liu/workspace/others/quantization")
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

from src.data_providers.supabase_store import upsert_rows  # noqa: E402

# SUPABASE_URL / SUPABASE_KEY come from the environment (GitHub secrets), never
# hardcoded in source.

CODES = ["600887.SS", "600036.SS", "601288.SS", "000333.SZ",
         "601138.SS", "603986.SS", "600900.SS", "002475.SZ"]


def dayfeat(df):
    df = df.copy()
    df.columns = df.columns.get_level_values(0)
    df["day"] = df.index.date
    out = []
    for day, g in df.groupby("day"):
        g = g.sort_index()
        v = g["Volume"].sum()
        if v <= 0:
            continue
        close = float(g["Close"].iloc[-1])
        open_ = float(g["Open"].iloc[0])
        h = g.index.strftime("%H:%M")
        def px(t):
            sub = g[h == t]
            return float(sub["Close"].iloc[0]) if len(sub) else np.nan
        out.append({"day": day, "close": close,
                    "vol_10_11": g[(g.index.hour == 10)]["Volume"].sum() / v,
                    "vol_close30": g.tail(6)["Volume"].sum() / v,
                    "ret_morning": px("10:00") / open_ - 1 if not np.isnan(px("10:00")) else np.nan,
                    "ret_late": close / px("14:30") - 1 if not np.isnan(px("14:30")) else np.nan,
                    "ret_1030_1130": px("11:30") / px("10:30") - 1
                    if not np.isnan(px("10:30")) and not np.isnan(px("11:30")) else np.nan})
    return pd.DataFrame(out).set_index("day")


def main():
    rows = []
    for code in CODES:
        try:
            df = yf.download(code, period="1mo", interval="5m",
                             progress=False, auto_adjust=True)
            if df is None or df.empty:
                continue
            f = dayfeat(df)
            if f.empty:
                continue
            fwd = f["close"].shift(-1) / f["close"] - 1
            n = len(f)
            half = n // 2
            for tag, sl in (("全", slice(None)), ("前半", slice(0, half)), ("后半", slice(half, None))):
                for col in ("vol_10_11", "vol_close30", "ret_morning", "ret_late", "ret_1030_1130"):
                    m = f[col].notna() & fwd.notna() & (fwd != 0)
                    mm = m.iloc[sl] if hasattr(m, "iloc") else m[sl]
                    if mm.sum() < 15:
                        continue
                    ic = float(f.loc[mm, col].corr(fwd[mm], method="spearman"))
                    sig = np.sign(f.loc[mm, col])
                    hit = float((sig == np.sign(fwd[mm])).mean())
                    rows.append({"code": code, "period": tag, "factor": col,
                                 "ic": ic, "hit": hit, "n": int(mm.sum())})
            # persist intraday bars for reuse
            d = df.copy()
            d.columns = d.columns.get_level_values(0)
            recs = [{"code": code, "trade_time": t.isoformat(),
                     "open": float(r["Open"]), "high": float(r["High"]),
                     "low": float(r["Low"]), "close": float(r["Close"]),
                     "volume": float(r["Volume"]), "source": "yfinance"}
                    for t, r in d.iterrows()]
            if recs:
                upsert_rows("intraday_bars", recs)
        except Exception as e:
            print(f"skip {code}: {str(e)[:60]}", file=sys.stderr)

    out = pd.DataFrame(rows)
    if out.empty:
        print("no usable intraday data")
        return
    pd.set_option("display.width", 200)
    for col in ("vol_10_11", "vol_close30", "ret_morning", "ret_late", "ret_1030_1130"):
        sub = out[out["factor"] == col]
        if sub.empty:
            continue
        agg = sub.groupby("period").agg(ic=("ic", "mean"), hit=("hit", "mean"), n=("n", "sum"))
        print(f"\n{col}:")
        print(agg.to_string(float_format=lambda v: f"{v:8.3f}"))


if __name__ == "__main__":
    main()
