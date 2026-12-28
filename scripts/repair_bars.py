#!/usr/bin/env python3
"""Repair missing trading days and bad placeholder bars in the Supabase store.

Some provider failures leave holes in a stock's daily series, and Yahoo's HK
half-day bars can be stored as zero-volume flat placeholders. For each code,
compare stored dates against that market's own trading calendar and try the
provider chain again for missing days only. Days with no data anywhere
(suspensions) are logged, never fabricated.

Usage:
    python scripts/repair_bars.py [--days 400] [--max-stocks 60]
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from src.data_providers import fetch_stock_data  # noqa: E402
from src.data_providers.supabase_store import (  # noqa: E402
    delete_rows,
    get_bars,
    upsert_rows,
)
from src.utils.trading_calendar import (  # noqa: E402
    market_from_code,
    trading_dates,
)


def missing_dates(code, cal):
    stored = get_bars(code)
    if stored.empty:
        return []
    have = set(stored["date"].dt.normalize())
    lo, hi = min(have), max(have)
    want = set(cal[(cal >= lo) & (cal <= hi)])
    return sorted(want - have)


def clean_hk_zero_volume_rows(codes):
    """Delete stored Yahoo HK zero-volume placeholder bars from Supabase."""
    hk_codes = [c for c in codes if market_from_code(c) == "hk"]
    if not hk_codes or not (os.environ.get("SUPABASE_URL")
                            and os.environ.get("SUPABASE_KEY")):
        return 0
    try:
        deleted = delete_rows("bars", f"?code=in.({','.join(hk_codes)})&volume=eq.0")
        return len(deleted or [])
    except Exception as e:
        print(f"  zero-volume cleanup failed: {type(e).__name__}: {str(e)[:60]}",
              file=sys.stderr)
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--max-stocks", type=int, default=60)
    args = ap.parse_args()

    from scripts.scan import load_watchlist
    watchlist = load_watchlist()
    cleaned = clean_hk_zero_volume_rows(watchlist)
    if cleaned:
        print(f"cleaned {cleaned} HK zero-volume placeholder bars from store")

    today = pd.Timestamp.today().normalize()
    lo = today - pd.Timedelta(days=args.days * 2)
    hi = today + pd.Timedelta(days=30)
    calendars = {m: trading_dates(m, start=lo, end=hi)
                 for m in ("a_share", "hk", "us")}
    total_filled = 0
    for c in watchlist[:args.max_stocks]:
        try:
            cal = calendars[market_from_code(c)]
            missing = missing_dates(c, cal)
            if not missing:
                continue
            df = fetch_stock_data(c, days=args.days)
            if df is None or df.empty:
                print(f"  {c}: no source available, {len(missing)} days left unfilled",
                      file=sys.stderr)
                continue
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            fill = df[df["date"].isin(missing)]
            if not fill.empty:
                rows = [{"code": c, "date": d.strftime("%Y-%m-%d"),
                         "open": float(r["open"]), "high": float(r["high"]),
                         "low": float(r["low"]), "close": float(r["close"]),
                         "volume": float(r["volume"]), "source": "repair"}
                        for d, r in fill.iterrows()]
                n = upsert_rows("bars", rows)
                total_filled += n
                print(f"  {c}: filled {n}/{len(missing)} missing days")
            else:
                print(f"  {c}: {len(missing)} days had no data anywhere", file=sys.stderr)
        except Exception as e:
            print(f"  skip {c}: {type(e).__name__}: {str(e)[:60]}", file=sys.stderr)
    print(f"repair done: {total_filled} bars backfilled")


if __name__ == "__main__":
    main()
