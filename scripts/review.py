#!/usr/bin/env python3
"""Review the previous session's published trend calls against what happened.

Runs in the same pre-open workflow: by then yesterday's close is final, so the
call made yesterday morning (from the prior close) can be scored against
yesterday's actual move. No second workflow / cron needed.

Usage:
    python scripts/review.py --out review.json
"""

import argparse
import json
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from scripts.signal_ledger import load_opinions  # noqa: E402
from src.data_providers import fetch_stock_data  # noqa: E402


def build_review(opinions, closes):
    """Score the latest session whose outcome is known (today's call is not yet)."""
    calls = [o for o in opinions if o.get("indicator") == "_trend"]
    if not calls:
        return None
    for date in sorted({o["date"] for o in calls}, reverse=True):
        rows, hits = [], 0
        for o in (x for x in calls if x["date"] == date):
            s = closes.get(o["code"])
            if s is None:
                continue
            idx = s.index.get_indexer([pd.Timestamp(date)], method="pad")[0]
            if idx < 0 or idx + 1 >= len(s):
                continue  # outcome not available yet
            ret = float(s.iloc[idx + 1] / s.iloc[idx] - 1)
            hit = ret != 0 and (ret > 0) == (o["direction"] > 0)
            hits += int(hit)
            rows.append({"code": o["code"], "predicted": o["direction"],
                         "actual": round(ret, 4), "hit": hit})
        if rows:
            rows.sort(key=lambda r: r["actual"])
            return {"date": date, "n": len(rows), "hits": hits,
                    "hit_rate": round(hits / len(rows), 4), "rows": rows}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=30)
    args = ap.parse_args()

    opinions = load_opinions(indicator="_trend")
    calls = [o for o in opinions if o.get("indicator") == "_trend"]
    closes = {}
    for c in sorted({o["code"] for o in calls}):
        try:
            df = fetch_stock_data(c, days=args.days)
            if df is None or df.empty:
                continue
            s = df.set_index(pd.to_datetime(df["date"]))["close"].astype(float)
            closes[c] = s[~s.index.duplicated(keep="last")].sort_index()
        except Exception as e:
            print(f"  skip {c}: {str(e)[:60]}", file=sys.stderr)
    review = build_review(opinions, closes)
    cst = timezone(timedelta(hours=8))
    payload = {"generated": datetime.now(cst).strftime("%Y-%m-%d %H:%M"), "review": review}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    if review:
        print(f"review written: {review['date']} {review['hits']}/{review['n']} "
              f"= {review['hit_rate']:.1%}")
    else:
        print("review written: no scorable calls yet")


if __name__ == "__main__":
    main()
