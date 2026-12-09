#!/usr/bin/env python3
"""Ingest market news into Supabase for LLM-grounded commentary and audit.

Tavily (free 1000 req/month) for broad market news, Finnhub (free 60/min) for
watchlist company news. Stored for reuse, NOT used as ML features — measured
news-sentiment features add nothing to direction accuracy.
"""

import argparse
import json
import os
import sys
import urllib.request
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

from src.data_providers.supabase_store import upsert_rows  # noqa: E402

TAVILY_URL = "https://api.tavily.com/search"
FINNHUB_URL = "https://finnhub.io/api/v1/company-news"


def _post(url, body, headers):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def tavily_news(query, key, n=5):
    body = {"query": query, "max_results": n, "search_depth": "basic"}
    req = urllib.request.Request(
        TAVILY_URL, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
    return d.get("results", [])


def finnhub_news(code, key, days=3):
    import pandas as pd
    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    start = (pd.Timestamp.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    sym = code.split(".")[0]
    url = (f"{FINNHUB_URL}?symbol={sym}&from={start}&to={end}&token={key}")
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tav = os.environ.get("TAVILY_API_KEY", "")
    fin = os.environ.get("FINNHUB_API_KEY", "")
    rows = []
    cst = timezone(timedelta(hours=8))
    today = datetime.now(cst).strftime("%Y-%m-%d")
    if tav:
        for q in ("A股 今日 市场", "港股 今日 市场"):
            try:
                for r in tavily_news(q, tav, n=4):
                    rows.append({"date": today, "code": "_market", "title": r.get("title"),
                                 "url": r.get("url"), "source": "tavily",
                                 "summary": (r.get("content") or "")[:400]})
            except Exception as e:
                print(f"tavily {q}: {str(e)[:60]}", file=sys.stderr)
    if fin:
        for code in ("AAPL",):  # finnhub only covers US tickers; A/HK use Tavily
            try:
                for r in finnhub_news(code, fin):
                    rows.append({"date": today, "code": code, "title": r.get("headline"),
                                 "url": r.get("url"), "source": "finnhub",
                                 "summary": (r.get("summary") or "")[:400]})
            except Exception as e:
                print(f"finnhub {code}: {str(e)[:60]}", file=sys.stderr)
    if rows:
        try:
            n = upsert_rows("news", rows)
            print(f"news ingested: {n} rows")
        except Exception as e:
            # fail-safe: a missing table or a Supabase outage must never block
            # the daily pipeline
            print(f"news upsert skipped: {type(e).__name__}: {str(e)[:80]}", file=sys.stderr)
    else:
        print("no news ingested")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
