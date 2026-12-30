#!/usr/bin/env python3
"""Ingest market news and disclosures for LLM-grounded commentary and audit.

CNINFO covers recent A/H company disclosures without a key. Tavily (free 1000
req/month) adds past-week market news and Finnhub (free 60/min) covers US company
news. Stored for reuse, NOT used as ML features — measured news-sentiment
features add nothing to direction accuracy.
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

from src.data_providers.api_cache import cached_json  # noqa: E402
from src.data_providers.cninfo_provider import fetch_disclosures  # noqa: E402
from src.data_providers.supabase_store import upsert_rows  # noqa: E402
from src.utils.stock_info import STOCK_NAMES  # noqa: E402

TAVILY_URL = "https://api.tavily.com/search"
FINNHUB_URL = "https://finnhub.io/api/v1/company-news"


def _post(url, body, headers):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _tavily_news(query, key, n):
    body = {"query": query, "max_results": n, "search_depth": "basic",
            "topic": "news", "time_range": "week"}
    req = urllib.request.Request(
        TAVILY_URL, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
    return d.get("results", [])


def tavily_news(query, key, n=5):
    day = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
    return cached_json(
        "tavily", f"{query}:{n}:{day}", 6 * 3600,
        lambda: _tavily_news(query, key, n),
    )


def _finnhub_news(code, key, days):
    import pandas as pd
    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    start = (pd.Timestamp.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    sym = code.split(".")[0]
    url = (f"{FINNHUB_URL}?symbol={sym}&from={start}&to={end}&token={key}")
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def finnhub_news(code, key, days=3):
    day = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
    return cached_json(
        "finnhub", f"{code}:{days}:{day}", 6 * 3600,
        lambda: _finnhub_news(code, key, days),
    )


def _published_day(value, fallback):
    text = str(value or "")
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        return fallback


def _company_codes():
    path = Path(__file__).parent.parent / "stocks.txt"
    codes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        code = line.strip()
        if not code or code.startswith("#"):
            continue
        if code in ("000001.SH", "399001.SZ", "399006.SZ"):
            continue
        if "ETF" in STOCK_NAMES.get(code, ""):
            continue
        if code.endswith((".SH", ".SZ", ".HK")):
            codes.append(code)
    return codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tav = os.environ.get("TAVILY_API_KEY", "")
    fin = os.environ.get("FINNHUB_API_KEY", "")
    rows = []
    cst = timezone(timedelta(hours=8))
    today = datetime.now(cst).strftime("%Y-%m-%d")
    failures = 0
    for code in _company_codes():
        try:
            rows.extend(fetch_disclosures(code, days=3, limit=3))
            failures = 0
        except Exception as e:
            failures += 1
            print(f"cninfo {code}: {type(e).__name__}: {str(e)[:60]}", file=sys.stderr)
            if failures >= 3:
                print("cninfo: stopping after 3 consecutive failures", file=sys.stderr)
                break
    if tav:
        for q in ("A股 今日 市场", "港股 今日 市场"):
            try:
                for r in tavily_news(q, tav, n=4):
                    rows.append({"date": _published_day(r.get("published_date"), today),
                                 "code": "_market", "title": r.get("title"),
                                 "url": r.get("url"), "source": "tavily",
                                 "summary": (r.get("content") or "")[:400]})
            except Exception as e:
                print(f"tavily {q}: {str(e)[:60]}", file=sys.stderr)
    if fin:
        for code in ("AAPL",):  # finnhub only covers US tickers; A/HK use Tavily
            try:
                for r in finnhub_news(code, fin):
                    published = (datetime.fromtimestamp(r.get("datetime"), cst).strftime("%Y-%m-%d")
                                 if r.get("datetime") else today)
                    rows.append({"date": published, "code": code, "title": r.get("headline"),
                                 "url": r.get("url"), "source": "finnhub",
                                 "summary": (r.get("summary") or "")[:400]})
            except Exception as e:
                print(f"finnhub {code}: {str(e)[:60]}", file=sys.stderr)
    rows = list({(r.get("date"), r.get("code"), r.get("title")): r for r in rows}.values())
    if rows:
        try:
            n = upsert_rows("news", rows, on_conflict="date,code,title")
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
