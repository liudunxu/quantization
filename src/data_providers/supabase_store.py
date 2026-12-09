"""Supabase-backed OHLCV store with a freshness watermark.

Rationale: the daily pipeline used to refetch full history for every stock,
which is what gets baostock blacklisted and akshare rate-limited. Persisting
bars remotely means each run only asks for the tail beyond the stored
watermark, so API calls drop by orders of magnitude and runs become
reproducible across CI runners.

Read path: get_bars() returns stored rows; the caller compares the stored
latest date with its reference session and only fetches the gap.
Write path: upsert_bars() is idempotent on (code, date).
"""

import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

TABLE = "bars"
KEY = os.environ.get("SUPABASE_KEY", "")
BASE = os.environ.get("SUPABASE_URL", "").rstrip("/")


def _req(method, path, body=None):
    if not BASE or not KEY:
        raise RuntimeError("SUPABASE_URL / SUPABASE_KEY not set")
    req = urllib.request.Request(
        f"{BASE}/rest/v1/{path}", method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"apikey": KEY, "Authorization": f"Bearer {KEY}",
                 "Content-Type": "application/json",
                 "Prefer": "resolution=merge-duplicates"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        text = r.read().decode("utf-8", "replace")
    return json.loads(text) if text else None


def get_bars(code, since=None):
    """Stored bars for one code (optionally only after `since`)."""
    q = f"{TABLE}?code=eq.{code}&order=date.asc"
    if since:
        q += f"&date=gt.{since}"
    rows = _req("GET", q)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def get_rows(table, query=""):
    rows = _req("GET", f"{table}{query}")
    return rows or []


def upsert_rows(table, rows):
    if not rows:
        return 0
    _req("POST", table, rows)
    return len(rows)


def latest_date(stock_code):
    df = _req("GET", f"{TABLE}?code=eq.{stock_code}&select=date&order=date.desc&limit=1")
    return pd.to_datetime(df[0]["date"]) if df else None


def save_snapshot(kind, payload, date=None):
    """Persist one daily output artifact (regime/stats/review/gap/volume/calendar).

    Lets review/audit reconstruct what each signal looked like on a given day,
    instead of only keeping the latest snapshot.
    """
    if payload is None:
        return 0
    cst = timezone(timedelta(hours=8))
    date = date or datetime.now(cst).strftime("%Y-%m-%d")
    return upsert_rows("snapshots", [{"date": date, "kind": kind, "payload": payload}])


def upsert_bars(code, df, source="unknown"):
    """Idempotent upsert keyed on (code, date)."""
    if df is None or df.empty:
        return 0
    recs = []
    for _, r in df.iterrows():
        recs.append({
            "code": code, "date": pd.to_datetime(r["date"]).strftime("%Y-%m-%d"),
            "open": float(r["open"]), "high": float(r["high"]),
            "low": float(r["low"]), "close": float(r["close"]),
            "volume": float(r["volume"]), "source": source,
        })
    _req("POST", TABLE, recs)
    return len(recs)
