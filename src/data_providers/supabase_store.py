"""Supabase-backed OHLCV store with a freshness watermark.

Rationale: the daily pipeline used to refetch full history for every stock,
which is what gets baostock blacklisted and akshare rate-limited. Persisting
bars remotely means each run only asks for the tail beyond the stored
watermark, so API calls drop by orders of magnitude and runs become
reproducible across CI runners.

Read path: get_bars() returns stored rows; the caller compares the stored
latest date with its reference session and only fetches the gap.
Write path: upsert_bars() is idempotent on (code, date).

Pagination matters: PostgREST caps a single response (1000 rows by default).
An unpaginated read silently returned only the OLDEST page, so a stock with
more than 1000 stored bars looked years stale and the store stopped saving
fetches — and the signal ledger's hit rates were computed from a 1000-row
slice of 100k+ opinions.
"""

import json
import logging
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

logger = logging.getLogger(__name__)

TABLE = "bars"
KEY = os.environ.get("SUPABASE_KEY", "")
BASE = os.environ.get("SUPABASE_URL", "").rstrip("/")

PAGE = 1000   # PostgREST's default per-response row cap
CHUNK = 500   # rows per write request
RETRYABLE = (429, 500, 502, 503, 504)


def _req(method, path, body=None, retries=2,
         prefer="resolution=merge-duplicates"):
    if not BASE or not KEY:
        raise RuntimeError("SUPABASE_URL / SUPABASE_KEY not set")
    headers = {"apikey": KEY, "Authorization": f"Bearer {KEY}",
               "Content-Type": "application/json"}
    if prefer:
        headers["Prefer"] = prefer
    last_err = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            f"{BASE}/rest/v1/{path}", method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                text = r.read().decode("utf-8", "replace")
            return json.loads(text) if text else None
        except urllib.error.HTTPError as e:
            if e.code not in RETRYABLE or attempt == retries:
                raise
            last_err = e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise
            last_err = e
        logger.warning("supabase %s %s failed (%s); retry %d/%d",
                       method, path, last_err, attempt + 1, retries)
        time.sleep(1.5 * (attempt + 1))
    raise last_err


def _get_paged(path, page=PAGE):
    """GET every row, following PostgREST's per-response row cap."""
    out, offset = [], 0
    sep = "&" if "?" in path else "?"
    while True:
        rows = _req("GET", f"{path}{sep}limit={page}&offset={offset}") or []
        out.extend(rows)
        if len(rows) < page:
            return out
        offset += page


def get_bars(code, since=None):
    """Stored bars for one code (optionally only after `since`)."""
    q = f"{TABLE}?code=eq.{code}&order=date.asc"
    if since:
        q += f"&date=gt.{since}"
    rows = _get_paged(q)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def get_rows(table, query=""):
    """Rows of a table. An explicit `limit=` in the query means one page."""
    q = f"{table}{query}"
    if "limit=" in q:
        return _req("GET", q) or []
    return _get_paged(q)


def delete_rows(table, query):
    """Delete every row matching a PostgREST filter; returns the deleted rows.

    Used to drop derived rows (e.g. replayed opinions) before regenerating them.
    """
    return _req("DELETE", f"{table}{query}", prefer="return=representation") or []


def upsert_rows(table, rows):
    """Idempotent upsert, chunked so a large batch cannot blow the request size."""
    if not rows:
        return 0
    for i in range(0, len(rows), CHUNK):
        _req("POST", table, rows[i:i + CHUNK])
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
    return upsert_rows(TABLE, recs)
