#!/usr/bin/env python3
"""Review published trend calls with research and executable return measures.

The original close-to-close direction score is kept as a research metric. A
separate long-only execution summary enters at the next open, observes A-share
T+1, and deducts a stated round-trip cost. DOWN calls are risk-avoidance notes,
not assumed short positions.

Usage:
    python scripts/review.py --out review.json
"""

import argparse
import json
import sys
import warnings
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from scripts.signal_ledger import _market_of, load_opinions  # noqa: E402
from src.data_providers import fetch_stock_data  # noqa: E402

MIN_EXECUTION_TRADES = 30
MIN_EXECUTION_SESSIONS = 10
ROLLING_DAYS = 10


def _closes(data):
    return data if isinstance(data, pd.Series) else data["close"]


def _exact_index(series, date):
    return series.index.get_indexer([pd.Timestamp(date)])[0]


def _execution(opinion, data, cost_bps):
    """Executable OHLC return; no same-day exit after an A-share purchase."""
    if not isinstance(data, pd.DataFrame) or "open" not in data:
        return {}
    close = data["close"]
    idx = _exact_index(close, opinion["date"])
    entry_idx = idx + 1
    a_share = _market_of(opinion["code"]) == "a_share"
    exit_idx = idx + 2 if a_share else entry_idx
    if idx < 0 or exit_idx >= len(data):
        return {}
    entry = float(data["open"].iloc[entry_idx])
    exit_price = float(data["open"].iloc[exit_idx] if a_share
                       else close.iloc[exit_idx])
    if not (isfinite(entry) and isfinite(exit_price) and entry > 0 and exit_price > 0):
        return {}
    gross = exit_price / entry - 1
    return {
        "entry_date": data.index[entry_idx].strftime("%Y-%m-%d"),
        "exit_date": data.index[exit_idx].strftime("%Y-%m-%d"),
        "gross_return": gross,
        # Long-only: a DOWN call avoids/reduces exposure; it is not a short.
        "net_return": gross - cost_bps / 10000 if opinion["direction"] > 0 else None,
    }


def _execution_summary(calls, bars, cost_bps):
    rows = []
    for o in calls:
        if o["direction"] <= 0 or (o.get("source") or "live") != "live":
            continue
        data = bars.get(o["code"])
        if data is None:
            continue
        result = _execution(o, data, cost_bps)
        if result.get("net_return") is not None:
            result["signal_date"] = o["date"]
            rows.append((_market_of(o["code"]), result))

    def summarize(selected):
        net = [x["net_return"] for x in selected]
        by_date = {}
        for x in selected:
            by_date.setdefault(x["signal_date"], []).append(x["net_return"])
        session_net = [sum(values) / len(values) for _, values in sorted(by_date.items())]
        mean_session = sum(session_net) / len(session_net) if session_net else None
        median_session = median(session_net) if session_net else None
        sample_ready = len(net) >= MIN_EXECUTION_TRADES and len(session_net) >= MIN_EXECUTION_SESSIONS
        session_returns_positive = bool(session_net) and mean_session > 0 and median_session > 0
        return {
            "n": len(selected),
            "mean_gross_return": (sum(x["gross_return"] for x in selected) / len(selected)
                                  if selected else None),
            "mean_net_return": sum(net) / len(net) if net else None,
            "median_net_return": median(net) if net else None,
            "min_net_return": min(net) if net else None,
            "max_net_return": max(net) if net else None,
            "positive_n": sum(x > 0 for x in net),
            # Same-day stock calls are correlated. Give each signal date one
            # equal-weight vote so a large cohort cannot dominate the average.
            "sessions": len(session_net),
            "mean_session_net_return": mean_session,
            "median_session_net_return": median_session,
            "positive_sessions": sum(x > 0 for x in session_net),
            "sample_ready": sample_ready,
            "session_returns_positive": session_returns_positive,
            "research_gate_pass": sample_ready and session_returns_positive,
        }

    trades = [x for _, x in rows]
    return {
        "cost_bps": cost_bps,
        **summarize(trades),
        "by_market": {m: summarize([x for market, x in rows if market == m])
                      for m in sorted({market for market, _ in rows})},
    }


def _research_stats(rows):
    return {
        "n": len(rows),
        "hits": sum(x["hit"] for x in rows),
        "hit_rate": round(sum(x["hit"] for x in rows) / len(rows), 4) if rows else None,
        "mean_actual": (sum(x["actual"] for x in rows) / len(rows)) if rows else None,
    }


def _watchlist_codes():
    """Current watchlist codes, or None when the file cannot be read.

    A symbol dropped from stocks.txt stops getting bars refreshed, so an
    opinion that could not be scored for it can never be scored. Counting
    those as missing data would keep the daily page permanently degraded.
    """
    try:
        from scripts.scan import load_watchlist
        codes = set(load_watchlist())
    except Exception as e:  # the review must never fail over the watchlist
        print(f"  watchlist unavailable: {type(e).__name__}: {str(e)[:60]}",
              file=sys.stderr)
        return None
    return codes or None


def _score_calls(date_calls, bars, cost_bps):
    """Close-to-close research rows for one signal date (exact bar required)."""
    rows, hits = [], 0
    for o in date_calls:
        data = bars.get(o["code"])
        if data is None:
            continue
        s = _closes(data)
        idx = _exact_index(s, o["date"])
        if idx < 0 or idx + 1 >= len(s):
            continue  # exact signal bar and outcome are both required
        ret = float(s.iloc[idx + 1] / s.iloc[idx] - 1)
        if not isfinite(ret):
            continue
        hit = ret != 0 and (ret > 0) == (o["direction"] > 0)
        hits += int(hit)
        row = {"code": o["code"], "predicted": o["direction"],
               "actual": round(ret, 4), "hit": hit,
               "entry_date": None, "exit_date": None,
               "gross_return": None, "net_return": None}
        row.update(_execution(o, data, cost_bps))
        rows.append(row)
    return rows, hits


def build_review(opinions, bars, cost_bps=20, rolling_days=ROLLING_DAYS):
    """Score the latest known session and summarize all executable live calls.

    The latest scorable date keeps the full per-stock detail; the last
    `rolling_days` scorable dates are summarized alongside it, because a
    single day of 40-odd correlated calls says almost nothing on its own.
    """
    calls = [o for o in opinions if o.get("indicator") == "_trend"]
    if not calls:
        return None
    watchlist = _watchlist_codes()
    by_date = {}
    for o in calls:
        by_date.setdefault(o["date"], []).append(o)

    scored = []
    for date in sorted(by_date, reverse=True):
        date_calls = by_date[date]
        rows, hits = _score_calls(date_calls, bars, cost_bps)
        if not rows:
            continue
        scored_codes = {r["code"] for r in rows}
        scored.append({
            "date": date, "rows": rows, "hits": hits, "date_calls": date_calls,
            # Dropped symbols with existing bars remain scorable.
            "unscorable": (sum(1 for o in date_calls
                               if o["code"] not in watchlist
                               and o["code"] not in scored_codes)
                           if watchlist is not None else None),
        })
        if len(scored) >= max(1, rolling_days):
            break
    if not scored:
        return None

    latest = scored[0]
    rows = sorted(latest["rows"], key=lambda r: r["actual"])
    date_calls = latest["date_calls"]
    rolling = [{
        "date": e["date"], "n": len(e["rows"]), "hits": e["hits"],
        "hit_rate": round(e["hits"] / len(e["rows"]), 4),
        "emitted": len(e["date_calls"]), "scored": len(e["rows"]),
        "missing": len(e["date_calls"]) - len(e["rows"]),
        "unscorable": e["unscorable"],
    } for e in scored]
    total_n = sum(x["n"] for x in rolling)
    total_hits = sum(x["hits"] for x in rolling)
    return {
        "date": latest["date"], "n": len(rows), "hits": latest["hits"],
        "hit_rate": round(latest["hits"] / len(rows), 4),
        "emitted": len(date_calls), "scored": len(rows),
        "missing": len(date_calls) - len(rows),
        "unscorable": latest["unscorable"],
        "by_direction": {
            side: _research_stats([x for x in rows if x["predicted"] == direction])
            for side, direction in (("UP", 1), ("DOWN", -1))
        },
        "by_market": {
            market: _research_stats([x for x in rows
                                     if _market_of(x["code"]) == market])
            for market in sorted({_market_of(x["code"]) for x in rows})
        },
        "execution": _execution_summary(calls, bars, cost_bps),
        "rolling": rolling,
        "rolling_summary": {
            "days": len(rolling), "n": total_n, "hits": total_hits,
            "hit_rate": round(total_hits / total_n, 4) if total_n else None,
            "emitted": sum(x["emitted"] for x in rolling),
            "scored": sum(x["scored"] for x in rolling),
            "missing": sum(x["missing"] for x in rolling),
            "unscorable": (sum(x["unscorable"] or 0 for x in rolling)
                            if watchlist is not None else None),
        },
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--cost-bps", type=int, default=20,
                    help="round-trip cost deducted from executable long returns")
    args = ap.parse_args()

    opinions = load_opinions(indicator="_trend")
    calls = [o for o in opinions if o.get("indicator") == "_trend"]
    bars = {}
    for c in sorted({o["code"] for o in calls}):
        try:
            df = fetch_stock_data(c, days=args.days)
            if df is None or df.empty:
                continue
            idx = pd.to_datetime(df["date"]).dt.normalize()
            columns = [c for c in ("open", "close") if c in df]
            frame = df[columns].copy()
            frame.index = idx
            frame = frame[~frame.index.duplicated(keep="last")].sort_index()
            bars[c] = frame if "open" in frame else frame["close"]
        except Exception as e:
            print(f"  skip {c}: {str(e)[:60]}", file=sys.stderr)
    review = build_review(opinions, bars, cost_bps=args.cost_bps)
    cst = timezone(timedelta(hours=8))
    payload = {"generated": datetime.now(cst).strftime("%Y-%m-%d %H:%M"), "review": review}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    if review:
        print(f"review written: {review['date']} {review['hits']}/{review['n']} "
              f"= {review['hit_rate']:.1%}; coverage {review['scored']}/{review['emitted']}")
    else:
        print("review written: no scorable calls yet")


if __name__ == "__main__":
    main()
