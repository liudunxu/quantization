#!/usr/bin/env python3
"""Persistent signal-opinion ledger + measured hit rates.

Opinions are append-only and immutable: one row per (date, code, indicator,
direction), stored in the Supabase `opinions` table. Without Supabase credentials
the same rows fall back to a local JSONL file, which the repo no longer tracks.
Hit rates are derived, recomputed each run from the ledger plus price history —
nothing else needs to be persisted.

Commands:
    record   --signals signals.json          append today's emitted opinions
    backfill --days 250 --max-stocks 60      seed history by replaying the rules
             --market hk --purge                re-do one market's replay rows
    stats    --out signal_stats.json         evaluate completed windows, aggregate
             --live-only                      daily fast path: live rows only
             --source shadow                  decision-model research rows only
    migrate  --source live                    re-seed Supabase from a local JSONL

A rule's replayed output is deterministic research, not proof of what was
actually emitted that day. Live and replay evidence are aggregated separately.
The legacy pooled indicators remain in the JSON for backward compatibility.

Scoring follows the borrowed contract: the direction must match and the forward
return must be non-zero (a zero return is a miss). Dated buckets publish a rate
only once they have >= MIN_SAMPLES evaluated opinions across >= MIN_SESSIONS
signal dates (undated legacy buckets need only MIN_SAMPLES opinions); otherwise
only the count is shown.
"""

import argparse
import json
import os
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from src.data_providers import fetch_stock_data  # noqa: E402
from src.predictors.indicator_guide import INDICATORS  # noqa: E402

ROOT = Path(__file__).parent.parent
LEDGER = ROOT / "ledger" / "signal_opinions.jsonl"
HORIZONS = (1, 5, 10, 20)
MIN_SAMPLES = 30
MIN_SESSIONS = 10
WARMUP = 60


def _use_supabase():
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY"))


def _read_file(path=LEDGER):
    """Every opinion in the JSONL file, ignoring the configured backend."""
    if not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def load_opinions(path=LEDGER, indicator=None, source=None):
    """All opinions, optionally narrowed to one indicator and source.

    The Supabase backend filters server-side: the table holds 100k+ rows and
    review.py only needs the `_trend` rows; daily stats only need live rows.
    """
    if _use_supabase():
        from src.data_providers.supabase_store import get_rows
        q = "?order=date.asc"
        if indicator:
            q += f"&indicator=eq.{indicator}"
        if source:
            q += f"&source=eq.{source}"
        return get_rows("opinions", q)
    out = _read_file(path)
    if indicator is not None:
        out = [o for o in out if o.get("indicator") == indicator]
    if source is not None:
        out = [o for o in out if (o.get("source") or "unknown") == source]
    return out


def _new_records(records, path=LEDGER):
    """Records whose (date, code, indicator) key is not stored yet."""
    if _use_supabase():
        from src.data_providers.supabase_store import get_rows
        # Only the dates being written need checking. Loading all 100k+ rows
        # just to dedup today's handful was wasteful — and before pagination
        # was fixed it only saw 1000 rows, so dedup silently failed.
        seen = set()
        for d in sorted({r["date"] for r in records}):
            for o in get_rows("opinions", f"?date=eq.{d}"):
                seen.add((o["date"], o["code"], o["indicator"]))
    else:
        seen = {(o["date"], o["code"], o["indicator"]) for o in _read_file(path)}
    return [r for r in records
            if (r["date"], r["code"], r["indicator"]) not in seen]


def append_opinions(records, path=LEDGER):
    """Append only unseen (date, code, indicator) keys; opinions are immutable."""
    if not records:
        return 0
    new = _new_records(records, path)
    if not new:
        return 0
    if _use_supabase():
        from src.data_providers.supabase_store import upsert_rows
        return upsert_rows("opinions", new)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(new)


def opinions_from_signals(rows):
    out = []
    for r in rows:
        date = r.get("prediction_date") or ""
        code = r.get("stock_code") or ""
        if not date or not code:
            continue
        for side, direction in (("bullish_details", 1), ("bearish_details", -1)):
            for d in r.get(side) or []:
                if d.get("key"):
                    out.append({"date": date, "code": code, "indicator": d["key"],
                                "direction": direction, "source": "live"})
        # The page's headline call, so the daily review scores what was actually
        # published. A-shares publish the per-stock rule's direction, not MA50,
        # so prefer the published direction and only fall back to trend_ma50.
        pub = (r.get("direction") or "").upper()
        if pub in ("UP", "DOWN"):
            out.append({"date": date, "code": code, "indicator": "_trend",
                        "direction": 1 if pub == "UP" else -1, "source": "live"})
        elif not pub and r.get("trend_ma50") in ("up", "down"):
            out.append({"date": date, "code": code, "indicator": "_trend",
                        "direction": 1 if r["trend_ma50"] == "up" else -1,
                        "source": "live"})
    return out


def _wilson_rate(p, n):
    """95% Wilson interval for a rate observed over n independent trials."""
    if not n:
        return None
    z = 1.959963984540054
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _wilson_ci(hits, n):
    """95% Wilson score interval for a binomial hit rate."""
    return _wilson_rate(hits / n, n) if n else None


def _cluster_ci95(by_date):
    """CR1 cluster-robust 95% interval for the pooled hit rate.

    Cluster d contributes score u_d = hits_d - p * n_d. Scaling sum(u_d^2)
    by G/(G-1) / N^2 estimates the variance of a correlated ratio, so the
    interval widens when signal dates disagree with one another instead of
    treating every opinion on a date as an independent Bernoulli draw.
    """
    clusters = [(hits, n) for hits, n in by_date.values() if n > 0]
    g = len(clusters)
    total = sum(n for _, n in clusters)
    if g < 2 or total <= 0:
        return None
    p = sum(hits for hits, _ in clusters) / total
    z = 1.959963984540054
    meat = sum((hits - p * n) ** 2 for hits, n in clusters) * g / (g - 1)
    se = (meat / (total * total)) ** 0.5
    return [round(max(0.0, p - z * se), 4), round(min(1.0, p + z * se), 4)]


def aggregate(records, min_samples=MIN_SAMPLES, min_sessions=MIN_SESSIONS):
    """records: iterable of (indicator, horizon, direction, forward_return[, date[, code]]).

    When signal dates are present, both the publication gate and the interval
    respect same-day correlation: a bucket publishes only with >= min_samples
    opinions AND >= min_sessions distinct dates (min_sessions=None disables the
    date gate), and its interval is the CR1 cluster-robust interval from
    _cluster_ci95. Without dates it falls back to the per-opinion Wilson interval
    and the opinion-count gate alone.
    """
    buckets = {}
    for rec in records:
        key, h, direction, ret = rec[:4]
        date = rec[4] if len(rec) > 4 else None
        b = buckets.setdefault((key, h), {"n": 0, "hit": 0, "up": 0, "down": 0,
                                         "dates": set(), "by_date": {}})
        b["n"] += 1
        if ret > 0:
            b["up"] += 1
        elif ret < 0:
            b["down"] += 1
        hit = ret != 0 and (ret > 0) == (direction > 0)
        if hit:
            b["hit"] += 1
        if date is not None:
            b["dates"].add(date)
            day = b["by_date"].setdefault(date, [0, 0])
            day[1] += 1
            if hit:
                day[0] += 1
    out = {}
    for (key, h), b in buckets.items():
        entry = out.setdefault(key, {"name": INDICATORS.get(key, {}).get("name", key),
                                     "importance": INDICATORS.get(key, {}).get("importance")})
        sessions = len(b["dates"])
        enough = b["n"] >= min_samples and (
            not sessions or min_sessions is None or sessions >= min_sessions
        )
        hit_raw = b["hit"] / b["n"]
        up_raw = b["up"] / b["n"]
        down_raw = b["down"] / b["n"]
        best_raw = max(up_raw, down_raw)
        hit_rate = round(hit_raw, 4) if enough else None
        baseline_up = round(up_raw, 4) if enough else None
        baseline_down = round(down_raw, 4) if enough else None
        best_baseline = round(best_raw, 4) if enough else None
        if not enough:
            ci = None
        elif b["by_date"]:
            ci = _cluster_ci95(b["by_date"])
        else:
            ci = _wilson_ci(b["hit"], b["n"])
        entry[f"h{h}"] = {
            "n": b["n"],
            "sessions": sessions or None,
            "hit_rate": hit_rate,
            "hit_rate_ci95": ci,
            "baseline_up": baseline_up,
            "baseline_down": baseline_down,
            "best_baseline": best_baseline,
            "edge_vs_best_baseline": (round(hit_raw - best_raw, 4)
                                      if enough else None),
        }
    return out


def evaluate(opinions, closes, horizons=HORIZONS):
    """closes: {code: Series indexed by normalized date}. Yields scored records."""
    for o in opinions:
        s = closes.get(o["code"])
        if s is None:
            continue
        idx = s.index.get_indexer([pd.Timestamp(o["date"])])[0]
        if idx < 0:
            continue
        for h in horizons:
            if idx + h < len(s):
                ret = float(s.iloc[idx + h] / s.iloc[idx] - 1)
                if pd.notna(ret):
                    yield o["indicator"], h, o["direction"], ret, o["date"], o["code"]


def cmd_record(args):
    from scripts.build_report import load_rows
    rows = load_rows(args.signals)
    n = append_opinions(opinions_from_signals(rows))
    print(f"recorded {n} new opinions ({len(rows)} signals)")


def _market_of(code):
    if code.endswith(".HK"):
        return "hk"
    if code.endswith((".SH", ".SZ")):
        return "a_share"
    return "us"


def cmd_backfill(args):
    from scripts.scan import load_watchlist
    codes = load_watchlist()
    if args.market == "all":
        codes = codes[:args.max_stocks]
    else:
        # An explicit market filter is not truncated by the max-stocks cap,
        # which exists only to bound a full-universe run.
        codes = [c for c in codes if _market_of(c) == args.market]
    print(f"backfill codes: {len(codes)} (market={args.market})")
    if args.purge:
        if not _use_supabase():
            raise SystemExit("--purge needs Supabase credentials")
        from src.data_providers.supabase_store import delete_rows
        purged = 0
        for c in codes:
            # Derived rows only: live opinions are what was actually emitted.
            n = len(delete_rows("opinions", f"?code=eq.{c}&source=eq.replay"))
            purged += n
            print(f"  purged {c}: {n}")
        print(f"purged {purged} replay opinions")
    from src.features.technical import TechnicalFeatures
    from src.predictors.technical_signals import TechnicalSignalGenerator
    tech, gen = TechnicalFeatures(), TechnicalSignalGenerator()
    records = []
    for c in codes:
        try:
            raw = fetch_stock_data(c, days=args.days)
            if raw is None or len(raw) < WARMUP + max(HORIZONS) + 20:
                continue
            feat = tech.extract(c, days=args.days, _preloaded_data=raw)
            if feat.empty or "close" not in feat.columns:
                continue
            feat = feat.reset_index(drop=True)
            dates = pd.to_datetime(feat["date"]).dt.strftime("%Y-%m-%d")
            for i in range(WARMUP, len(feat) - max(HORIZONS)):
                res = gen.analyze(feat.iloc[:i + 1])
                for side, direction in (("bullish_details", 1), ("bearish_details", -1)):
                    for d in res.get(side, []):
                        records.append({"date": dates.iloc[i], "code": c,
                                        "indicator": d["key"], "direction": direction,
                                        "source": "replay"})
        except Exception as e:
            print(f"  skip {c}: {type(e).__name__}: {str(e)[:60]}", file=sys.stderr)
    n = append_opinions(records)
    print(f"backfilled {n} opinions from {len(records)} replayed")


def cmd_migrate(args):
    """Push the repo's JSONL history into Supabase (one-off backend cutover).

    The Supabase ledger went live without migrating the existing file, so the
    online hit rates and the daily review only ever saw the days recorded after
    the cutover. Only unseen (date, code, indicator) keys are written, so
    re-running is a no-op and a stored opinion is never overwritten.
    """
    if not _use_supabase():
        raise SystemExit("SUPABASE_URL / SUPABASE_KEY not set; nothing to migrate to")
    records = _read_file(args.path)
    if args.source != "all":
        records = [r for r in records
                   if (r.get("source") or "unknown") == args.source]
    records = [r for r in records
               if r.get("date") and r.get("code") and r.get("indicator")]
    dates = sorted({r["date"] for r in records})
    span = f"{dates[0]}..{dates[-1]}" if dates else "-"
    print(f"file rows: {len(records)} (source={args.source}, "
          f"dates={len(dates)}, {span})")
    new = _new_records(records, args.path)
    print(f"not yet in Supabase: {len(new)}")
    if args.dry_run or not new:
        return
    from src.data_providers.supabase_store import upsert_rows
    print(f"migrated {upsert_rows('opinions', new)} opinions")


REGIME_MARKETS = {"A股": "a_share", "港股": "hk", "美股": "us"}


def _regime_by_date():
    """(date, market) -> 'bull'/'bear' from the stored daily regime snapshots."""
    if not _use_supabase():
        return {}
    try:
        from src.data_providers.supabase_store import get_rows
        rows = get_rows("snapshots", "?kind=eq.regime&select=date,payload&order=date.asc")
    except Exception as e:  # a diagnostics enrichment must not kill the stats step
        print(f"  regime snapshots unavailable: {type(e).__name__}: {str(e)[:60]}",
              file=sys.stderr)
        return {}
    out = {}
    for row in rows:
        for name, m in ((row.get("payload") or {}).get("markets") or {}).items():
            if m.get("regime") in ("bull", "bear"):
                out[(row["date"], REGIME_MARKETS.get(name))] = m["regime"]
    return out


def by_market_regime(records, regimes, indicator="_trend", horizon=1,
                     min_samples=MIN_SAMPLES, min_sessions=MIN_SESSIONS):
    """Headline accuracy split by market and by that day's basket regime.

    The published direction is one call per stock per day, so the useful
    question is whether it works in one market or in one regime, not overall.
    """
    tagged = []
    for key, h, direction, ret, date, code in records:
        if key != indicator or h != horizon:
            continue
        market = _market_of(code)
        for label in ("all", regimes.get((date, market), "unknown")):
            tagged.append((f"{market}|{label}", h, direction, ret, date))
    out = {}
    for key, entry in aggregate(tagged, min_samples, min_sessions=min_sessions).items():
        market, label = key.split("|")
        out.setdefault(market, {})[label] = entry[f"h{horizon}"]
    return out


def cmd_stats(args):
    live_only = getattr(args, "live_only", False)
    source = getattr(args, "source", None) or ("live" if live_only else None)
    opinions = load_opinions(source=source) if source else load_opinions()
    if not opinions:
        print("ledger empty; run record/backfill first", file=sys.stderr)
        Path(args.out).write_text(json.dumps({"indicators": {}}, ensure_ascii=False),
                                  encoding="utf-8")
        return
    closes = {}
    for c in sorted({o["code"] for o in opinions}):
        try:
            df = fetch_stock_data(c, days=args.days)
            if df is None or df.empty:
                continue
            s = df.set_index(pd.to_datetime(df["date"]))["close"].astype(float)
            closes[c] = s[~s.index.duplicated(keep="last")].sort_index()
        except Exception as e:
            print(f"  skip {c}: {str(e)[:60]}", file=sys.stderr)
    records = list(evaluate(opinions, closes))
    stats = aggregate(records)
    if source:
        live_stats = stats if source == "live" else {}
    else:
        live_opinions = [o for o in opinions if (o.get("source") or "unknown") == "live"]
        live_stats = aggregate(evaluate(live_opinions, closes))
    split = by_market_regime(records, _regime_by_date())
    cst = timezone(timedelta(hours=8))
    # Replayed opinions are recomputed from today's data, not what was emitted
    # live that day — publish the split so the page can say so.
    sources = {}
    for o in opinions:
        s = o.get("source") or "unknown"
        sources[s] = sources.get(s, 0) + 1
    Path(args.out).write_text(json.dumps({
        "generated": datetime.now(cst).strftime("%Y-%m-%d %H:%M"),
        "min_samples": MIN_SAMPLES, "min_sessions": MIN_SESSIONS,
        "horizons": list(HORIZONS),
        "scope": source or "all",
        "opinions": len(opinions), "sources": sources, "indicators": stats,
        "live_indicators": live_stats, "by_market_regime": split,
    }, ensure_ascii=False), encoding="utf-8")
    print(f"stats written: {args.out} ({len(stats)} indicators, {len(opinions)} opinions)")
    published = {m: {k: v["hit_rate"] for k, v in d.items() if v.get("hit_rate") is not None}
                 for m, d in split.items()}
    print(f"_trend h1 by market/regime: {json.dumps(published, ensure_ascii=False)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("record")
    p.add_argument("--signals", required=True)
    p = sub.add_parser("backfill")
    p.add_argument("--days", type=int, default=250)
    p.add_argument("--max-stocks", type=int, default=60)
    p.add_argument("--market", choices=("all", "a_share", "hk", "us"), default="all")
    p.add_argument("--purge", action="store_true",
                   help="delete this market's replay rows first; live rows are kept")
    p = sub.add_parser("stats")
    p.add_argument("--out", required=True)
    p.add_argument("--days", type=int, default=400)
    p.add_argument("--live-only", action="store_true",
                   help="skip replay rows; daily reports use this faster live-only scope")
    p.add_argument("--source", choices=("live", "replay", "shadow"),
                   help="score only one opinion source")
    p = sub.add_parser("migrate")
    p.add_argument("--source", choices=("live", "replay", "all"), default="live")
    p.add_argument("--path", default=str(LEDGER))
    p.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    {"record": cmd_record, "backfill": cmd_backfill, "stats": cmd_stats,
     "migrate": cmd_migrate}[args.cmd](args)


if __name__ == "__main__":
    main()
