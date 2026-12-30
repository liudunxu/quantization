"""No-key FRED official US macro observations for forward-only LLM context."""

import csv
import hashlib
import io
import json
import urllib.request
from datetime import datetime, timedelta, timezone

from src.data_providers.api_cache import cached_json
from src.utils.config import get_config

_CST = timezone(timedelta(hours=8))
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def _fetch_series(item):
    series_id = item["id"]
    request = urllib.request.Request(URL.format(series_id=series_id))
    with urllib.request.urlopen(request, timeout=20) as response:
        text = response.read().decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise ValueError(f"empty FRED series {series_id}")
    value_key = series_id if series_id in rows[0] else next(
        key for key in rows[0] if key != "observation_date"
    )
    values = []
    for row in rows:
        try:
            value = float(row.get(value_key) or "")
        except ValueError:
            continue
        values.append((row.get("observation_date") or row.get("DATE"), value))
    if not values:
        raise ValueError(f"no numeric FRED observations for {series_id}")
    result = {
        "series_id": series_id, "name": item["name"], "unit": item.get("unit") or "",
        "observation_date": values[-1][0], "value": values[-1][1],
        "previous_observation_date": values[-2][0] if len(values) > 1 else None,
        "previous_value": values[-2][1] if len(values) > 1 else None,
        "source": "FRED", "source_url": URL.format(series_id=series_id),
        "fetched_at": datetime.now(_CST).isoformat(timespec="minutes"),
        "vintage": "current_value_not_historical_vintage",
    }
    if len(values) > 1:
        result["change"] = round(values[-1][1] - values[-2][1], 6)
    if item.get("yoy") and len(values) >= 13 and values[-13][1]:
        result["yoy_pct"] = round((values[-1][1] / values[-13][1] - 1) * 100, 4)
    return result


def fetch_macro_indicators():
    items = (get_config().get("fred_macro", {}) or {}).get("series") or []
    output = []
    day = datetime.now(_CST).strftime("%Y-%m-%d")
    for item in items:
        try:
            config_hash = hashlib.sha256(
                json.dumps(item, sort_keys=True).encode(),
            ).hexdigest()[:12]
            payload = cached_json(
                "fred-macro", f"{item['id']}:{day}:{config_hash}", 24 * 3600,
                lambda item=item: _fetch_series(item),
                cache_when=lambda value: bool(value and value.get("observation_date")),
            )
            if payload:
                output.append(payload)
        except Exception:
            continue
    return output
