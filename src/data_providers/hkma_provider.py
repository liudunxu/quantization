"""Hong Kong Monetary Authority daily interbank liquidity open API."""

from datetime import datetime, timedelta, timezone

import requests

from .api_cache import cached_json

API = ("https://api.hkma.gov.hk/public/market-data-and-statistics/"
       "daily-monetary-statistics/daily-figures-interbank-liquidity")


def _fetch_liquidity():
    response = requests.get(API, params={"pagesize": 2}, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if not (payload.get("header") or {}).get("success"):
        raise RuntimeError(f"HKMA error: {(payload.get('header') or {}).get('err_msg')}")
    records = (payload.get("result") or {}).get("records") or []
    if not records:
        raise RuntimeError("HKMA returned no liquidity records")
    latest = records[0]
    previous = records[1] if len(records) > 1 else {}

    def number(row, key):
        value = row.get(key)
        return float(value) if value is not None else None

    hibor_1m = number(latest, "hibor_fixing_1m")
    previous_hibor = number(previous, "hibor_fixing_1m")
    balance = number(latest, "closing_balance")
    previous_balance = number(previous, "closing_balance")
    return {
        "data_date": latest["end_of_date"],
        "hibor_overnight": number(latest, "hibor_overnight"),
        "hibor_1m": hibor_1m,
        "hibor_1m_change": (hibor_1m - previous_hibor
                            if hibor_1m is not None and previous_hibor is not None else None),
        "base_rate": number(latest, "disc_win_base_rate"),
        "aggregate_balance_hkd_mn": balance,
        "aggregate_balance_change_hkd_mn": (balance - previous_balance
                                             if balance is not None and previous_balance is not None
                                             else None),
    }


def fetch_liquidity():
    day = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
    return cached_json("hkma", f"interbank-liquidity:{day}", 24 * 3600, _fetch_liquidity)
