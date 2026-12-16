"""Optional Supabase read-through cache for JSON API responses."""

import logging
import os
import urllib.parse
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)


def _configured():
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY"))


def _read(provider, cache_key):
    from .supabase_store import get_rows

    provider_filter = urllib.parse.quote(provider, safe="")
    key_filter = urllib.parse.quote(cache_key, safe="")
    rows = get_rows(
        "api_cache",
        f"?provider=eq.{provider_filter}&cache_key=eq.{key_filter}"
        "&select=payload,expires_at&limit=1",
    )
    if not rows:
        return None
    expires = datetime.fromisoformat(rows[0]["expires_at"].replace("Z", "+00:00"))
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if expires <= datetime.now(timezone.utc):
        return None
    return rows[0]["payload"]


def cached_json(provider, cache_key, ttl_seconds, fetch, cache_when=None):
    """Return a fresh cached payload, or fetch and optionally persist it."""
    if not _configured():
        return fetch()
    try:
        cached = _read(provider, cache_key)
        if cached is not None:
            return cached
    except Exception as e:
        logger.warning("api_cache read %s failed: %s: %s", provider, type(e).__name__, e)

    payload = fetch()
    if cache_when is not None and not cache_when(payload):
        return payload
    try:
        from .supabase_store import upsert_rows

        now = datetime.now(timezone.utc)
        upsert_rows("api_cache", [{
            "provider": provider,
            "cache_key": cache_key,
            "payload": payload,
            "fetched_at": now.isoformat(),
            "expires_at": (now + timedelta(seconds=ttl_seconds)).isoformat(),
        }], on_conflict="provider,cache_key")
    except Exception as e:
        logger.warning("api_cache write %s failed: %s: %s", provider, type(e).__name__, e)
    return payload
