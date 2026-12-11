"""Crypto Fear & Greed index from alternative.me.

Free, no API key. A crude but genuinely useful contrarian gauge: readings in the
extremes have historically marked local turning points more often than the
middle of the range does.

Returns None on any failure - sentiment is a nice-to-have, never a reason to
lose a trading cycle.
"""
from __future__ import annotations

import logging
import time

import requests

log = logging.getLogger(__name__)

URL = "https://api.alternative.me/fng/"

#: The index only updates daily, so caching avoids pointless requests.
_CACHE_TTL_SECONDS = 1800
_cache: tuple[float, dict | None] = (0.0, None)


def fetch_fear_greed(timeout: float = 10.0) -> dict | None:
    """Return {'value': int, 'label': str, 'interpretation': str} or None."""
    global _cache

    cached_at, cached = _cache
    if cached is not None and time.time() - cached_at < _CACHE_TTL_SECONDS:
        return cached

    try:
        resp = requests.get(URL, params={"limit": 1}, timeout=timeout)
        resp.raise_for_status()
        rows = resp.json().get("data") or []
        if not rows:
            return None

        value = int(rows[0]["value"])
        result = {
            "value": value,
            "label": rows[0].get("value_classification", "unknown"),
            "interpretation": _interpret(value),
        }
        _cache = (time.time(), result)
        return result
    except Exception as exc:  # noqa: BLE001 - never break a cycle over sentiment
        log.warning("fear & greed index unavailable (%s)", exc)
        return None


def _interpret(value: int) -> str:
    if value <= 20:
        return "extreme fear - historically closer to local bottoms than tops"
    if value <= 40:
        return "fear - sellers in control, but not capitulation"
    if value <= 60:
        return "neutral - no strong crowd positioning signal"
    if value <= 80:
        return "greed - crowd is leaning long, chasing risk rises"
    return "extreme greed - historically closer to local tops than bottoms"
