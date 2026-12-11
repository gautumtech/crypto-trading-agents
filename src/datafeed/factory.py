"""Lazily construct and cache one data provider per market type."""
from __future__ import annotations

from .base import MarketDataProvider

_cache: dict[str, MarketDataProvider] = {}


def get_provider(market: str) -> MarketDataProvider:
    if market in _cache:
        return _cache[market]

    if market == "crypto":
        from .crypto import CcxtDataProvider

        provider: MarketDataProvider = CcxtDataProvider()
    elif market == "forex":
        from ..config import forex_backend

        if forex_backend() == "mt5":
            from .mt5 import Mt5DataProvider

            provider = Mt5DataProvider()
        else:
            from .forex import OandaDataProvider

            provider = OandaDataProvider()
    else:
        raise ValueError(f"no data provider for market {market!r}")

    _cache[market] = provider
    return provider


def close_all() -> None:
    for provider in _cache.values():
        provider.close()
    _cache.clear()
