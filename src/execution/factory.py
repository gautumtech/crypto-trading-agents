"""Broker selection.

In paper mode a single simulated broker backs every market, so you get one
unified portfolio. In live mode each market routes to its own real account,
because a crypto exchange balance and an FX margin account are separate pools of
money and must be sized independently.
"""
from __future__ import annotations

import logging

from .base import Broker
from .paper import PaperBroker

log = logging.getLogger(__name__)

_cache: dict[str, Broker] = {}


def get_broker(market: str, live: bool) -> Broker:
    key = f"{market}:{'live' if live else 'paper'}"
    if key in _cache:
        return _cache[key]

    if not live:
        # One shared simulated portfolio across all markets.
        broker = _cache.get("paper:shared")
        if broker is None:
            import os

            # The simulated account's starting balance. Set PAPER_STARTING_CASH
            # in .env to practise with the amount you actually intend to risk.
            cash = float(os.getenv("PAPER_STARTING_CASH", "10000"))
            broker = PaperBroker(starting_cash=cash)
            _cache["paper:shared"] = broker
    elif market == "crypto":
        from .live_crypto import CcxtBroker

        broker = CcxtBroker()
    elif market == "forex":
        from ..config import forex_backend

        if forex_backend() == "mt5":
            from .live_mt5 import Mt5Broker

            broker = Mt5Broker()
        else:
            from .live_forex import OandaBroker

            broker = OandaBroker()
    else:
        raise ValueError(f"no broker for market {market!r}")

    _cache[key] = broker
    return broker


def close_all() -> None:
    for broker in set(_cache.values()):
        broker.close()
    _cache.clear()
