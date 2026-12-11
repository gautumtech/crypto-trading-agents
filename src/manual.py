"""Manual, user-directed trades.

The committee decides on its own schedule; this is the override for when *you*
want a specific position. It bypasses the agents and the strategy gate - you
have already decided - but it still goes through the real broker, attaches a
stop and target, and writes the same journal line, so a manual trade is scored
and displayed exactly like an automated one.

It does NOT bypass the venue's own limits: a live forex order below the broker's
minimum lot is still refused by the broker, with its own explanation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from . import indicators, journal
from .config import Settings
from .datafeed import factory as data_factory
from .execution import factory as broker_factory
from .execution.base import OrderResult

log = logging.getLogger(__name__)


@dataclass
class ManualPlan:
    symbol: str
    market: str
    side: str          # "buy" | "sell"
    notional: float
    price: float
    quantity: float
    stop_loss: float
    take_profit: float


def _infer(symbol: str, settings: Settings) -> tuple[str, str]:
    """Market and timeframe for a symbol, from the watchlist if it is there."""
    for inst in settings.watchlist:
        if inst.symbol == symbol:
            return inst.market, inst.timeframe
    # Not watched: guess from the naming convention.
    if "_" in symbol:
        return "forex", "H1"
    return "crypto", "1h"


def build_plan(symbol: str, side: str, notional: float,
               settings: Settings) -> ManualPlan:
    """Price the trade and derive a stop and target, without placing anything."""
    side = side.lower()
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    if notional <= 0:
        raise ValueError("notional must be positive")

    market, timeframe = _infer(symbol, settings)
    provider = data_factory.get_provider(market)
    price = provider.fetch_price(symbol)

    # ATR gives a stop that fits the instrument's own volatility; fall back to
    # a flat 0.5% if history is too short to compute it.
    try:
        snap = indicators.snapshot(
            provider.fetch_ohlcv(symbol, timeframe, settings.lookback)
        )
        atr = snap.get("atr_14") or price * 0.005
    except Exception:  # noqa: BLE001 - pricing already succeeded; stop is best-effort
        atr = price * 0.005

    stop_dist = atr * settings.risk.stop_loss_atr_mult
    target_dist = atr * settings.risk.take_profit_atr_mult
    if side == "buy":
        stop, target = price - stop_dist, price + target_dist
    else:  # a short is protected ABOVE and takes profit BELOW
        stop, target = price + stop_dist, price - target_dist

    return ManualPlan(
        symbol=symbol, market=market, side=side, notional=notional,
        price=price, quantity=notional / price,
        stop_loss=round(stop, 8), take_profit=round(target, 8),
    )


def close(symbol: str, settings: Settings) -> dict:
    """Close an open position now, at the current price.

    Paper only. If the price feed is down (e.g. MT5 offline), the position is
    closed at its entry price so it can always be unstuck - the realised P&L is
    then just the fees, and the caller is told the fallback was used.
    """
    from .execution.paper import PaperBroker

    market, _ = _infer(symbol, settings)
    broker = broker_factory.get_broker(market, settings.live)
    positions = broker.get_positions()
    if symbol not in positions:
        return {"ok": False, "symbol": symbol,
                "message": f"no open position in {symbol}"}

    if not isinstance(broker, PaperBroker):
        return {"ok": False, "symbol": symbol,
                "message": ("manual close is only wired for paper mode; close a "
                            "live position in the venue or let its stop/target hit")}

    pos = positions[symbol]
    priced_at_entry = False
    try:
        price = data_factory.get_provider(market).fetch_price(symbol)
    except Exception:  # noqa: BLE001 - feed down; fall back so it can still close
        price = pos.entry_price
        priced_at_entry = True

    pnl = broker.close_position(symbol, price, reason="manual")
    journal.record({
        "symbol": symbol, "market": market, "mode": settings.mode,
        "venue": broker.name, "price": price, "manual": True,
        "decision": {"action": "close", "confidence": 1.0, "position_pct": None,
                     "stop_loss": None, "take_profit": None,
                     "rationale": "Manual close by the user.", "dissent": ""},
        "guard": {"approved": True, "position_pct": None,
                  "reasons": ["manual close"]},
        "order": {"ok": True, "symbol": symbol, "side": "close",
                  "quantity": pos.quantity, "price": price, "pnl": pnl},
    })
    return {"ok": True, "symbol": symbol, "price": price, "pnl": pnl,
            "side": pos.side, "quantity": pos.quantity,
            "priced_at_entry": priced_at_entry}


def place(symbol: str, side: str, notional: float, settings: Settings,
          *, dry_run: bool = False) -> tuple[ManualPlan, OrderResult | None]:
    """Build and (unless dry_run) submit a manual order."""
    plan = build_plan(symbol, side, notional, settings)
    broker = broker_factory.get_broker(plan.market, settings.live)

    if dry_run:
        return plan, None

    order = broker.place_order(
        plan.symbol, plan.side, plan.quantity,
        price=plan.price, stop_loss=plan.stop_loss, take_profit=plan.take_profit,
    )

    journal.record({
        "symbol": plan.symbol,
        "market": plan.market,
        "mode": settings.mode,
        "venue": broker.name,
        "price": plan.price,
        "manual": True,
        "decision": {
            "action": plan.side,
            "confidence": 1.0,
            "position_pct": None,
            "stop_loss": plan.stop_loss,
            "take_profit": plan.take_profit,
            "rationale": "Manual trade placed by the user.",
            "dissent": "",
        },
        "guard": {"approved": bool(order.ok), "position_pct": None,
                  "reasons": ["manual override"]},
        "order": vars(order) if order else None,
    })
    return plan, order
