"""Simulated broker.

Holds a JSON-backed portfolio on disk so paper runs survive restarts and can be
compared against live behaviour. Stops and targets are evaluated on every
`mark_to_market` call, which the engine invokes once per cycle.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from ..config import STATE_DIR
from .base import Broker, OrderResult, Position

log = logging.getLogger(__name__)

DEFAULT_STARTING_CASH = 10_000.0
# Charged on both entry and exit, roughly a retail taker fee.
FEE_RATE = 0.001
# Simulated adverse fill, in fractions of price.
SLIPPAGE = 0.0005


class PaperBroker(Broker):
    name = "paper"
    is_live = False

    def __init__(self, starting_cash: float = DEFAULT_STARTING_CASH,
                 state_file: Path | None = None):
        self.state_file = state_file or STATE_DIR / "paper_portfolio.json"
        self.cash = starting_cash
        self.positions: dict[str, Position] = {}
        self.realised_pnl = 0.0
        self.history: list[dict] = []
        self._load()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def reload_if_changed(self) -> None:
        """Re-read the portfolio file when another process has written it.

        The broker is cached in memory per process, but the file on disk is the
        real source of truth - a trade placed by the CLI, or by a `run` loop in
        another process, lands there. A reader (the dashboard) calls this before
        reporting so it never shows stale state. Safe because every write saves
        immediately, so disk is always at least as fresh as memory.
        """
        try:
            mtime = self.state_file.stat().st_mtime
        except OSError:
            return
        if mtime != getattr(self, "_mtime", None):
            self._load()
            self._mtime = mtime

    def _load(self) -> None:
        if not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("could not read %s (%s) - starting fresh", self.state_file, exc)
            return

        self.cash = data.get("cash", self.cash)
        self.realised_pnl = data.get("realised_pnl", 0.0)
        self.history = data.get("history", [])
        self.positions = {
            sym: Position(**p) for sym, p in (data.get("positions") or {}).items()
        }
        log.info(
            "paper portfolio restored: cash=%.2f, %d open position(s)",
            self.cash,
            len(self.positions),
        )

    def _save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cash": self.cash,
            "realised_pnl": self.realised_pnl,
            "positions": {s: vars(p) for s, p in self.positions.items()},
            # Keep the journal bounded so the file cannot grow without limit.
            "history": self.history[-500:],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.state_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ #
    # Broker interface
    # ------------------------------------------------------------------ #
    def get_equity(self, prices: dict[str, float] | None = None) -> float:
        prices = prices or {}
        unrealised = sum(
            p.unrealised_pnl(prices[s]) for s, p in self.positions.items() if s in prices
        )
        held = sum(
            p.notional(p.entry_price) for p in self.positions.values()
        )
        return self.cash + held + unrealised

    def get_positions(self) -> dict[str, Position]:
        return dict(self.positions)

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        *,
        price: float,
        stop_loss: float | None = None,
        take_profit: float | None = None,
    ) -> OrderResult:
        if quantity <= 0:
            return OrderResult(False, symbol, side, 0, message="quantity must be positive")

        # Fills are never at the mid: push the price against us.
        fill = price * (1 + SLIPPAGE) if side == "buy" else price * (1 - SLIPPAGE)
        notional = fill * quantity
        fee = notional * FEE_RATE

        if notional + fee > self.cash:
            return OrderResult(
                False, symbol, side, quantity,
                message=f"insufficient cash: need {notional + fee:.2f}, have {self.cash:.2f}",
            )

        self.cash -= notional + fee
        self.realised_pnl -= fee
        self.positions[symbol] = Position(
            symbol=symbol,
            side="long" if side == "buy" else "short",
            quantity=quantity,
            entry_price=fill,
            stop_loss=stop_loss,
            take_profit=take_profit,
            opened_at=datetime.now(timezone.utc).isoformat(),
        )
        self.history.append(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event": "open",
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "price": fill,
                "fee": fee,
            }
        )
        self._save()
        log.info("PAPER FILL %s %s %.8f @ %.6f", side.upper(), symbol, quantity, fill)
        return OrderResult(
            True, symbol, side, quantity, price=fill,
            order_id=f"paper-{len(self.history)}", message="simulated fill",
        )

    # ------------------------------------------------------------------ #
    # Position management
    # ------------------------------------------------------------------ #
    def close_position(self, symbol: str, price: float, reason: str) -> float:
        """Close at `price` and bank the realised P&L. Returns the P&L."""
        pos = self.positions.pop(symbol, None)
        if pos is None:
            return 0.0

        exit_price = price * (1 - SLIPPAGE) if pos.side == "long" else price * (1 + SLIPPAGE)
        pnl = pos.unrealised_pnl(exit_price)
        fee = abs(exit_price * pos.quantity) * FEE_RATE

        self.cash += pos.notional(pos.entry_price) + pnl - fee
        self.realised_pnl += pnl - fee
        self.history.append(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event": "close",
                "symbol": symbol,
                "price": exit_price,
                "pnl": pnl - fee,
                "reason": reason,
            }
        )
        self._save()
        log.info("PAPER CLOSE %s @ %.6f, pnl %.2f (%s)", symbol, exit_price, pnl - fee, reason)
        return pnl - fee

    def mark_to_market(self, prices: dict[str, float]) -> list[str]:
        """Trigger any stops or targets that the latest prices have crossed."""
        closed: list[str] = []
        for symbol, pos in list(self.positions.items()):
            price = prices.get(symbol)
            if price is None:
                continue

            hit_stop = pos.stop_loss is not None and (
                price <= pos.stop_loss if pos.side == "long" else price >= pos.stop_loss
            )
            hit_target = pos.take_profit is not None and (
                price >= pos.take_profit if pos.side == "long" else price <= pos.take_profit
            )

            # Stop wins ties: assume the worse path within the candle.
            if hit_stop:
                self.close_position(symbol, pos.stop_loss, "stop loss")
                closed.append(f"{symbol} stopped out")
            elif hit_target:
                self.close_position(symbol, pos.take_profit, "take profit")
                closed.append(f"{symbol} target hit")
        return closed
