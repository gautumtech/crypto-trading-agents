"""Live crypto execution through ccxt.

Protective orders are venue-dependent on spot markets. This backend places the
market entry first, then attempts a reduce-only stop. If the venue rejects it,
the failure is reported loudly rather than swallowed - an unprotected position
is something you must know about.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

from .base import Broker, OrderResult, Position

log = logging.getLogger(__name__)


class CcxtBroker(Broker):
    is_live = True

    def __init__(self, exchange_id: str | None = None, sandbox: bool | None = None):
        import ccxt

        self.exchange_id = exchange_id or os.getenv("CRYPTO_EXCHANGE", "binance")
        self.name = f"ccxt:{self.exchange_id}"

        api_key = os.getenv("CRYPTO_API_KEY")
        secret = os.getenv("CRYPTO_API_SECRET")
        if not api_key or not secret:
            raise RuntimeError(
                "CRYPTO_API_KEY and CRYPTO_API_SECRET must be set for live crypto trading"
            )

        if sandbox is None:
            sandbox = os.getenv("CRYPTO_SANDBOX", "true").lower() == "true"

        self.exchange = getattr(ccxt, self.exchange_id)(
            {
                "apiKey": api_key,
                "secret": secret,
                "enableRateLimit": True,
                "timeout": 30_000,
            }
        )
        if sandbox:
            self.exchange.set_sandbox_mode(True)
            self.name += ":testnet"
            log.warning("%s: TESTNET mode", self.exchange_id)
        else:
            log.warning("%s: PRODUCTION mode - orders use real funds", self.exchange_id)

        self.exchange.load_markets()
        self._stops: dict[str, tuple[float | None, float | None]] = {}

    # ------------------------------------------------------------------ #
    def get_equity(self) -> float:
        balance = self.exchange.fetch_balance()
        # Prefer the venue's own valuation when it provides one.
        for key in ("USDT", "USD", "USDC", "BUSD"):
            total = (balance.get("total") or {}).get(key)
            if total:
                return float(total)
        raise RuntimeError(
            f"{self.exchange_id}: could not determine account equity in a USD-like "
            "currency; fund the account or adjust get_equity()"
        )

    def get_positions(self) -> dict[str, Position]:
        positions: dict[str, Position] = {}

        # Derivatives venues expose positions directly.
        if self.exchange.has.get("fetchPositions"):
            try:
                for p in self.exchange.fetch_positions() or []:
                    contracts = float(p.get("contracts") or 0)
                    if contracts == 0:
                        continue
                    symbol = p["symbol"]
                    sl, tp = self._stops.get(symbol, (None, None))
                    positions[symbol] = Position(
                        symbol=symbol,
                        side="long" if p.get("side") == "long" else "short",
                        quantity=contracts,
                        entry_price=float(p.get("entryPrice") or 0),
                        stop_loss=sl,
                        take_profit=tp,
                        opened_at=str(p.get("timestamp") or ""),
                    )
                return positions
            except Exception as exc:  # noqa: BLE001 - spot venues raise here
                log.debug("fetch_positions unavailable (%s); falling back to balances", exc)

        # Spot: a non-zero base balance is treated as a long position.
        balance = self.exchange.fetch_balance()
        for asset, amount in (balance.get("total") or {}).items():
            if asset in ("USDT", "USD", "USDC", "BUSD") or not amount:
                continue
            symbol = f"{asset}/USDT"
            if symbol not in self.exchange.markets:
                continue
            sl, tp = self._stops.get(symbol, (None, None))
            positions[symbol] = Position(
                symbol=symbol, side="long", quantity=float(amount),
                entry_price=0.0, stop_loss=sl, take_profit=tp,
            )
        return positions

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
        try:
            amount = float(self.exchange.amount_to_precision(symbol, quantity))
        except Exception as exc:  # noqa: BLE001
            return OrderResult(False, symbol, side, quantity,
                               message=f"precision error: {exc}")

        if amount <= 0:
            return OrderResult(False, symbol, side, quantity,
                               message="quantity rounds to zero at venue precision")

        try:
            order = self.exchange.create_order(symbol, "market", side, amount)
        except Exception as exc:  # noqa: BLE001 - ccxt raises many venue-specific types
            log.error("order rejected on %s: %s", self.exchange_id, exc)
            return OrderResult(False, symbol, side, amount, message=f"rejected: {exc}")

        fill = float(order.get("average") or order.get("price") or price)
        log.warning("LIVE FILL %s %s %.8f @ %.6f", side.upper(), symbol, amount, fill)

        self._stops[symbol] = (stop_loss, take_profit)
        stop_note = self._attach_stop(symbol, side, amount, stop_loss)

        return OrderResult(
            True, symbol, side, amount, price=fill,
            order_id=str(order.get("id")), message=stop_note, raw=order,
        )

    def _attach_stop(
        self, symbol: str, side: str, amount: float, stop_loss: float | None
    ) -> str:
        """Best-effort protective stop. Returns a human-readable status."""
        if stop_loss is None:
            return "filled; no stop requested"

        exit_side = "sell" if side == "buy" else "buy"
        try:
            self.exchange.create_order(
                symbol, "stop_market", exit_side, amount, None,
                {"stopPrice": stop_loss, "reduceOnly": True},
            )
            return f"filled; stop resting at {stop_loss}"
        except Exception as exc:  # noqa: BLE001
            log.error(
                "COULD NOT PLACE STOP for %s at %s: %s - position is UNPROTECTED "
                "on the venue and relies on the engine's own monitoring",
                symbol, stop_loss, exc,
            )
            return f"filled; venue stop REJECTED ({exc}) - position unprotected"

    def close(self) -> None:
        close = getattr(self.exchange, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass
