"""Live forex execution through the OANDA v20 REST API.

OANDA attaches stop-loss and take-profit to the entry order itself
(`stopLossOnFill` / `takeProfitOnFill`), so a filled position is protected
atomically - no separate stop order to fail.
"""
from __future__ import annotations

import logging

from ..datafeed.forex import OandaSession
from .base import Broker, OrderResult, Position

log = logging.getLogger(__name__)


def _round_price(instrument: str, price: float) -> str:
    """OANDA rejects prices with more precision than the instrument allows."""
    digits = 3 if instrument.endswith("_JPY") else 5
    return f"{price:.{digits}f}"


class OandaBroker(Broker):
    is_live = True

    def __init__(self, session: OandaSession | None = None):
        self.api = session or OandaSession()
        if not self.api.configured:
            raise RuntimeError(
                "OANDA_API_TOKEN and OANDA_ACCOUNT_ID must be set for live forex trading"
            )
        self.name = f"oanda:{self.api.environment}"
        if self.api.environment == "live":
            log.warning("OANDA: LIVE account - orders use real funds")

    def get_equity(self) -> float:
        data = self.api.request("GET", f"/v3/accounts/{self.api.account_id}/summary")
        # NAV includes unrealised P&L; balance does not.
        return float(data["account"]["NAV"])

    def get_positions(self) -> dict[str, Position]:
        data = self.api.request(
            "GET", f"/v3/accounts/{self.api.account_id}/openPositions"
        )
        positions: dict[str, Position] = {}
        for p in data.get("positions", []):
            long_units = float(p["long"]["units"])
            short_units = float(p["short"]["units"])
            if long_units:
                side, units, leg = "long", long_units, p["long"]
            elif short_units:
                side, units, leg = "short", short_units, p["short"]
            else:
                continue
            positions[p["instrument"]] = Position(
                symbol=p["instrument"],
                side=side,
                quantity=abs(units),
                entry_price=float(leg.get("averagePrice") or 0),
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
        # OANDA expresses direction by the sign of `units`, in whole units.
        units = int(abs(quantity)) * (1 if side == "buy" else -1)
        if units == 0:
            return OrderResult(False, symbol, side, 0,
                               message="quantity rounds to zero whole units")

        order: dict = {
            "type": "MARKET",
            "instrument": symbol,
            "units": str(units),
            "timeInForce": "FOK",
            "positionFill": "DEFAULT",
        }
        if stop_loss is not None:
            order["stopLossOnFill"] = {"price": _round_price(symbol, stop_loss)}
        if take_profit is not None:
            order["takeProfitOnFill"] = {"price": _round_price(symbol, take_profit)}

        try:
            resp = self.api.request(
                "POST",
                f"/v3/accounts/{self.api.account_id}/orders",
                json={"order": order},
            )
        except RuntimeError as exc:
            log.error("OANDA order rejected: %s", exc)
            return OrderResult(False, symbol, side, abs(units), message=str(exc))

        fill = resp.get("orderFillTransaction")
        if not fill:
            reason = (
                resp.get("orderCancelTransaction", {}).get("reason")
                or "order did not fill"
            )
            return OrderResult(False, symbol, side, abs(units),
                               message=f"not filled: {reason}", raw=resp)

        fill_price = float(fill.get("price", price))
        log.warning("LIVE FILL %s %s %d units @ %.5f",
                    side.upper(), symbol, abs(units), fill_price)
        return OrderResult(
            True, symbol, side, abs(units), price=fill_price,
            order_id=str(fill.get("id")),
            message=f"filled; stop {stop_loss}, target {take_profit}",
            raw=resp,
        )
