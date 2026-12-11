"""Forex execution through a local MetaTrader 5 terminal.

The rest of the codebase sizes positions in *units of the base currency*,
because that is what a crypto exchange takes and what the risk guard's
`quantity x price` exposure arithmetic assumes. MT5 trades in *lots*. This
module is the only place that conversion happens.

That conversion has a consequence worth stating plainly: the smallest size a
forex broker will accept is usually 0.01 lots, which on a standard account is
1,000 units - roughly $1,000 of notional. A 2% position cap therefore cannot
be met at all until the account holds about $50,000. When that happens this
broker **rejects the order and says so**; it never rounds up to the minimum,
because that would place a trade larger than the risk manager approved.
"""
from __future__ import annotations

import logging
import math

from ..datafeed.mt5 import Mt5Session, get_session
from .base import Broker, OrderResult, Position

log = logging.getLogger(__name__)

#: Tags our deals in the terminal's history so they are distinguishable from
#: anything placed by hand or by an EA.
MAGIC = 770118

#: Maximum slippage tolerated, in points.
DEVIATION = 20

# Bits of SymbolInfo.filling_mode. The package does not export these.
_FILLING_FOK = 1
_FILLING_IOC = 2


def _round_down(value: float, step: float) -> float:
    """Round down to a multiple of `step`, avoiding float dust.

    Rounding *down* is deliberate: the guard has already approved a ceiling,
    so landing under it is fine and landing over it is not.
    """
    if step <= 0:
        return value
    return math.floor(round(value / step, 9)) * step


class Mt5Broker(Broker):
    is_live = True

    def __init__(self, session: Mt5Session | None = None):
        self.api = session or get_session()
        self.api.retain()
        account = self.api.mt5.account_info()
        mode = account.trade_mode
        self.demo = mode != self.api.mt5.ACCOUNT_TRADE_MODE_REAL
        self.currency = account.currency
        self.name = f"mt5:{'demo' if self.demo else 'real'}:{account.login}"

        if not self.demo:
            log.warning(
                "MT5: REAL money account %s at %s - orders use real funds",
                account.login, account.server,
            )
        terminal = self.api.mt5.terminal_info()
        if terminal is not None and not getattr(terminal, "trade_allowed", True):
            log.warning(
                "MT5: algorithmic trading is disabled in the terminal - orders "
                "will be rejected. Enable Tools > Options > Expert Advisors > "
                "Allow algorithmic trading."
            )

    # ----------------------------------------------------------------- #
    # Account state
    # ----------------------------------------------------------------- #

    def get_equity(self) -> float:
        account = self.api.mt5.account_info()
        if account is None:
            code, message = self.api.mt5.last_error()
            raise RuntimeError(f"MT5: account_info failed [{code}]: {message}")
        # Equity includes floating P&L; balance does not.
        return float(account.equity)

    def get_positions(self) -> dict[str, Position]:
        """Open positions, keyed by the symbol *as configured*.

        The terminal knows "EURUSD.a" but the watchlist and journal say
        "EUR_USD", and the guard's no-stacking check compares against the
        configured name - so the broker's name is mapped back.
        """
        raw = self.api.mt5.positions_get()
        if raw is None:
            return {}

        # Reverse the broker-name mapping built by resolve_symbol.
        reverse = {v: k for k, v in self.api._symbols.items()}

        # A hedging account - which MetaQuotes demos are by default - can hold
        # several positions on one symbol, including both directions at once.
        # Keying straight into a dict would silently keep only the last leg and
        # under-report exposure, so legs are grouped and combined.
        legs: dict[str, list] = {}
        for p in raw:
            legs.setdefault(reverse.get(p.symbol, p.symbol), []).append(p)

        positions: dict[str, Position] = {}
        for symbol, group in legs.items():
            try:
                contract_size = self.api.symbol_meta(symbol)["contract_size"]
            except RuntimeError:
                contract_size = 100_000.0

            longs = [p for p in group
                     if p.type == self.api.mt5.POSITION_TYPE_BUY]
            shorts = [p for p in group
                      if p.type != self.api.mt5.POSITION_TYPE_BUY]
            long_units = sum(float(p.volume) for p in longs) * contract_size
            short_units = sum(float(p.volume) for p in shorts) * contract_size
            net = long_units - short_units

            if net > 0:
                side, dominant = "long", longs
            elif net < 0:
                side, dominant = "short", shorts
            else:
                # Fully hedged: no directional exposure, but capital is still
                # committed and the symbol must stay visible to the guard's
                # no-stacking check. Report the gross - erring high.
                side, dominant = "long", group

            quantity = abs(net) if net else long_units + short_units
            gross = sum(float(p.volume) for p in dominant) or 1.0
            entry = sum(
                float(p.price_open) * float(p.volume) for p in dominant
            ) / gross

            # Stop and target describe one leg; with several they would be a
            # fiction, so they are only reported for a single position.
            only = group[0] if len(group) == 1 else None
            positions[symbol] = Position(
                symbol=symbol,
                side=side,
                # Base-currency units, so exposure maths matches sizing.
                quantity=quantity,
                entry_price=entry,
                stop_loss=(float(only.sl) or None) if only else None,
                take_profit=(float(only.tp) or None) if only else None,
                opened_at=str(min(p.time for p in group)),
            )
        return positions

    # ----------------------------------------------------------------- #
    # Orders
    # ----------------------------------------------------------------- #

    def _filling(self, mode: int) -> int:
        """Pick a filling policy the broker actually supports."""
        if mode & _FILLING_IOC:
            return self.api.mt5.ORDER_FILLING_IOC
        if mode & _FILLING_FOK:
            return self.api.mt5.ORDER_FILLING_FOK
        # Market-execution brokers sometimes report nothing; RETURN is the
        # permissive fallback.
        return self.api.mt5.ORDER_FILLING_RETURN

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
        mt5 = self.api.mt5
        meta = self.api.symbol_meta(symbol)
        actual = meta["name"]

        if meta["trade_mode"] != mt5.SYMBOL_TRADE_MODE_FULL:
            return OrderResult(
                False, symbol, side, 0,
                message=f"{actual} is not open for full trading at this broker",
            )

        # --- units -> lots, rounded down to the broker's step ---
        lots_raw = abs(quantity) / meta["contract_size"]
        lots = _round_down(lots_raw, meta["volume_step"])
        lots = round(lots, 8)

        if lots < meta["volume_min"]:
            min_notional = meta["volume_min"] * meta["contract_size"] * price
            return OrderResult(
                False, symbol, side, 0,
                message=(
                    f"approved size {abs(quantity):,.0f} units "
                    f"({lots_raw:.4f} lots) is below this broker's minimum "
                    f"{meta['volume_min']} lots. The smallest tradeable "
                    f"position is about {min_notional:,.0f} {self.currency} "
                    f"notional - the account needs more equity, a cent/micro "
                    f"account, or a deliberately higher max_position_pct."
                ),
            )
        if lots > meta["volume_max"]:
            lots = meta["volume_max"]

        # --- fresh quote: buy at ask, sell at bid ---
        tick = mt5.symbol_info_tick(actual)
        if tick is None or not tick.bid or not tick.ask:
            return OrderResult(False, symbol, side, lots,
                               message=f"no live quote for {actual} (market closed?)")
        entry = float(tick.ask) if side == "buy" else float(tick.bid)

        # --- stops: round to the symbol's precision, honour the min distance ---
        digits = meta["digits"]
        min_distance = meta["stops_level"] * meta["point"]
        sl = round(stop_loss, digits) if stop_loss is not None else None
        tp = round(take_profit, digits) if take_profit is not None else None

        for label, level in (("stop", sl), ("target", tp)):
            if level is None or min_distance <= 0:
                continue
            if abs(entry - level) < min_distance:
                return OrderResult(
                    False, symbol, side, lots,
                    message=(
                        f"{label} {level} sits {abs(entry - level):.{digits}f} from "
                        f"the price, inside this broker's minimum "
                        f"{min_distance:.{digits}f}. Widening it would exceed the "
                        "approved risk, so the order was not sent."
                    ),
                )

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": actual,
            "volume": float(lots),
            "type": mt5.ORDER_TYPE_BUY if side == "buy" else mt5.ORDER_TYPE_SELL,
            "price": entry,
            "deviation": DEVIATION,
            "magic": MAGIC,
            "comment": "trading-agents",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling(meta["filling_mode"]),
        }
        if sl is not None:
            request["sl"] = sl
        if tp is not None:
            request["tp"] = tp

        result = mt5.order_send(request)
        if result is None:
            code, message = mt5.last_error()
            log.error("MT5 order_send returned nothing [%s]: %s", code, message)
            return OrderResult(False, symbol, side, lots,
                               message=f"order_send failed [{code}]: {message}")

        raw = getattr(result, "_asdict", lambda: {"retcode": result.retcode})()
        if result.retcode not in (
            mt5.TRADE_RETCODE_DONE,
            mt5.TRADE_RETCODE_DONE_PARTIAL,
            mt5.TRADE_RETCODE_PLACED,
        ):
            log.error("MT5 order rejected [%s]: %s", result.retcode, result.comment)
            return OrderResult(
                False, symbol, side, lots,
                message=f"rejected [{result.retcode}]: {result.comment}",
                raw=raw,
            )

        fill_price = float(result.price or entry)
        filled_lots = float(result.volume or lots)
        units = filled_lots * meta["contract_size"]

        log.warning(
            "%s FILL %s %s %.2f lots (%.0f units) @ %.*f",
            "DEMO" if self.demo else "LIVE",
            side.upper(), actual, filled_lots, units, digits, fill_price,
        )
        return OrderResult(
            True, symbol, side, units, price=fill_price,
            order_id=str(result.order or result.deal or ""),
            message=(
                f"filled {filled_lots} lots; stop {sl}, target {tp}"
                + ("" if self.demo else " [REAL FUNDS]")
            ),
            raw=raw,
        )

    def close(self) -> None:
        self.api.close()
