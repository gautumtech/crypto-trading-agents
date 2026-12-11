"""Broker interface shared by the paper, crypto and forex execution backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Position:
    symbol: str
    side: str  # "long" | "short"
    quantity: float
    entry_price: float
    stop_loss: float | None = None
    take_profit: float | None = None
    opened_at: str = ""

    def unrealised_pnl(self, price: float) -> float:
        direction = 1.0 if self.side == "long" else -1.0
        return (price - self.entry_price) * self.quantity * direction

    def notional(self, price: float) -> float:
        return abs(self.quantity * price)


@dataclass
class OrderResult:
    ok: bool
    symbol: str
    side: str
    quantity: float
    price: float | None = None
    order_id: str | None = None
    message: str = ""
    raw: dict = field(default_factory=dict)


class Broker(ABC):
    """Execution venue. Implementations must be safe to call repeatedly."""

    #: Human-readable venue name used in logs and the journal.
    name: str = "broker"

    #: True when orders reach a real venue with real funds.
    is_live: bool = False

    @abstractmethod
    def get_equity(self) -> float:
        """Total account value in the quote/account currency."""

    @abstractmethod
    def get_positions(self) -> dict[str, Position]:
        """Open positions keyed by symbol."""

    @abstractmethod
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
        """Submit a market order. `side` is 'buy' or 'sell'."""

    def close(self) -> None:  # pragma: no cover
        return None
