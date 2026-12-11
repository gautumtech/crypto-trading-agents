"""Market data provider interface.

Strategy and agent code only ever sees this interface, so adding a venue is a
matter of writing one more subclass and registering it in factory.py.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class MarketDataProvider(ABC):
    """Supplies OHLCV candles and spot prices for one market type."""

    #: "crypto" or "forex"
    market: str

    @abstractmethod
    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        """Return a DataFrame with columns
        ['timestamp', 'open', 'high', 'low', 'close', 'volume'], oldest first.

        The final row must be a *closed* candle - a forming candle would make
        indicators flicker and backtests disagree with live runs.
        """

    @abstractmethod
    def fetch_price(self, symbol: str) -> float:
        """Latest traded/mid price for the symbol."""

    def fetch_ohlcv_since(
        self, symbol: str, timeframe: str, since_ms: int, limit: int = 100
    ) -> pd.DataFrame:
        """Candles starting at `since_ms` (epoch milliseconds), oldest first.

        Used by the decision scorer to find out what price did *after* a
        decision was made. Optional: providers that cannot serve history raise
        NotImplementedError and simply are not scoreable.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support historical lookups"
        )

    def fetch_ohlcv_before(
        self, symbol: str, timeframe: str, before_ms: int, limit: int = 200
    ) -> pd.DataFrame:
        """Up to `limit` closed candles ending just before `before_ms`, oldest first.

        Lets the chart page in older history as the user scrolls back. Optional:
        venues that cannot serve history raise NotImplementedError.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support historical lookups"
        )

    def close(self) -> None:  # pragma: no cover - optional cleanup hook
        return None
