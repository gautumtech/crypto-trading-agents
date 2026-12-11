"""Crypto market data via ccxt (Binance by default, any ccxt venue supported)."""
from __future__ import annotations

import logging
import os

import pandas as pd

from .base import MarketDataProvider

log = logging.getLogger(__name__)


class CcxtDataProvider(MarketDataProvider):
    market = "crypto"

    def __init__(self, exchange_id: str | None = None, sandbox: bool = False):
        """Market data always reads *production* endpoints by default.

        Testnet order books are thin and their prices drift far from the real
        market, which would make both paper results and live decisions
        meaningless. `CRYPTO_SANDBOX` therefore governs only where orders go
        (see execution/live_crypto.py), not where prices come from. Reading
        public production data requires no credentials and places nothing at
        risk.
        """
        import ccxt  # imported lazily so forex-only users need not install it

        self.exchange_id = exchange_id or os.getenv("CRYPTO_EXCHANGE", "binance")
        if not hasattr(ccxt, self.exchange_id):
            raise ValueError(f"unknown ccxt exchange id: {self.exchange_id!r}")

        # Public market data needs no credentials, so none are attached here.
        self.exchange = getattr(ccxt, self.exchange_id)(
            {"enableRateLimit": True, "timeout": 30_000}
        )
        if sandbox:
            try:
                self.exchange.set_sandbox_mode(True)
                log.warning(
                    "%s: reading SANDBOX market data - prices are not the real market",
                    self.exchange_id,
                )
            except Exception as exc:  # noqa: BLE001 - not all venues have a testnet
                log.warning("%s has no sandbox endpoint (%s)", self.exchange_id, exc)

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        # +1 then drop: the last bar ccxt returns is the still-forming candle.
        rows = self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit + 1)
        if not rows:
            raise RuntimeError(f"{self.exchange_id}: no candles for {symbol} {timeframe}")

        df = pd.DataFrame(
            rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return df.iloc[:-1].reset_index(drop=True)

    def fetch_ohlcv_since(
        self, symbol: str, timeframe: str, since_ms: int, limit: int = 100
    ) -> pd.DataFrame:
        rows = self.exchange.fetch_ohlcv(
            symbol, timeframe=timeframe, since=since_ms, limit=limit
        )
        if not rows:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
        df = pd.DataFrame(
            rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return df.reset_index(drop=True)

    def fetch_ohlcv_before(
        self, symbol: str, timeframe: str, before_ms: int, limit: int = 200
    ) -> pd.DataFrame:
        # ccxt only pages forward from `since`, so step back by `limit` bars of
        # wall-clock time, fetch forward, then keep the bars before the cutoff.
        secs = self.exchange.parse_timeframe(timeframe)  # seconds per bar
        start = int(before_ms - (limit + 2) * secs * 1000)
        rows = self.exchange.fetch_ohlcv(
            symbol, timeframe=timeframe, since=start, limit=limit + 2
        )
        cols = ["timestamp", "open", "high", "low", "close", "volume"]
        if not rows:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(rows, columns=cols)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        cut = pd.Timestamp(int(before_ms), unit="ms", tz="UTC")
        df = df[df["timestamp"] < cut]
        return df.tail(limit).reset_index(drop=True)

    def fetch_price(self, symbol: str) -> float:
        ticker = self.exchange.fetch_ticker(symbol)
        price = ticker.get("last") or ticker.get("close")
        if price is None:
            raise RuntimeError(f"{self.exchange_id}: no last price for {symbol}")
        return float(price)

    def close(self) -> None:
        close = getattr(self.exchange, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass
