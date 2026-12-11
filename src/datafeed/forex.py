"""Forex market data via the OANDA v20 REST API.

Instrument names follow OANDA's convention: EUR_USD, GBP_JPY, XAU_USD.
Granularities: M1 M5 M15 M30 H1 H4 D W M.
"""
from __future__ import annotations

import logging
import os

import pandas as pd
import requests

from .base import MarketDataProvider

log = logging.getLogger(__name__)

HOSTS = {
    "practice": "https://api-fxpractice.oanda.com",
    "live": "https://api-fxtrade.oanda.com",
}


class OandaSession:
    """Shared HTTP session + auth for the OANDA data provider and broker."""

    def __init__(self, environment: str | None = None, token: str | None = None,
                 account_id: str | None = None):
        self.environment = (environment or os.getenv("OANDA_ENVIRONMENT", "practice")).lower()
        if self.environment not in HOSTS:
            raise ValueError(f"OANDA_ENVIRONMENT must be 'practice' or 'live', got {self.environment!r}")

        self.token = token or os.getenv("OANDA_API_TOKEN", "")
        self.account_id = account_id or os.getenv("OANDA_ACCOUNT_ID", "")
        self.host = HOSTS[self.environment]

        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept-Datetime-Format": "RFC3339",
            }
        )

    @property
    def configured(self) -> bool:
        return bool(self.token and self.account_id)

    def request(self, method: str, path: str, **kwargs) -> dict:
        if not self.token:
            raise RuntimeError(
                "OANDA_API_TOKEN is not set - forex data and orders are unavailable"
            )
        resp = self.session.request(method, f"{self.host}{path}", timeout=30, **kwargs)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"OANDA {method} {path} failed [{resp.status_code}]: {resp.text[:500]}"
            )
        return resp.json()


class OandaDataProvider(MarketDataProvider):
    market = "forex"

    def __init__(self, session: OandaSession | None = None):
        self.api = session or OandaSession()

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        payload = self.api.request(
            "GET",
            f"/v3/instruments/{symbol}/candles",
            params={
                "count": min(limit + 1, 5000),
                "granularity": timeframe.upper(),
                "price": "M",  # midpoint
            },
        )
        # `complete: false` is the forming candle - drop it.
        candles = [c for c in payload.get("candles", []) if c.get("complete")]
        if not candles:
            raise RuntimeError(f"OANDA: no complete candles for {symbol} {timeframe}")

        df = pd.DataFrame(
            [
                {
                    "timestamp": c["time"],
                    "open": float(c["mid"]["o"]),
                    "high": float(c["mid"]["h"]),
                    "low": float(c["mid"]["l"]),
                    "close": float(c["mid"]["c"]),
                    # FX has no central volume; OANDA reports tick count.
                    "volume": float(c.get("volume", 0)),
                }
                for c in candles
            ]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
        return df.tail(limit).reset_index(drop=True)

    def fetch_ohlcv_since(
        self, symbol: str, timeframe: str, since_ms: int, limit: int = 100
    ) -> pd.DataFrame:
        from datetime import datetime, timezone

        start = datetime.fromtimestamp(since_ms / 1000, tz=timezone.utc)
        payload = self.api.request(
            "GET",
            f"/v3/instruments/{symbol}/candles",
            params={
                "from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "count": min(limit, 5000),
                "granularity": timeframe.upper(),
                "price": "M",
            },
        )
        candles = [c for c in payload.get("candles", []) if c.get("complete")]
        if not candles:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
        df = pd.DataFrame(
            [
                {
                    "timestamp": c["time"],
                    "open": float(c["mid"]["o"]),
                    "high": float(c["mid"]["h"]),
                    "low": float(c["mid"]["l"]),
                    "close": float(c["mid"]["c"]),
                    "volume": float(c.get("volume", 0)),
                }
                for c in candles
            ]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
        return df.reset_index(drop=True)

    def fetch_price(self, symbol: str) -> float:
        payload = self.api.request(
            "GET",
            f"/v3/accounts/{self.api.account_id}/pricing",
            params={"instruments": symbol},
        )
        prices = payload.get("prices") or []
        if not prices:
            raise RuntimeError(f"OANDA: no pricing returned for {symbol}")
        bids, asks = prices[0].get("bids") or [], prices[0].get("asks") or []
        if not bids or not asks:
            raise RuntimeError(f"OANDA: {symbol} has no two-sided quote (market closed?)")
        return (float(bids[0]["price"]) + float(asks[0]["price"])) / 2.0
