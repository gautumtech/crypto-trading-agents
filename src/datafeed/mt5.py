"""Forex market data through a local MetaTrader 5 terminal.

MT5 has no web API. The `MetaTrader5` package talks over IPC to a terminal
running on this machine, so there is no token to manage: if the terminal is
open and logged into an account, this works with no credentials at all.
Setting MT5_LOGIN / MT5_PASSWORD / MT5_SERVER makes the connection explicit
and lets an unattended run log itself in.

Three MT5 quirks are absorbed here so no other module has to know them:

* Symbols are broker-specific. "EUR_USD" in config.yaml may be "EURUSD",
  "EURUSD.a" or "EURUSDm" at the broker. `resolve_symbol` finds the real one.
* Bar timestamps are in the broker's *server* time, not UTC. We measure the
  offset against the live tick clock and correct for it, so the decision
  scorer compares like with like.
* Trade size is in lots, not units. `symbol_meta` exposes the contract size
  and volume step the broker enforces; the broker module converts.
"""
from __future__ import annotations

import logging
import os
import threading
import time as _time
from datetime import datetime, timezone

import pandas as pd

from .base import MarketDataProvider

log = logging.getLogger(__name__)

#: Accepted timeframe spellings -> MT5 attribute name. Covers MT5's own
#: notation, OANDA's (so a forex watchlist can switch venue untouched), and
#: ccxt's lowercase style.
_TIMEFRAME_ALIASES = {
    "M1": "M1", "M2": "M2", "M3": "M3", "M4": "M4", "M5": "M5", "M6": "M6",
    "M10": "M10", "M12": "M12", "M15": "M15", "M20": "M20", "M30": "M30",
    "H1": "H1", "H2": "H2", "H3": "H3", "H4": "H4", "H6": "H6", "H8": "H8",
    "H12": "H12", "D1": "D1", "W1": "W1", "MN1": "MN1",
    # OANDA spellings: a bare D/W/M mean day/week/month.
    "D": "D1", "W": "W1", "M": "MN1", "MN": "MN1",
    # ccxt spellings.
    "1M": "M1", "5M": "M5", "15M": "M15", "30M": "M30",
    "1H": "H1", "2H": "H2", "4H": "H4", "6H": "H6", "8H": "H8", "12H": "H12",
    "1D": "D1", "1W": "W1",
}


#: `initialize()` reports a terse code and nothing about the cause. These are
#: the causes actually seen in practice, keyed by MT5's error code.
_CONNECT_HINTS = {
    -10003: (
        "No terminal was found to talk to. Install MetaTrader 5 and leave it "
        "running."
    ),
    -10005: (
        "The terminal is running but did not complete the handshake. The usual "
        "cause is that no TRADING account is connected. Signing into MQL5.com "
        "is a community login, not a trading account - the terminal asks for "
        "both and they look alike. Check the bottom-right status bar: it must "
        "show a live bid/ask connection, not 'No connection'. If it does not, "
        "use File > Open an Account, pick a broker that offers demos "
        "(MetaQuotes-Demo always does), and open a demo account."
    ),
    -10004: "The terminal refused the connection - restart it and try again.",
    None: (
        "Leave the terminal running, logged into a trading account, with "
        "Tools > Options > Expert Advisors > Allow algorithmic trading enabled."
    ),
}


#: Error codes that mean the IPC link to the terminal is dead rather than the
#: request being bad: the terminal was closed, restarted, suspended, or briefly
#: dropped its connection. The cure is to re-initialize, not to give up.
_DEAD_CODES = {-10001, -10003, -10004}


def _import_mt5():
    """Import the vendor package with an actionable message when it is absent.

    The wheel is Windows-only - MT5 has no Linux or macOS build - so this is a
    likely first failure for anyone running the project elsewhere.
    """
    try:
        import MetaTrader5 as mt5  # noqa: N813
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "the MetaTrader5 package is not installed (pip install MetaTrader5). "
            "It is Windows-only; on Linux or macOS use the OANDA forex backend "
            "instead (forex_backend: oanda in config.yaml)."
        ) from exc
    return mt5


class Mt5Session:
    """Owns the one terminal connection, shared by the provider and broker.

    MT5's Python binding is process-global - a second `initialize()` does not
    create a second connection - so this is a single shared object rather than
    one per consumer, and `close()` is reference-counted.
    """

    def __init__(
        self,
        login: str | None = None,
        password: str | None = None,
        server: str | None = None,
        terminal_path: str | None = None,
    ):
        self.mt5 = _import_mt5()
        self.login = (login if login is not None else os.getenv("MT5_LOGIN", "")).strip()
        self.password = (
            password if password is not None else os.getenv("MT5_PASSWORD", "")
        ).strip()
        self.server = (
            server if server is not None else os.getenv("MT5_SERVER", "")
        ).strip()
        self.terminal_path = (
            terminal_path
            if terminal_path is not None
            else os.getenv("MT5_TERMINAL_PATH", "")
        ).strip()

        self._ready = False
        self._refs = 0
        self._lock = threading.Lock()
        self._symbols: dict[str, str] = {}
        self._offset: float | None = None

    # ----------------------------------------------------------------- #
    # Connection
    # ----------------------------------------------------------------- #

    @property
    def configured(self) -> bool:
        """True when this session can connect.

        Credentials are optional: an already-running, already-logged-in
        terminal is the normal case and needs none. So the only real
        requirement is that the package imported, which the constructor
        already proved.
        """
        return True

    @property
    def has_credentials(self) -> bool:
        return bool(self.login and self.password and self.server)

    def ensure(self) -> None:
        """Connect to the terminal, once."""
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return

            kwargs: dict = {}
            if self.terminal_path:
                kwargs["path"] = self.terminal_path
            if self.has_credentials:
                try:
                    kwargs["login"] = int(self.login)
                except ValueError as exc:
                    raise RuntimeError(
                        f"MT5_LOGIN must be the numeric account number, got "
                        f"{self.login!r}"
                    ) from exc
                kwargs["password"] = self.password
                kwargs["server"] = self.server

            if not self.mt5.initialize(**kwargs):
                code, message = self.mt5.last_error()
                raise RuntimeError(
                    f"MetaTrader 5 terminal did not connect [{code}]: {message}. "
                    + _CONNECT_HINTS.get(code, _CONNECT_HINTS[None])
                )

            info = self.mt5.terminal_info()
            account = self.mt5.account_info()
            if account is None:
                self.mt5.shutdown()
                code, message = self.mt5.last_error()
                raise RuntimeError(
                    f"MT5 connected but no account is logged in [{code}]: {message}. "
                    "Log into an account in the terminal, or set MT5_LOGIN, "
                    "MT5_PASSWORD and MT5_SERVER."
                )

            self._ready = True
            self._refs += 1
            log.info(
                "MT5 connected: account %s (%s) server=%s currency=%s "
                "algo_trading_allowed=%s",
                account.login,
                "DEMO" if account.trade_mode == self.mt5.ACCOUNT_TRADE_MODE_DEMO
                else "REAL" if account.trade_mode == self.mt5.ACCOUNT_TRADE_MODE_REAL
                else "CONTEST",
                account.server,
                account.currency,
                getattr(info, "trade_allowed", "?"),
            )

    def close(self) -> None:
        with self._lock:
            if not self._ready:
                return
            self._refs -= 1
            if self._refs > 0:
                return
            self.mt5.shutdown()
            self._ready = False
            self._symbols.clear()
            self._offset = None

    def retain(self) -> None:
        """Register a second consumer of the shared connection."""
        self.ensure()
        with self._lock:
            self._refs += 1

    def reconnect(self) -> None:
        """Tear down a dead connection and build a fresh one.

        The terminal keeps its selected symbols across our reconnect, but our
        clock-offset estimate is tied to the old session, so it is recomputed.
        """
        with self._lock:
            try:
                self.mt5.shutdown()
            except Exception:  # noqa: BLE001 - already-dead shutdown is fine
                pass
            self._ready = False
            self._offset = None
            known = list(self._symbols.values())
        self.ensure()
        for actual in known:  # re-arm Market Watch so quotes flow again
            try:
                self.mt5.symbol_select(actual, True)
            except Exception:  # noqa: BLE001
                pass

    def call(self, func, *args, **kwargs):
        """Run an mt5 data call, healing a dropped IPC link once and retrying.

        A transient terminal blip (restart, suspend, reconnect) surfaces as an
        empty result with a `_DEAD_CODES` error. Rather than fail the whole
        cycle, we re-initialize and try the call one more time.
        """
        self.ensure()
        res = func(*args, **kwargs)
        empty = res is None or (hasattr(res, "__len__") and len(res) == 0)
        if empty:
            code, _ = self.mt5.last_error()
            if code in _DEAD_CODES:
                log.warning("MT5 IPC link dropped [%s] - reconnecting", code)
                self.reconnect()
                res = func(*args, **kwargs)
        return res

    # ----------------------------------------------------------------- #
    # Symbols
    # ----------------------------------------------------------------- #

    def resolve_symbol(self, symbol: str) -> str:
        """Map a config symbol onto this broker's actual symbol name.

        Brokers decorate names freely - EURUSD, EURUSD.a, EURUSDm, EURUSD-ECN -
        so an exact match is tried first, then the underscore-stripped form,
        then a wildcard search. The result is cached because a miss costs a
        full symbol-table scan.
        """
        if symbol in self._symbols:
            return self._symbols[symbol]

        self.ensure()
        bare = symbol.replace("_", "").replace("/", "").upper()

        for candidate in (symbol, bare):
            if self.mt5.symbol_info(candidate) is not None:
                return self._remember(symbol, candidate)

        matches = self.mt5.symbols_get(group=f"*{bare}*") or ()
        # Prefer the shortest name: the plain instrument over its variants.
        names = sorted(
            (s.name for s in matches if bare in s.name.upper().replace("_", "")),
            key=len,
        )
        if names:
            if len(names) > 1:
                log.info("MT5 %s matched %s; using %s", symbol, names[:5], names[0])
            return self._remember(symbol, names[0])

        raise RuntimeError(
            f"MT5: no symbol matching {symbol!r} at this broker. Check the "
            "exact name in the terminal's Market Watch (brokers use suffixes "
            "like EURUSD.a or EURUSDm)."
        )

    def _remember(self, requested: str, actual: str) -> str:
        # A symbol must be in Market Watch before it will serve data.
        if not self.mt5.symbol_select(actual, True):
            code, message = self.mt5.last_error()
            raise RuntimeError(
                f"MT5: could not select {actual} in Market Watch [{code}]: {message}"
            )
        self._symbols[requested] = actual
        return actual

    def symbol_meta(self, symbol: str) -> dict:
        """Contract terms the broker enforces, for order sizing and rounding."""
        actual = self.resolve_symbol(symbol)
        info = self.mt5.symbol_info(actual)
        if info is None:  # pragma: no cover - resolve_symbol just proved it exists
            raise RuntimeError(f"MT5: symbol_info({actual}) returned nothing")
        return {
            "name": actual,
            "digits": int(info.digits),
            "point": float(info.point),
            "contract_size": float(info.trade_contract_size) or 100_000.0,
            "volume_min": float(info.volume_min),
            "volume_max": float(info.volume_max),
            "volume_step": float(info.volume_step) or 0.01,
            "stops_level": int(getattr(info, "trade_stops_level", 0) or 0),
            "filling_mode": int(getattr(info, "filling_mode", 0) or 0),
            "trade_mode": int(info.trade_mode),
        }

    def timeframe(self, timeframe: str):
        """Translate a config timeframe string to an MT5 constant."""
        key = timeframe.strip().upper()
        name = _TIMEFRAME_ALIASES.get(key)
        if name is None:
            raise ValueError(
                f"MT5: unsupported timeframe {timeframe!r}. Use one of "
                "M1 M5 M15 M30 H1 H4 D1 W1 MN1."
            )
        return getattr(self.mt5, f"TIMEFRAME_{name}")

    # ----------------------------------------------------------------- #
    # Clock
    # ----------------------------------------------------------------- #

    def server_offset(self, symbol: str) -> float:
        """Seconds the broker's clock runs ahead of UTC, best effort.

        Bar and tick timestamps come back as Unix seconds built from the
        broker's server time, which is typically UTC+2 or UTC+3. Left
        uncorrected, a decision journalled at 10:00 UTC would be scored
        against bars labelled 13:00, so the scorer would read the wrong
        forward window.

        We infer the offset by comparing the live tick clock with real UTC and
        rounding to the nearest half hour. A stale tick - the weekend, or a
        symbol nobody quotes - gives a nonsense answer, so an implausible
        result is discarded rather than trusted.
        """
        if self._offset is not None:
            return self._offset

        tick = self.mt5.symbol_info_tick(self.resolve_symbol(symbol))
        if tick is None or not tick.time:
            return 0.0

        raw = float(tick.time) - _time.time()
        rounded = round(raw / 1800.0) * 1800.0
        if abs(rounded) > 14 * 3600:
            # Beyond any real time zone: the last tick is stale, not shifted.
            log.debug("MT5 clock offset %.0fs implausible - assuming UTC", raw)
            return 0.0

        self._offset = rounded
        if rounded:
            log.info("MT5 server clock runs %+.1fh vs UTC - correcting bar times",
                     rounded / 3600.0)
        return rounded


_SESSION: Mt5Session | None = None


def get_session() -> Mt5Session:
    """The process-wide terminal connection."""
    global _SESSION
    if _SESSION is None:
        _SESSION = Mt5Session()
    return _SESSION


def reset_session() -> None:
    """Drop the shared session - tests only."""
    global _SESSION
    _SESSION = None


class Mt5DataProvider(MarketDataProvider):
    market = "forex"

    def __init__(self, session: Mt5Session | None = None):
        self.api = session or get_session()

    def _frame(self, rates, symbol: str) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "timestamp": [int(r[0]) for r in rates],
                "open": [float(r[1]) for r in rates],
                "high": [float(r[2]) for r in rates],
                "low": [float(r[3]) for r in rates],
                "close": [float(r[4]) for r in rates],
                # FX has no central volume; MT5 reports ticks per bar.
                "volume": [float(r[5]) for r in rates],
            }
        )
        offset = self.api.server_offset(symbol)
        df["timestamp"] = pd.to_datetime(
            df["timestamp"] - offset, unit="s", utc=True
        )
        return df

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        self.api.ensure()
        actual = self.api.resolve_symbol(symbol)
        tf = self.api.timeframe(timeframe)

        # Position 0 is the *forming* bar, so ask for one extra and drop it.
        rates = self.api.call(self.api.mt5.copy_rates_from_pos, actual, tf, 0, limit + 1)
        if rates is None or len(rates) == 0:
            code, message = self.api.mt5.last_error()
            raise RuntimeError(
                f"MT5: no candles for {actual} {timeframe} [{code}]: {message}"
            )
        if len(rates) > 1:
            rates = rates[:-1]

        return self._frame(rates, symbol).tail(limit).reset_index(drop=True)

    def fetch_ohlcv_since(
        self, symbol: str, timeframe: str, since_ms: int, limit: int = 100
    ) -> pd.DataFrame:
        self.api.ensure()
        actual = self.api.resolve_symbol(symbol)
        tf = self.api.timeframe(timeframe)

        # `since_ms` is real UTC; the terminal wants server time.
        start = datetime.fromtimestamp(
            since_ms / 1000 + self.api.server_offset(symbol), tz=timezone.utc
        ).replace(tzinfo=None)

        rates = self.api.call(self.api.mt5.copy_rates_from, actual, tf, start, limit)
        if rates is None or len(rates) == 0:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
        return self._frame(rates, symbol).reset_index(drop=True)

    def fetch_ohlcv_before(
        self, symbol: str, timeframe: str, before_ms: int, limit: int = 200
    ) -> pd.DataFrame:
        self.api.ensure()
        actual = self.api.resolve_symbol(symbol)
        tf = self.api.timeframe(timeframe)

        # MT5's copy_rates_from returns `count` bars ending at date_from (in the
        # broker's server time), going back. Rather than trust the exact server
        # offset - which varies by broker and DST - we anchor two days *after*
        # `before`, over-fetch, and trim to the bars that truly precede it. That
        # swamps any timezone error so the page joins the shown window with no gap.
        safety = 2 * 86400  # seconds of slack over any plausible server offset
        end = datetime.fromtimestamp(
            before_ms / 1000 + self.api.server_offset(symbol) + safety,
            tz=timezone.utc,
        ).replace(tzinfo=None)

        rates = self.api.call(self.api.mt5.copy_rates_from, actual, tf, end, limit + 400)
        if rates is None or len(rates) == 0:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
        df = self._frame(rates, symbol)
        cut = pd.Timestamp(int(before_ms), unit="ms", tz="UTC")
        df = df[df["timestamp"] < cut]
        return df.tail(limit).reset_index(drop=True)

    def fetch_price(self, symbol: str) -> float:
        self.api.ensure()
        actual = self.api.resolve_symbol(symbol)
        tick = self.api.call(self.api.mt5.symbol_info_tick, actual)
        if tick is None:
            code, message = self.api.mt5.last_error()
            raise RuntimeError(f"MT5: no tick for {actual} [{code}]: {message}")
        bid, ask = float(tick.bid), float(tick.ask)
        if bid <= 0 or ask <= 0:
            raise RuntimeError(
                f"MT5: {actual} has no two-sided quote (market closed?)"
            )
        return (bid + ask) / 2.0

    def close(self) -> None:
        self.api.close()
