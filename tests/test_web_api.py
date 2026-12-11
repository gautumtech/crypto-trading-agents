"""Dashboard API contract tests.

Market data and brokers are stubbed, so these run offline and never place an
order.
"""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import KILL_SWITCH
from src.datafeed import factory as data_factory
from src.datafeed.base import MarketDataProvider
from src.execution import factory as broker_factory
from src.execution.paper import PaperBroker
from web import server


class StubProvider(MarketDataProvider):
    market = "crypto"

    def fetch_ohlcv(self, symbol, timeframe, limit):
        return pd.DataFrame()

    def fetch_price(self, symbol):
        return 50_000.0


@pytest.fixture
def client(tmp_path, monkeypatch):
    data_factory._cache["crypto"] = StubProvider()
    data_factory._cache["forex"] = StubProvider()
    broker = PaperBroker(starting_cash=10_000.0, state_file=tmp_path / "pf.json")
    broker_factory._cache["paper:shared"] = broker
    broker_factory._cache["crypto:paper"] = broker
    monkeypatch.setattr("src.journal.LOG_DIR", tmp_path)

    with TestClient(server.app) as c:
        yield c

    data_factory._cache.clear()
    broker_factory._cache.clear()
    if KILL_SWITCH.exists():
        KILL_SWITCH.unlink()


def test_status_reports_mode_and_features(client):
    body = client.get("/api/status").json()
    assert body["mode"] in ("paper", "live")
    assert set(body["features"]) == {"debate", "sentiment", "reflection", "preferences"}
    assert "max_position_pct" in body["risk"]


def test_status_defaults_to_paper(client):
    assert client.get("/api/status").json()["live"] is False


def test_watchlist_returns_a_row_per_instrument(client):
    rows = client.get("/api/watchlist").json()
    assert rows and all("symbol" in r and "price" in r for r in rows)


def test_portfolio_shape(client):
    body = client.get("/api/portfolio").json()
    assert body["equity"] == pytest.approx(10_000.0)
    assert body["positions"] == []
    assert body["equity_curve"] == []


def test_portfolio_reports_an_open_position(client):
    broker = broker_factory.get_broker("crypto", False)
    broker.place_order("BTC/USDT", "buy", 0.001, price=50_000.0, stop_loss=48_000.0)

    body = client.get("/api/portfolio").json()
    assert len(body["positions"]) == 1
    pos = body["positions"][0]
    assert pos["symbol"] == "BTC/USDT"
    assert pos["side"] == "long"
    assert pos["stop_loss"] == 48_000.0
    assert pos["unrealised_pnl"] is not None


def test_decisions_endpoint_is_a_list(client):
    assert isinstance(client.get("/api/decisions?limit=5").json(), list)


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Crypto-Trading-Agents" in r.text


def test_kill_switch_round_trip(client):
    assert client.post("/api/kill?engage=true").json()["kill_switch"] is True
    assert client.get("/api/status").json()["kill_switch"] is True

    assert client.post("/api/kill?engage=false").json()["kill_switch"] is False
    assert client.get("/api/status").json()["kill_switch"] is False


def test_cycle_defaults_to_dry_run(client, monkeypatch):
    """A bare POST must never be able to place an order."""
    captured = {}

    class FakeEngine:
        def __init__(self, settings, dry_run=False, **kw):
            captured["dry_run"] = dry_run

        def run_cycle(self):
            return []

    monkeypatch.setattr(server, "TradingEngine", FakeEngine)
    assert client.post("/api/cycle").json()["dry_run"] is True
    assert captured["dry_run"] is True


def test_cycle_can_be_asked_for_live_orders(client, monkeypatch):
    captured = {}

    class FakeEngine:
        def __init__(self, settings, dry_run=False, **kw):
            captured["dry_run"] = dry_run

        def run_cycle(self):
            return [{"symbol": "BTC/USDT"}]

    monkeypatch.setattr(server, "TradingEngine", FakeEngine)
    body = client.post("/api/cycle?dry_run=false").json()
    assert body["count"] == 1
    assert captured["dry_run"] is False


# --------------------------------------------------------------------------- #
# Sizing preview
# --------------------------------------------------------------------------- #

def test_sizing_reports_quantity_and_notional(client):
    data = client.get("/api/sizing").json()

    assert data["position_pct"] > 0
    assert data["equity"] > 0
    row = next(r for r in data["rows"] if r["price"])
    # quantity x price must be the configured fraction of equity.
    assert row["quantity"] * row["price"] == pytest.approx(row["notional"])
    assert row["notional"] == pytest.approx(
        data["equity"] * data["position_pct"], rel=0.01
    )


def test_sizing_flags_a_position_under_the_dust_floor(client, monkeypatch):
    """A tiny account produces an order no venue will accept; the panel has to
    say so rather than showing a number that would be rejected."""
    import web.server as server

    class Tiny:
        name = "paper"
        def get_equity(self, prices=None):
            return 40.0
        def get_positions(self):
            return {}

    monkeypatch.setattr(server.broker_factory, "get_broker",
                        lambda market, live: Tiny())
    # Even the full position cap of a $40 account is under the $10 floor.
    rows = client.get("/api/sizing").json()["rows"]
    priced = [r for r in rows if r["price"]]
    assert priced and all(r["tradeable"] is False for r in priced)
    assert all("minimum order size" in (r["note"] or "") for r in priced)


def test_sizing_survives_a_dead_feed(client, monkeypatch):
    import web.server as server

    def boom(market):
        raise RuntimeError("feed down")

    monkeypatch.setattr(server.data_factory, "get_provider", boom)
    data = client.get("/api/sizing").json()
    assert all(r["price"] is None and r["note"] == "no price"
               for r in data["rows"])


def test_sizing_reports_the_lot_the_broker_would_receive(client, monkeypatch):
    """Forex is sized in lots, and the broker rounds DOWN to its volume step.

    An order of 0.00182 lots becomes 0.00 - it is refused, not rounded up to
    the 0.01 minimum, which would be six times the approved size.
    """
    import web.server as server

    monkeypatch.setattr(server, "forex_backend", lambda: "mt5")

    class FakeSession:
        def symbol_meta(self, symbol):
            return {"contract_size": 100_000.0, "volume_min": 0.01,
                    "volume_step": 0.01, "name": symbol}

    import src.datafeed.mt5 as mt5mod
    monkeypatch.setattr(mt5mod, "get_session", lambda: FakeSession())

    rows = client.get("/api/sizing").json()["rows"]
    forex = [r for r in rows if r["market"] == "forex" and r["price"]]
    assert forex, "the test watchlist needs a forex instrument"
    for r in forex:
        assert r["lots"] > 0
        assert r["lots_sent"] == 0.0
        assert r["tradeable"] is False
        assert r["lot_step"] == 0.01


# --------------------------------------------------------------------------- #
# Setup readiness (the guide page's live checklist)
# --------------------------------------------------------------------------- #

def test_setup_lists_steps_with_a_verdict_each(client):
    data = client.get("/api/setup").json()
    assert "ready" in data and "steps" in data
    assert data["steps"], "there must be at least the key and crypto steps"
    for s in data["steps"]:
        assert set(s) >= {"id", "title", "ok", "detail", "fix"}
        assert isinstance(s["ok"], bool)


def test_setup_readiness_tracks_the_key_and_crypto_steps(client):
    data = client.get("/api/setup").json()
    core = {s["id"]: s["ok"] for s in data["steps"] if s["id"] in ("llm", "crypto")}
    assert data["ready"] == all(core.values())


def test_setup_crypto_step_reflects_a_dead_feed(client, monkeypatch):
    import web.server as server

    def boom(market):
        raise RuntimeError("feed down")

    monkeypatch.setattr(server.data_factory, "get_provider", boom)
    data = client.get("/api/setup").json()
    crypto = next(s for s in data["steps"] if s["id"] == "crypto")
    assert crypto["ok"] is False
    assert data["ready"] is False


def test_guide_page_is_served(client):
    r = client.get("/guide")
    assert r.status_code == 200
    assert "Setup Guide" in r.text


# --------------------------------------------------------------------------- #
# Settings page
# --------------------------------------------------------------------------- #

def test_settings_detail_reports_model_strategy_and_risk(client):
    d = client.get("/api/settings").json()
    assert d["model"]["provider"] and d["model"]["model"]
    assert "enabled" in d["strategy"]
    assert d["risk"]["max_position_pct"] > 0
    assert isinstance(d["agents"], list) and d["agents"]
    assert isinstance(d["watchlist"], list)


def test_settings_explains_the_rule_when_the_gate_is_on(client, monkeypatch):
    import web.server as server
    import dataclasses
    from src.config import StrategyConfig

    base_settings, reason = server.load_settings()
    on = dataclasses.replace(base_settings, strategy=StrategyConfig(
        enabled=True, rule="trend_following",
        params={"adx_min": 25, "rsi_max": 70, "rsi_min": 30,
                "require_ema200": True, "require_macd": True}))
    monkeypatch.setattr(server, "_settings", lambda: (on, reason))

    d = client.get("/api/settings").json()
    assert d["strategy"]["enabled"] is True
    assert d["strategy"]["explained"]
    # The explanation must use the live threshold, not a hard-coded one.
    assert any("25" in r["long"] for r in d["strategy"]["explained"])


def test_settings_page_is_served(client):
    r = client.get("/settings")
    assert r.status_code == 200
    assert "Settings" in r.text


# --------------------------------------------------------------------------- #
# OHLCV chart data
# --------------------------------------------------------------------------- #

def _candles_provider(monkeypatch):
    """A provider that returns a real OHLCV frame, for the chart endpoint."""
    import numpy as np, pandas as pd
    import web.server as server
    from src.datafeed.base import MarketDataProvider

    class Candles(MarketDataProvider):
        market = "crypto"
        def fetch_ohlcv(self, symbol, timeframe, limit):
            rng = np.random.default_rng(7)
            close = pd.Series(100 + np.cumsum(rng.normal(0, 1, 260)))
            return pd.DataFrame({
                "timestamp": pd.date_range("2024-01-01", periods=260, freq="h", tz="UTC"),
                "open": close, "high": close * 1.01, "low": close * 0.99,
                "close": close, "volume": pd.Series(np.full(260, 1000.0)),
            })
        def fetch_price(self, symbol):
            return 100.0
    prov = Candles()
    monkeypatch.setattr(server.data_factory, "get_provider", lambda market: prov)
    return prov


def test_ohlcv_returns_candles_with_emas(client, monkeypatch):
    _candles_provider(monkeypatch)
    d = client.get("/api/ohlcv?symbol=BTC/USDT&timeframe=1h&limit=60").json()
    assert d["symbol"] == "BTC/USDT"
    assert len(d["candles"]) <= 60 and d["candles"]
    c0 = d["candles"][0]
    assert {"ts", "close", "ema20", "ema50", "ema200"} <= set(c0)
    assert c0["close"] > 0 and c0["ema20"] > 0


def test_ohlcv_emas_match_the_indicator_module(client, monkeypatch):
    """The chart's EMAs must equal what the strategy reads — same function."""
    from src import indicators
    prov = _candles_provider(monkeypatch)

    d = client.get("/api/ohlcv?symbol=ETH/USDT&timeframe=1h&limit=40").json()
    df = prov.fetch_ohlcv("ETH/USDT", "1h", 220)
    want = indicators.ema(df["close"], 20).iloc[-1]
    assert abs(d["candles"][-1]["ema20"] - float(want)) < 1e-6


def test_ohlcv_dead_feed_is_a_ui_state_not_a_500(client, monkeypatch):
    import web.server as server

    class DeadProvider:
        def fetch_ohlcv(self, *a, **k):
            raise RuntimeError("feed down")

    monkeypatch.setattr(server.data_factory, "get_provider",
                        lambda market: DeadProvider())
    d = client.get("/api/ohlcv?symbol=BTC/USDT").json()
    assert d["candles"] == []
    assert "feed down" in d["error"]
