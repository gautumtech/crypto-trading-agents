"""End-to-end orchestration with a stubbed model and a stubbed venue.

Proves the wiring - data -> indicators -> committee -> guard -> broker -> journal -
without a network call or an API key. The agents are replaced; everything else
is the real code path.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents.schemas import ContextView, RiskAssessment, TechnicalView, TradeDecision
from src.config import Instrument, RiskConfig, Settings
from src.datafeed import factory as data_factory
from src.datafeed.base import MarketDataProvider
from src.engine import TradingEngine
from src.execution import factory as broker_factory
from src.execution.paper import PaperBroker

PRICE = 50_000.0


class FakeProvider(MarketDataProvider):
    market = "crypto"

    def fetch_ohlcv(self, symbol, timeframe, limit):
        rng = np.random.default_rng(5)
        closes = PRICE + np.cumsum(rng.normal(0, 200, 250))
        close = pd.Series(closes)
        return pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=250, freq="h", tz="UTC"),
                "open": close.shift(1).fillna(close.iloc[0]),
                "high": close * 1.004,
                "low": close * 0.996,
                "close": close,
                "volume": pd.Series(np.full(250, 1_000.0)),
            }
        )

    def fetch_price(self, symbol):
        return PRICE


def stub_committee(engine, *, action="buy", confidence=0.85, verdict="approve",
                   position_pct=0.02):
    """Replace the four LLM agents with deterministic stand-ins."""
    engine.committee.technical.analyse = lambda *a, **k: TechnicalView(
        stance="bullish", confidence=0.8, trend="uptrend",
        key_levels=[49_000.0], signals=["EMA20 > EMA50"], reasoning="stub",
    )
    engine.committee.context.analyse = lambda *a, **k: ContextView(
        stance="bullish", confidence=0.6, themes=["stub"],
        event_risk="low", reasoning="stub",
    )
    engine.committee.risk.assess = lambda *a, **k: RiskAssessment(
        verdict=verdict, max_position_pct=0.02, concerns=[], reasoning="stub",
    )
    engine.committee.trader.decide = lambda *a, **k: TradeDecision(
        action=action, confidence=confidence, position_pct=position_pct,
        stop_loss=48_000.0, take_profit=55_000.0,
        rationale="stub", dissent="stub",
    )


@pytest.fixture
def engine(tmp_path, monkeypatch):
    # Point the factories at fakes so nothing touches the network.
    data_factory._cache["crypto"] = FakeProvider()
    broker_factory._cache["paper:shared"] = PaperBroker(
        starting_cash=10_000.0, state_file=tmp_path / "pf.json"
    )
    broker_factory._cache["crypto:paper"] = broker_factory._cache["paper:shared"]
    monkeypatch.setattr("src.journal.LOG_DIR", tmp_path)

    settings = Settings(
        provider="stub", model="stub", effort="low",
        watchlist=[Instrument("BTC/USDT", "crypto", "1h")],
        lookback=250, interval_seconds=1, risk=RiskConfig(), live=False,
    )
    eng = TradingEngine(settings, use_web_search=False)
    yield eng
    data_factory._cache.clear()
    broker_factory._cache.clear()


def test_approved_decision_reaches_the_broker(engine):
    stub_committee(engine)
    entry = engine.process(engine.settings.watchlist[0])

    assert entry["guard"]["approved"]
    assert entry["order"]["ok"]
    broker = broker_factory.get_broker("crypto", False)
    assert "BTC/USDT" in broker.get_positions()

    # Sized at the 2% limit of 10k equity = $200 notional.
    pos = broker.get_positions()["BTC/USDT"]
    assert pos.quantity * pos.entry_price == pytest.approx(200.0, rel=0.01)
    assert pos.stop_loss == 48_000.0


def test_hold_places_no_order(engine):
    stub_committee(engine, action="hold", position_pct=0.0)
    entry = engine.process(engine.settings.watchlist[0])

    assert not entry["guard"]["approved"]
    assert entry["order"] is None
    assert not broker_factory.get_broker("crypto", False).get_positions()


def test_risk_veto_blocks_even_a_confident_buy(engine):
    stub_committee(engine, verdict="reject", confidence=0.99)
    entry = engine.process(engine.settings.watchlist[0])

    assert not entry["guard"]["approved"]
    assert entry["order"] is None


def test_low_confidence_blocks_order(engine):
    stub_committee(engine, confidence=0.3)
    entry = engine.process(engine.settings.watchlist[0])
    assert not entry["guard"]["approved"]


def test_oversized_model_request_is_clamped(engine):
    # The model asks for 95% of equity; the guard must cut it to 2%.
    stub_committee(engine, position_pct=0.95)
    entry = engine.process(engine.settings.watchlist[0])

    assert entry["guard"]["approved"]
    assert entry["guard"]["position_pct"] == pytest.approx(0.02)


def test_dry_run_never_submits_an_order(engine):
    engine.dry_run = True
    stub_committee(engine)
    entry = engine.process(engine.settings.watchlist[0])

    assert entry["guard"]["approved"]
    assert entry["order"] is None
    assert not broker_factory.get_broker("crypto", False).get_positions()


def test_no_stacking_on_second_cycle(engine):
    stub_committee(engine)
    first = engine.process(engine.settings.watchlist[0])
    second = engine.process(engine.settings.watchlist[0])

    assert first["order"]["ok"]
    assert not second["guard"]["approved"]
    assert any("no stacking" in r for r in second["guard"]["reasons"])


def test_kill_switch_stops_the_cycle(engine, monkeypatch):
    monkeypatch.setattr("src.engine.kill_switch_engaged", lambda: True)
    stub_committee(engine)
    assert engine.run_cycle() == []


def test_cycle_survives_a_failing_instrument(engine):
    stub_committee(engine)

    def boom(*a, **k):
        raise RuntimeError("exchange down")

    data_factory._cache["crypto"].fetch_ohlcv = boom
    entries = engine.run_cycle()

    assert len(entries) == 1
    assert "exchange down" in entries[0]["error"]


def test_journal_line_is_written(engine, tmp_path):
    stub_committee(engine)
    engine.process(engine.settings.watchlist[0])

    lines = list(tmp_path.glob("decisions-*.jsonl"))
    assert lines and lines[0].read_text(encoding="utf-8").strip()


# --------------------------------------------------------------------------- #
# Strategy gate
# --------------------------------------------------------------------------- #

def _with_strategy(engine, **params):
    from src.config import StrategyConfig
    import dataclasses
    engine.settings = dataclasses.replace(
        engine.settings,
        strategy=StrategyConfig(enabled=True, rule="trend_following",
                                params=params),
    )


def test_gate_refusal_skips_the_committee_entirely(engine):
    """The whole point of the gate is cost: when no setup exists, not one
    model call may happen."""
    def explode(*a, **k):
        raise AssertionError("the committee must not be consulted")

    engine.committee.technical.analyse = explode
    engine.committee.context.analyse = explode
    _with_strategy(engine, adx_min=999)  # nothing can satisfy this

    entry = engine.process(engine.settings.watchlist[0])

    assert entry["skipped"] is True
    assert entry["signal"]["fired"] is False
    assert "decision" not in entry
    assert not broker_factory.get_broker("crypto", False).get_positions()


def test_gate_refusal_is_journalled_with_its_reason(engine, tmp_path):
    _with_strategy(engine, adx_min=999)
    engine.process(engine.settings.watchlist[0])

    import json
    line = json.loads(
        next(tmp_path.glob("decisions-*.jsonl")).read_text(encoding="utf-8").strip()
    )
    assert line["skipped"] is True
    assert any("ADX" in f for f in line["signal"]["failed"])


def test_a_passing_gate_lets_the_committee_run(engine):
    stub_committee(engine)
    # Floors low enough that any snapshot satisfies them.
    _with_strategy(engine, adx_min=0, rsi_max=200, rsi_min=-200,
                   require_ema200=False, require_macd=False)

    entry = engine.process(engine.settings.watchlist[0])
    assert "decision" in entry
    assert not entry.get("skipped")


def test_the_gate_is_off_by_default(engine):
    """Existing deployments must not silently change behaviour."""
    assert engine.settings.strategy.enabled is False
    stub_committee(engine)
    entry = engine.process(engine.settings.watchlist[0])
    assert "decision" in entry


def test_the_deliberated_path_records_what_the_gate_saw(engine):
    stub_committee(engine)
    entry = engine.process(engine.settings.watchlist[0])
    assert entry["signal"]["rule"] == "disabled"
