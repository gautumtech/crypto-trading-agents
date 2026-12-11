"""Manual user-directed trades."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import manual
from src.config import Instrument, RiskConfig, Settings
from src.datafeed import factory as data_factory
from src.datafeed.base import MarketDataProvider
from src.execution import factory as broker_factory
from src.execution.paper import PaperBroker


class FakeForex(MarketDataProvider):
    market = "forex"
    def fetch_ohlcv(self, symbol, timeframe, limit):
        close = pd.Series(1.10 + np.cumsum(np.full(250, 0.0)) * 0)
        return pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=250, freq="h", tz="UTC"),
            "open": close, "high": close * 1.002, "low": close * 0.998,
            "close": close, "volume": pd.Series(np.full(250, 1000.0)),
        })
    def fetch_price(self, symbol):
        return 1.10


@pytest.fixture
def settings(tmp_path, monkeypatch):
    data_factory._cache["forex"] = FakeForex()
    broker_factory._cache["paper:shared"] = PaperBroker(
        starting_cash=100.0, state_file=tmp_path / "pf.json")
    monkeypatch.setattr("src.journal.LOG_DIR", tmp_path)
    s = Settings(
        provider="stub", model="stub", effort="low",
        watchlist=[Instrument("EUR_USD", "forex", "H1")],
        lookback=250, interval_seconds=1, risk=RiskConfig(), live=False,
    )
    yield s
    data_factory._cache.clear()
    broker_factory._cache.clear()


def test_sell_plan_puts_stop_above_and_target_below(settings):
    plan = manual.build_plan("EUR_USD", "sell", 20.0, settings)
    assert plan.side == "sell"
    assert plan.quantity == pytest.approx(20.0 / 1.10)
    assert plan.stop_loss > plan.price       # a short is protected ABOVE
    assert plan.take_profit < plan.price


def test_buy_plan_mirrors_it(settings):
    plan = manual.build_plan("EUR_USD", "buy", 20.0, settings)
    assert plan.stop_loss < plan.price
    assert plan.take_profit > plan.price


def test_place_fills_on_the_paper_broker(settings):
    plan, order = manual.place("EUR_USD", "sell", 20.0, settings)
    assert order.ok
    broker = broker_factory.get_broker("forex", False)
    pos = broker.get_positions()["EUR_USD"]
    assert pos.side == "short"
    assert pos.stop_loss == plan.stop_loss


def test_manual_trade_is_journalled(settings, tmp_path):
    manual.place("EUR_USD", "sell", 20.0, settings)
    import json
    line = json.loads(next(tmp_path.glob("decisions-*.jsonl")
                           ).read_text(encoding="utf-8").strip())
    assert line["manual"] is True
    assert line["decision"]["action"] == "sell"


def test_dry_run_places_nothing(settings):
    plan, order = manual.place("EUR_USD", "sell", 20.0, settings, dry_run=True)
    assert order is None
    assert not broker_factory.get_broker("forex", False).get_positions()


def test_bad_side_is_rejected(settings):
    with pytest.raises(ValueError, match="buy.*sell|side must"):
        manual.build_plan("EUR_USD", "hold", 20.0, settings)


def test_nonpositive_notional_is_rejected(settings):
    with pytest.raises(ValueError, match="positive"):
        manual.build_plan("EUR_USD", "sell", 0.0, settings)


# --------------------------------------------------------------------------- #
# Manual close
# --------------------------------------------------------------------------- #

def test_close_realises_the_position(settings):
    manual.place("EUR_USD", "sell", 20.0, settings)
    assert "EUR_USD" in broker_factory.get_broker("forex", False).get_positions()

    res = manual.close("EUR_USD", settings)
    assert res["ok"]
    assert "EUR_USD" not in broker_factory.get_broker("forex", False).get_positions()


def test_close_unknown_symbol_is_reported(settings):
    res = manual.close("EUR_USD", settings)
    assert not res["ok"] and "no open position" in res["message"]


def test_close_falls_back_to_entry_when_feed_is_down(settings, monkeypatch):
    manual.place("EUR_USD", "sell", 20.0, settings)

    def dead(*a, **k):
        raise RuntimeError("feed down")
    # Break the price feed so close must use the entry-price fallback.
    monkeypatch.setattr(manual.data_factory.get_provider("forex"),
                        "fetch_price", dead)
    res = manual.close("EUR_USD", settings)
    assert res["ok"] and res["priced_at_entry"] is True
