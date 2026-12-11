"""Paper broker accounting, stops and persistence."""
from __future__ import annotations

import pytest

from src.execution.paper import FEE_RATE, SLIPPAGE, PaperBroker


@pytest.fixture
def broker(tmp_path):
    return PaperBroker(starting_cash=10_000.0, state_file=tmp_path / "pf.json")


def test_buy_reduces_cash_and_opens_position(broker):
    result = broker.place_order("BTC/USDT", "buy", 0.1, price=50_000.0)
    assert result.ok

    expected_fill = 50_000.0 * (1 + SLIPPAGE)
    notional = expected_fill * 0.1
    assert result.price == pytest.approx(expected_fill)
    assert broker.cash == pytest.approx(10_000.0 - notional - notional * FEE_RATE)
    assert broker.positions["BTC/USDT"].side == "long"


def test_order_rejected_when_cash_insufficient(broker):
    result = broker.place_order("BTC/USDT", "buy", 10.0, price=50_000.0)
    assert not result.ok
    assert "insufficient cash" in result.message
    assert not broker.positions


def test_zero_quantity_rejected(broker):
    assert not broker.place_order("BTC/USDT", "buy", 0.0, price=50_000.0).ok


def test_profitable_round_trip_increases_equity(broker):
    broker.place_order("BTC/USDT", "buy", 0.1, price=50_000.0)
    broker.close_position("BTC/USDT", 60_000.0, "manual")

    assert not broker.positions
    assert broker.realised_pnl > 0
    assert broker.get_equity() > 10_000.0


def test_losing_round_trip_decreases_equity(broker):
    broker.place_order("BTC/USDT", "buy", 0.1, price=50_000.0)
    broker.close_position("BTC/USDT", 40_000.0, "manual")
    assert broker.realised_pnl < 0
    assert broker.get_equity() < 10_000.0


def test_stop_loss_triggers_on_mark_to_market(broker):
    broker.place_order("BTC/USDT", "buy", 0.1, price=50_000.0, stop_loss=48_000.0)
    events = broker.mark_to_market({"BTC/USDT": 47_500.0})

    assert events == ["BTC/USDT stopped out"]
    assert not broker.positions
    assert broker.realised_pnl < 0


def test_take_profit_triggers_on_mark_to_market(broker):
    broker.place_order("BTC/USDT", "buy", 0.1, price=50_000.0, take_profit=55_000.0)
    events = broker.mark_to_market({"BTC/USDT": 56_000.0})

    assert events == ["BTC/USDT target hit"]
    assert not broker.positions
    assert broker.realised_pnl > 0


def test_short_stop_triggers_above_entry(broker):
    """A short is stopped out when price rises, not falls."""
    broker.place_order("BTC/USDT", "sell", 0.1, price=50_000.0, stop_loss=52_000.0)
    assert broker.positions["BTC/USDT"].side == "short"

    assert broker.mark_to_market({"BTC/USDT": 51_000.0}) == []
    assert broker.mark_to_market({"BTC/USDT": 52_500.0}) == ["BTC/USDT stopped out"]


def test_short_target_triggers_below_entry(broker):
    broker.place_order("BTC/USDT", "sell", 0.1, price=50_000.0, take_profit=45_000.0)
    assert broker.mark_to_market({"BTC/USDT": 44_000.0}) == ["BTC/USDT target hit"]
    assert broker.realised_pnl > 0


def test_short_unrealised_pnl_is_inverted(broker):
    broker.place_order("BTC/USDT", "sell", 0.1, price=50_000.0)
    pos = broker.positions["BTC/USDT"]
    assert pos.unrealised_pnl(45_000.0) > 0
    assert pos.unrealised_pnl(55_000.0) < 0


def test_position_without_levels_is_never_auto_closed(broker):
    broker.place_order("BTC/USDT", "buy", 0.1, price=50_000.0)
    assert broker.mark_to_market({"BTC/USDT": 1.0}) == []
    assert "BTC/USDT" in broker.positions


def test_position_untouched_between_stop_and_target(broker):
    broker.place_order(
        "BTC/USDT", "buy", 0.1, price=50_000.0,
        stop_loss=48_000.0, take_profit=55_000.0,
    )
    assert broker.mark_to_market({"BTC/USDT": 51_000.0}) == []
    assert "BTC/USDT" in broker.positions


def test_state_survives_restart(tmp_path):
    path = tmp_path / "pf.json"
    first = PaperBroker(starting_cash=10_000.0, state_file=path)
    first.place_order("ETH/USDT", "buy", 1.0, price=3_000.0)

    second = PaperBroker(starting_cash=10_000.0, state_file=path)
    assert "ETH/USDT" in second.positions
    assert second.cash == pytest.approx(first.cash)
    assert second.positions["ETH/USDT"].quantity == pytest.approx(1.0)


def test_corrupt_state_file_does_not_crash(tmp_path):
    path = tmp_path / "pf.json"
    path.write_text("{ not json", encoding="utf-8")
    broker = PaperBroker(starting_cash=5_000.0, state_file=path)
    assert broker.cash == 5_000.0
    assert not broker.positions


def test_unrealised_pnl_reflects_price_move(broker):
    broker.place_order("BTC/USDT", "buy", 0.1, price=50_000.0)
    pos = broker.positions["BTC/USDT"]
    assert pos.unrealised_pnl(55_000.0) > 0
    assert pos.unrealised_pnl(45_000.0) < 0


def test_reload_if_changed_picks_up_an_external_write(tmp_path):
    """A second process (the CLI) writes a trade; a reader must see it."""
    path = tmp_path / "pf.json"
    writer = PaperBroker(starting_cash=100.0, state_file=path)
    reader = PaperBroker(starting_cash=100.0, state_file=path)

    writer.place_order("EUR_USD", "sell", 18.0, price=1.10,
                       stop_loss=1.11, take_profit=1.08)

    assert not reader.get_positions()        # stale in-memory copy
    reader.reload_if_changed()
    assert "EUR_USD" in reader.get_positions()
    assert reader.cash < 100.0


def test_reload_if_changed_is_a_noop_without_a_write(tmp_path):
    path = tmp_path / "pf.json"
    b = PaperBroker(starting_cash=100.0, state_file=path)
    b.place_order("BTC/USDT", "buy", 0.001, price=50_000.0)
    b.reload_if_changed()
    b.reload_if_changed()
    assert len(b.get_positions()) == 1
