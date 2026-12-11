"""MetaTrader 5 forex backend.

The vendor package is Windows-only and talks to a real terminal over IPC, so
every test here runs against a fake terminal injected in place of it. That
keeps the suite portable and lets us drive the cases a demo account will not
produce on demand: a closed market, a size below the broker's minimum lot, a
stop inside the broker's minimum distance, a rejected order.
"""
from __future__ import annotations

import calendar
import time
from types import SimpleNamespace

import pytest

from src.datafeed import mt5 as mt5mod
from src.execution.live_mt5 import Mt5Broker, _round_down

# --------------------------------------------------------------------------- #
# Fake terminal
# --------------------------------------------------------------------------- #

TIMEFRAMES = (
    "M1 M2 M3 M4 M5 M6 M10 M12 M15 M20 M30 "
    "H1 H2 H3 H4 H6 H8 H12 D1 W1 MN1"
).split()


def _symbol(name, **over):
    base = dict(
        digits=5,
        point=0.00001,
        trade_contract_size=100_000.0,
        volume_min=0.01,
        volume_max=50.0,
        volume_step=0.01,
        trade_stops_level=0,
        filling_mode=2,  # IOC
        trade_mode=1,    # SYMBOL_TRADE_MODE_FULL
        name=name,
    )
    base.update(over)
    return SimpleNamespace(**base)


class FakeMt5:
    """Enough of the MetaTrader5 surface to exercise our adapter."""

    # Constants are declared rather than copied from the real package, so the
    # suite does not require MT5 to be installed.
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1
    SYMBOL_TRADE_MODE_FULL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    TRADE_ACTION_DEAL = 1
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_PLACED = 10008

    def __init__(self):
        for i, name in enumerate(TIMEFRAMES):
            setattr(self, f"TIMEFRAME_{name}", 1000 + i)

        self.symbols = {"EURUSD": _symbol("EURUSD")}
        self.tick = SimpleNamespace(bid=1.08000, ask=1.08020, time=int(time.time()))
        self.account = SimpleNamespace(
            login=5001234, trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            server="Demo-Server", currency="USD", equity=10_000.0, balance=10_000.0,
        )
        self.terminal = SimpleNamespace(trade_allowed=True)
        self.positions: list = []
        self.rates: list = []
        self.sent: list = []
        self.send_result = None
        self.selected: list = []
        self.initialised = False
        self.shutdowns = 0

    # --- connection ---
    def initialize(self, **kw):
        self.init_kwargs = kw
        self.initialised = True
        return True

    def shutdown(self):
        self.shutdowns += 1
        self.initialised = False

    def last_error(self):
        return (0, "ok")

    def terminal_info(self):
        return self.terminal

    def account_info(self):
        return self.account

    # --- symbols ---
    def symbol_info(self, name):
        return self.symbols.get(name)

    def symbols_get(self, group=None):
        if group is None:
            return list(self.symbols.values())
        needle = group.strip("*").upper()
        return [s for s in self.symbols.values() if needle in s.name.upper()]

    def symbol_select(self, name, enable=True):
        self.selected.append(name)
        return name in self.symbols

    def symbol_info_tick(self, name):
        return self.tick

    # --- data ---
    def copy_rates_from_pos(self, name, tf, start, count):
        return self.rates[-count:] if self.rates else self.rates

    def copy_rates_from(self, name, tf, start, count):
        self.range_args = (name, tf, start, count)
        return self.rates[:count]

    # --- trading ---
    def positions_get(self, **kw):
        return self.positions

    def order_send(self, request):
        self.sent.append(request)
        if self.send_result is not None:
            return self.send_result
        return SimpleNamespace(
            retcode=self.TRADE_RETCODE_DONE,
            price=request["price"],
            volume=request["volume"],
            order=99001,
            deal=99002,
            comment="Done",
            _asdict=lambda: {"retcode": self.TRADE_RETCODE_DONE},
        )


def bars(n: int, start_ts: int, step: int = 3600):
    """n synthetic bars, oldest first, closing at 1.08 + i/10000."""
    return [
        (start_ts + i * step, 1.08, 1.0810, 1.0790, 1.08 + i / 10_000, 500, 1, 0)
        for i in range(n)
    ]


@pytest.fixture
def fake(monkeypatch):
    api = FakeMt5()
    monkeypatch.setattr(mt5mod, "_import_mt5", lambda: api)
    mt5mod.reset_session()
    yield api
    mt5mod.reset_session()


@pytest.fixture
def session(fake):
    return mt5mod.Mt5Session(login="", password="", server="", terminal_path="")


@pytest.fixture
def provider(session):
    return mt5mod.Mt5DataProvider(session)


# --------------------------------------------------------------------------- #
# Connection
# --------------------------------------------------------------------------- #

def test_connects_without_credentials(session, fake):
    """An already-logged-in terminal is the no-API-key path we advertise."""
    session.ensure()
    assert fake.initialised
    assert "login" not in fake.init_kwargs


def test_credentials_are_passed_through_when_present(fake):
    s = mt5mod.Mt5Session(login="5001234", password="pw", server="Demo-Server")
    s.ensure()
    assert fake.init_kwargs["login"] == 5001234
    assert fake.init_kwargs["server"] == "Demo-Server"


def test_non_numeric_login_is_rejected_early(fake):
    s = mt5mod.Mt5Session(login="my-account", password="pw", server="S")
    with pytest.raises(RuntimeError, match="numeric account number"):
        s.ensure()


def test_failed_initialize_explains_itself(fake):
    fake.initialize = lambda **kw: False
    s = mt5mod.Mt5Session(login="", password="", server="")
    with pytest.raises(RuntimeError, match="did not connect"):
        s.ensure()


def test_no_logged_in_account_is_reported(fake):
    fake.account_info = lambda: None
    s = mt5mod.Mt5Session(login="", password="", server="")
    with pytest.raises(RuntimeError, match="no account is logged in"):
        s.ensure()


def test_shutdown_waits_for_the_last_consumer(session, fake):
    session.ensure()          # provider
    session.retain()          # broker
    session.close()
    assert fake.shutdowns == 0, "one consumer leaving must not kill the connection"
    session.close()
    assert fake.shutdowns == 1


# --------------------------------------------------------------------------- #
# Symbol resolution
# --------------------------------------------------------------------------- #

def test_underscored_config_symbol_maps_to_broker_name(session, fake):
    assert session.resolve_symbol("EUR_USD") == "EURUSD"
    assert "EURUSD" in fake.selected


def test_broker_suffix_is_discovered(session, fake):
    fake.symbols = {"EURUSD.a": _symbol("EURUSD.a")}
    assert session.resolve_symbol("EUR_USD") == "EURUSD.a"


def test_shortest_match_wins(session, fake):
    fake.symbols = {
        "EURUSD.pro": _symbol("EURUSD.pro"),
        "EURUSDm": _symbol("EURUSDm"),
    }
    assert session.resolve_symbol("EUR_USD") == "EURUSDm"


def test_unknown_symbol_names_where_to_look(session, fake):
    with pytest.raises(RuntimeError, match="no symbol matching"):
        session.resolve_symbol("GBP_NZD")


def test_resolution_is_cached(session, fake):
    session.resolve_symbol("EUR_USD")
    before = len(fake.selected)
    session.resolve_symbol("EUR_USD")
    assert len(fake.selected) == before


# --------------------------------------------------------------------------- #
# Timeframes
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "given,expected",
    [
        ("H1", "H1"), ("h1", "H1"), ("1h", "H1"),      # MT5 / lower / ccxt
        ("M15", "M15"), ("15m", "M15"),
        ("D", "D1"), ("D1", "D1"), ("1d", "D1"),       # OANDA bare D
        ("W", "W1"), ("M", "MN1"),                     # OANDA week / month
    ],
)
def test_timeframe_spellings(session, fake, given, expected):
    assert session.timeframe(given) == getattr(fake, f"TIMEFRAME_{expected}")


def test_unsupported_timeframe_is_rejected(session):
    with pytest.raises(ValueError, match="unsupported timeframe"):
        session.timeframe("H7")


# --------------------------------------------------------------------------- #
# Candles
# --------------------------------------------------------------------------- #

def test_forming_candle_is_dropped(provider, fake):
    now = int(time.time())
    fake.rates = bars(6, now - 6 * 3600)
    df = provider.fetch_ohlcv("EUR_USD", "H1", 5)

    assert len(df) == 5
    # The newest bar returned by the terminal is still forming.
    assert df["close"].iloc[-1] == pytest.approx(1.08 + 4 / 10_000)


def test_candles_have_the_expected_shape(provider, fake):
    fake.rates = bars(4, int(time.time()) - 4 * 3600)
    df = provider.fetch_ohlcv("EUR_USD", "H1", 3)
    assert list(df.columns) == [
        "timestamp", "open", "high", "low", "close", "volume"
    ]
    assert str(df["timestamp"].dt.tz) == "UTC"
    assert df["timestamp"].is_monotonic_increasing


def test_no_candles_raises(provider, fake):
    fake.rates = []
    with pytest.raises(RuntimeError, match="no candles"):
        provider.fetch_ohlcv("EUR_USD", "H1", 10)


def test_server_clock_offset_is_removed_from_bar_times(provider, fake, session):
    """A broker on UTC+2 labels bars two hours ahead; scoring must not inherit that."""
    fake.tick.time = int(time.time()) + 7200
    assert session.server_offset("EUR_USD") == pytest.approx(7200)

    stamp = 1_762_000_000
    fake.rates = bars(2, stamp)
    df = provider.fetch_ohlcv("EUR_USD", "H1", 1)
    assert df["timestamp"].iloc[0].timestamp() == pytest.approx(stamp - 7200)


def test_stale_tick_does_not_produce_a_bogus_offset(session, fake):
    # A Friday-close tick read on Sunday looks like a 48h time zone.
    fake.tick.time = int(time.time()) - 48 * 3600
    assert session.server_offset("EUR_USD") == 0.0


def test_history_lookup_converts_the_start_into_server_time(provider, fake, session):
    fake.tick.time = int(time.time()) + 7200
    fake.rates = bars(3, 1_762_000_000)
    provider.fetch_ohlcv_since("EUR_USD", "H1", 1_762_000_000_000, limit=3)

    _, _, start, count = fake.range_args
    assert count == 3
    # MT5 reads a naive datetime as UTC, so the value must be naive - and
    # timegm, not .timestamp(), is how you read a naive-UTC stamp back.
    assert start.tzinfo is None
    assert calendar.timegm(start.timetuple()) == 1_762_000_000 + 7200


def test_history_lookup_tolerates_no_data(provider, fake):
    fake.rates = []
    df = provider.fetch_ohlcv_since("EUR_USD", "H1", 1_762_000_000_000)
    assert df.empty
    assert "close" in df.columns


# --------------------------------------------------------------------------- #
# Pricing
# --------------------------------------------------------------------------- #

def test_price_is_the_mid(provider, fake):
    assert provider.fetch_price("EUR_USD") == pytest.approx(1.0801)


def test_closed_market_is_not_reported_as_a_price(provider, fake):
    fake.tick.bid = 0.0
    fake.tick.ask = 0.0
    with pytest.raises(RuntimeError, match="market closed"):
        provider.fetch_price("EUR_USD")


# --------------------------------------------------------------------------- #
# Sizing
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "value,step,expected",
    [(0.0549, 0.01, 0.05), (0.07, 0.01, 0.07), (0.3, 0.1, 0.3), (1.99, 1.0, 1.0)],
)
def test_round_down_never_rounds_up(value, step, expected):
    assert _round_down(value, step) == pytest.approx(expected)


@pytest.fixture
def broker(session, fake):
    session.ensure()
    return Mt5Broker(session)


def test_units_become_lots(broker, fake):
    result = broker.place_order("EUR_USD", "buy", 5_000, price=1.08)
    assert result.ok
    assert fake.sent[-1]["volume"] == pytest.approx(0.05)
    # Reported back in units, so the guard's exposure maths stays consistent.
    assert result.quantity == pytest.approx(5_000)


def test_size_is_rounded_down_to_the_volume_step(broker, fake):
    broker.place_order("EUR_USD", "buy", 5_490, price=1.08)
    assert fake.sent[-1]["volume"] == pytest.approx(0.05)


def test_size_below_the_minimum_lot_is_refused_not_rounded_up(broker, fake):
    """2% of a $10k account is ~185 units - far under 0.01 lots.

    Rounding up to the broker's minimum would place a position roughly six
    times the approved size, so the order must be refused instead.
    """
    result = broker.place_order("EUR_USD", "buy", 185, price=1.08)
    assert not result.ok
    assert not fake.sent, "nothing may reach the terminal"
    assert "below this broker's minimum" in result.message
    assert "1,080" in result.message  # the notional it would have taken


def test_size_is_capped_at_the_brokers_maximum(broker, fake):
    broker.place_order("EUR_USD", "buy", 10_000_000, price=1.08)
    assert fake.sent[-1]["volume"] == pytest.approx(50.0)


# --------------------------------------------------------------------------- #
# Orders
# --------------------------------------------------------------------------- #

def test_buy_uses_the_ask_and_sell_the_bid(broker, fake):
    broker.place_order("EUR_USD", "buy", 5_000, price=1.08)
    assert fake.sent[-1]["price"] == pytest.approx(1.08020)
    broker.place_order("EUR_USD", "sell", 5_000, price=1.08)
    assert fake.sent[-1]["price"] == pytest.approx(1.08000)
    assert fake.sent[-1]["type"] == fake.ORDER_TYPE_SELL


def test_stops_are_attached_and_rounded_to_the_symbol_precision(broker, fake):
    broker.place_order(
        "EUR_USD", "buy", 5_000, price=1.08,
        stop_loss=1.075123456, take_profit=1.090987654,
    )
    sent = fake.sent[-1]
    assert sent["sl"] == pytest.approx(1.07512)
    assert sent["tp"] == pytest.approx(1.09099)


def test_stop_inside_the_brokers_minimum_distance_is_refused(session, fake):
    fake.symbols = {"EURUSD": _symbol("EURUSD", trade_stops_level=100)}
    session.ensure()
    broker = Mt5Broker(session)

    result = broker.place_order(
        "EUR_USD", "buy", 5_000, price=1.08, stop_loss=1.0797
    )
    assert not result.ok
    assert not fake.sent
    assert "exceed the approved risk" in result.message


def test_filling_mode_follows_what_the_broker_supports(session, fake):
    fake.symbols = {"EURUSD": _symbol("EURUSD", filling_mode=1)}  # FOK only
    session.ensure()
    Mt5Broker(session).place_order("EUR_USD", "buy", 5_000, price=1.08)
    assert fake.sent[-1]["type_filling"] == fake.ORDER_FILLING_FOK


def test_rejection_is_surfaced_with_the_retcode(broker, fake):
    fake.send_result = SimpleNamespace(
        retcode=10019, comment="No money", price=0, volume=0, order=0, deal=0,
        _asdict=lambda: {"retcode": 10019},
    )
    result = broker.place_order("EUR_USD", "buy", 5_000, price=1.08)
    assert not result.ok
    assert "10019" in result.message and "No money" in result.message


def test_order_send_returning_nothing_is_handled(broker, fake):
    fake.order_send = lambda request: None
    result = broker.place_order("EUR_USD", "buy", 5_000, price=1.08)
    assert not result.ok
    assert "order_send failed" in result.message


def test_symbol_closed_for_trading_is_refused(session, fake):
    fake.symbols = {"EURUSD": _symbol("EURUSD", trade_mode=0)}  # disabled
    session.ensure()
    result = Mt5Broker(session).place_order("EUR_USD", "buy", 5_000, price=1.08)
    assert not result.ok
    assert "not open for full trading" in result.message


def test_orders_are_tagged_with_our_magic_number(broker, fake):
    broker.place_order("EUR_USD", "buy", 5_000, price=1.08)
    assert fake.sent[-1]["magic"] == 770118


# --------------------------------------------------------------------------- #
# Account state
# --------------------------------------------------------------------------- #

def test_equity_comes_from_the_account(broker, fake):
    fake.account.equity = 12_345.67
    assert broker.get_equity() == pytest.approx(12_345.67)


def test_demo_account_is_labelled(broker):
    assert broker.demo
    assert broker.name == "mt5:demo:5001234"


def test_real_account_is_labelled(session, fake):
    fake.account.trade_mode = fake.ACCOUNT_TRADE_MODE_REAL
    session.ensure()
    broker = Mt5Broker(session)
    assert not broker.demo
    assert broker.name.startswith("mt5:real:")


def test_positions_come_back_in_config_names_and_units(broker, fake, session):
    fake.symbols = {"EURUSD.a": _symbol("EURUSD.a")}
    session._symbols.clear()
    session.resolve_symbol("EUR_USD")

    fake.positions = [
        SimpleNamespace(
            symbol="EURUSD.a", type=fake.POSITION_TYPE_BUY, volume=0.05,
            price_open=1.07950, sl=1.07500, tp=1.09000, time=1_762_000_000,
        )
    ]
    positions = broker.get_positions()

    # Keyed as the watchlist spells it, not as the broker does: the guard's
    # no-stacking check compares against the configured symbol.
    assert set(positions) == {"EUR_USD"}
    pos = positions["EUR_USD"]
    assert pos.side == "long"
    assert pos.quantity == pytest.approx(5_000)
    assert pos.stop_loss == pytest.approx(1.075)


def test_short_position_is_read_as_short(broker, fake):
    fake.positions = [
        SimpleNamespace(
            symbol="EURUSD", type=fake.POSITION_TYPE_SELL, volume=0.02,
            price_open=1.08, sl=0.0, tp=0.0, time=1_762_000_000,
        )
    ]
    pos = broker.get_positions()["EURUSD"]
    assert pos.side == "short"
    assert pos.stop_loss is None


def test_no_positions_is_an_empty_mapping(broker, fake):
    fake.positions = None
    assert broker.get_positions() == {}


# --------------------------------------------------------------------------- #
# Hedging accounts: several positions on one symbol
# --------------------------------------------------------------------------- #

def _leg(symbol, kind, volume, price, sl=0.0, tp=0.0, time=1_762_000_000):
    return SimpleNamespace(symbol=symbol, type=kind, volume=volume,
                           price_open=price, sl=sl, tp=tp, time=time)


def test_two_longs_on_one_symbol_are_summed(broker, fake):
    """A netting account cannot do this; a hedging demo account can.

    Keeping only the last leg would under-report exposure and let the guard
    approve a position the account cannot carry.
    """
    fake.positions = [
        _leg("EURUSD", fake.POSITION_TYPE_BUY, 0.02, 1.0800),
        _leg("EURUSD", fake.POSITION_TYPE_BUY, 0.03, 1.0900),
    ]
    pos = broker.get_positions()["EURUSD"]
    assert pos.side == "long"
    assert pos.quantity == pytest.approx(5_000)
    # Weighted by size, not a plain mean: (0.02*1.08 + 0.03*1.09) / 0.05
    assert pos.entry_price == pytest.approx(1.086)


def test_opposing_legs_net_off(broker, fake):
    fake.positions = [
        _leg("EURUSD", fake.POSITION_TYPE_BUY, 0.05, 1.0800),
        _leg("EURUSD", fake.POSITION_TYPE_SELL, 0.02, 1.0900),
    ]
    pos = broker.get_positions()["EURUSD"]
    assert pos.side == "long"
    assert pos.quantity == pytest.approx(3_000)


def test_net_short_is_reported_short(broker, fake):
    fake.positions = [
        _leg("EURUSD", fake.POSITION_TYPE_BUY, 0.01, 1.0800),
        _leg("EURUSD", fake.POSITION_TYPE_SELL, 0.04, 1.0900),
    ]
    pos = broker.get_positions()["EURUSD"]
    assert pos.side == "short"
    assert pos.quantity == pytest.approx(3_000)


def test_fully_hedged_symbol_stays_visible_to_the_guard(broker, fake):
    """Net zero still ties up capital, and the no-stacking check keys off
    presence - so the symbol must not disappear."""
    fake.positions = [
        _leg("EURUSD", fake.POSITION_TYPE_BUY, 0.03, 1.0800),
        _leg("EURUSD", fake.POSITION_TYPE_SELL, 0.03, 1.0900),
    ]
    positions = broker.get_positions()
    assert "EURUSD" in positions
    # Gross, not zero: erring towards over-reporting risk.
    assert positions["EURUSD"].quantity == pytest.approx(6_000)


def test_stops_are_not_invented_for_multi_leg_positions(broker, fake):
    fake.positions = [
        _leg("EURUSD", fake.POSITION_TYPE_BUY, 0.01, 1.08, sl=1.07, tp=1.09),
        _leg("EURUSD", fake.POSITION_TYPE_BUY, 0.01, 1.08, sl=1.05, tp=1.11),
    ]
    pos = broker.get_positions()["EURUSD"]
    assert pos.stop_loss is None and pos.take_profit is None


def test_single_leg_still_reports_its_stop(broker, fake):
    fake.positions = [
        _leg("EURUSD", fake.POSITION_TYPE_BUY, 0.01, 1.08, sl=1.07, tp=1.09)
    ]
    pos = broker.get_positions()["EURUSD"]
    assert pos.stop_loss == pytest.approx(1.07)


def test_manual_trades_are_counted_too(broker, fake):
    """positions_get() is not filtered by magic number, so a trade the user
    placed by hand in the terminal is visible to the risk guard. That is
    deliberate: it is the user's capital at risk either way."""
    fake.positions = [
        _leg("EURUSD", fake.POSITION_TYPE_BUY, 0.02, 1.08),
        _leg("GBPUSD", fake.POSITION_TYPE_SELL, 0.01, 1.32),
    ]
    fake.symbols["GBPUSD"] = _symbol("GBPUSD")
    assert set(broker.get_positions()) == {"EURUSD", "GBPUSD"}
