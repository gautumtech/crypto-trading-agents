"""The deterministic entry gate.

These are the cheapest tests in the suite and the ones that matter most for
cost: every cycle the gate refuses is a cycle that calls no model at all.
"""
from __future__ import annotations

import pytest

from src.config import StrategyConfig
from src.strategy import RULES, Signal, evaluate, trend_following

DEFAULTS = {"adx_min": 20, "rsi_max": 70, "rsi_min": 30,
            "require_ema200": True, "require_macd": True}


def snap(**over) -> dict:
    """An uptrend that satisfies every long condition, before overrides."""
    base = {
        "ema_20": 105.0, "ema_50": 100.0, "ema_200": 95.0,
        "adx_14": 30.0, "rsi_14": 55.0, "macd_histogram": 1.5,
    }
    base.update(over)
    return base


def down(**over) -> dict:
    base = {
        "ema_20": 95.0, "ema_50": 100.0, "ema_200": 105.0,
        "adx_14": 30.0, "rsi_14": 45.0, "macd_histogram": -1.5,
    }
    base.update(over)
    return base


# --------------------------------------------------------------------------- #
# Firing
# --------------------------------------------------------------------------- #

def test_clean_uptrend_fires_long():
    sig = trend_following(snap(), DEFAULTS)
    assert sig.direction == "long"
    assert sig.fired
    assert not sig.failed


def test_clean_downtrend_fires_short():
    sig = trend_following(down(), DEFAULTS)
    assert sig.direction == "short"
    assert sig.fired


def test_a_signal_explains_itself():
    """The reason is journalled, so it has to name actual readings."""
    sig = trend_following(snap(), DEFAULTS)
    joined = " ".join(sig.passed)
    assert "ADX 30.0 >= 20" in joined
    assert "RSI 55.0 < 70" in joined
    assert "EMA20" in joined and "EMA50" in joined


# --------------------------------------------------------------------------- #
# Refusing
# --------------------------------------------------------------------------- #

def test_chop_is_refused_on_adx():
    """The BTC reading that prompted this gate: ADX 10.8, no trend at all."""
    sig = trend_following(snap(adx_14=10.8), DEFAULTS)
    assert not sig.fired
    assert any("ADX 10.8 >= 20" in f for f in sig.failed)


def test_stretched_move_is_refused_on_rsi():
    sig = trend_following(snap(rsi_14=78.0), DEFAULTS)
    assert not sig.fired
    assert any("RSI 78.0 < 70" in f for f in sig.failed)


def test_mixed_moving_averages_are_refused():
    # Short-term up, long-term still down: not an established trend.
    sig = trend_following(snap(ema_200=110.0), DEFAULTS)
    assert not sig.fired


def test_momentum_must_agree():
    sig = trend_following(snap(macd_histogram=-0.2), DEFAULTS)
    assert not sig.fired
    assert any("MACD" in f for f in sig.failed)


def test_the_closer_side_is_the_one_explained():
    """With an uptrend failing on one condition, the report should talk about
    the long case - not list every short condition the market obviously fails."""
    sig = trend_following(snap(rsi_14=78.0), DEFAULTS)
    assert len(sig.passed) > len(sig.failed)
    assert any("EMA20" in p for p in sig.passed)


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #

def test_adx_floor_is_configurable():
    loose = dict(DEFAULTS, adx_min=10)
    assert trend_following(snap(adx_14=10.8), loose).fired


def test_ema200_filter_can_be_turned_off():
    relaxed = dict(DEFAULTS, require_ema200=False)
    assert trend_following(snap(ema_200=110.0), relaxed).fired


def test_macd_filter_can_be_turned_off():
    relaxed = dict(DEFAULTS, require_macd=False)
    assert trend_following(snap(macd_histogram=-0.2), relaxed).fired


# --------------------------------------------------------------------------- #
# Missing data
# --------------------------------------------------------------------------- #

def test_a_missing_indicator_never_fires_a_trade():
    """A short history leaves EMA200 as None. Absent evidence is not a
    setup - it must refuse rather than skip the condition."""
    sig = trend_following(snap(ema_200=None), DEFAULTS)
    assert not sig.fired
    assert any("unavailable" in f for f in sig.failed)


def test_an_empty_snapshot_is_refused_not_crashed():
    sig = trend_following({}, DEFAULTS)
    assert not sig.fired


# --------------------------------------------------------------------------- #
# Wiring
# --------------------------------------------------------------------------- #

def test_disabled_gate_lets_everything_through():
    """Turning the gate off must restore the previous behaviour exactly."""
    sig = evaluate(snap(adx_14=1.0), StrategyConfig(enabled=False))
    assert sig.fired
    assert sig.direction == "any"


def test_enabled_gate_uses_the_named_rule():
    cfg = StrategyConfig(enabled=True, rule="trend_following", params=DEFAULTS)
    assert evaluate(snap(), cfg).direction == "long"


def test_unknown_rule_fails_loudly_at_the_first_cycle():
    cfg = StrategyConfig(enabled=True, rule="moon_phase")
    with pytest.raises(ValueError, match="unknown strategy rule"):
        evaluate(snap(), cfg)


def test_every_registered_rule_returns_a_signal():
    for name, rule in RULES.items():
        out = rule(snap(), DEFAULTS)
        assert isinstance(out, Signal), name
        assert out.direction in ("long", "short", "none"), name


def test_signal_serialises_for_the_journal():
    data = trend_following(snap(), DEFAULTS).as_dict()
    assert data["fired"] is True
    assert data["rule"] == "trend_following"
    assert isinstance(data["passed"], list)
