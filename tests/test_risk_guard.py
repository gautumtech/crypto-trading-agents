"""The risk guard is the last line of defence - test it like one."""
from __future__ import annotations

import pytest

from src.agents.schemas import RiskAssessment, TradeDecision
from src.config import RiskConfig
from src.risk import guard

CFG = RiskConfig(
    max_position_pct=0.02,
    max_total_exposure_pct=0.20,
    max_open_positions=3,
    max_daily_loss_pct=0.03,
    min_confidence=0.65,
)


def decision(**kw) -> TradeDecision:
    base = dict(
        action="buy", confidence=0.80, position_pct=0.02,
        stop_loss=95.0, take_profit=110.0, rationale="test", dissent="test",
    )
    return TradeDecision(**{**base, **kw})


def risk(**kw) -> RiskAssessment:
    base = dict(verdict="approve", max_position_pct=0.02, concerns=[], reasoning="test")
    return RiskAssessment(**{**base, **kw})


def evaluate(d=None, r=None, **kw):
    params = dict(
        price=100.0, equity=10_000.0, open_positions=0,
        total_exposure_pct=0.0, daily_pnl_pct=0.0,
        has_position_in_symbol=False,
    )
    params.update(kw)
    return guard.evaluate(d or decision(), r or risk(), CFG, **params)


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #

def test_clean_trade_is_approved():
    result = evaluate()
    assert result.approved
    assert result.position_pct == pytest.approx(0.02)


def test_hold_never_trades():
    result = evaluate(decision(action="hold", position_pct=0.0))
    assert not result.approved
    assert result.position_pct == 0.0


# --------------------------------------------------------------------------- #
# Hard limits
# --------------------------------------------------------------------------- #

def test_risk_manager_veto_blocks_trade():
    result = evaluate(r=risk(verdict="reject"))
    assert not result.approved
    assert any("vetoed" in r for r in result.reasons)


def test_low_confidence_blocks_trade():
    result = evaluate(decision(confidence=0.50))
    assert not result.approved
    assert any("confidence" in r for r in result.reasons)


def test_oversized_request_is_capped_to_config_limit():
    # The model asks for 50% of equity; the guard must clamp to 2%.
    result = evaluate(decision(position_pct=0.50))
    assert result.approved
    assert result.position_pct == pytest.approx(CFG.max_position_pct)


def test_reduce_verdict_caps_size():
    result = evaluate(
        decision(position_pct=0.02), risk(verdict="reduce", max_position_pct=0.005)
    )
    assert result.approved
    assert result.position_pct == pytest.approx(0.005)


def test_daily_loss_limit_halts_trading():
    result = evaluate(daily_pnl_pct=-0.035)
    assert not result.approved
    assert "halted for the day" in result.reasons[0]


def test_daily_loss_just_inside_limit_still_trades():
    assert evaluate(daily_pnl_pct=-0.029).approved


def test_max_open_positions_blocks_new_symbol():
    result = evaluate(open_positions=3)
    assert not result.approved
    assert any("already holding" in r for r in result.reasons)


def test_existing_position_prevents_stacking():
    result = evaluate(open_positions=1, has_position_in_symbol=True)
    assert not result.approved
    assert any("no stacking" in r for r in result.reasons)


def test_exposure_headroom_trims_rather_than_blocks():
    # 19.5% deployed of a 20% ceiling leaves 0.5% headroom.
    result = evaluate(decision(position_pct=0.02), total_exposure_pct=0.195)
    assert result.approved
    assert result.position_pct == pytest.approx(0.005)


def test_exposure_at_ceiling_blocks():
    result = evaluate(total_exposure_pct=0.20)
    assert not result.approved
    assert any("total exposure" in r for r in result.reasons)


def test_zero_equity_blocks():
    result = evaluate(equity=0.0)
    assert not result.approved


def test_dust_notional_blocked_when_ceiling_cannot_cover_it():
    # 2% of $100 is $2, and the 2% ceiling cannot be raised to the $10 floor.
    result = evaluate(equity=100.0)
    assert not result.approved
    assert any("below the 10 minimum" in r for r in result.reasons)


def test_small_account_trade_is_raised_to_the_minimum_order():
    """On a $100 account a generous ceiling lets a sub-minimum order be bumped
    up to the exchange floor rather than refused."""
    cfg = RiskConfig(
        max_position_pct=0.15, max_total_exposure_pct=0.45,
        max_open_positions=3, min_confidence=0.65, min_order_usd=10.0,
    )
    # Trader asks for 2% = $2; guard should raise it to $10 = 10%.
    result = guard.evaluate(
        decision(position_pct=0.02), risk(max_position_pct=0.15), cfg,
        price=100.0, equity=100.0, open_positions=0,
        total_exposure_pct=0.0, daily_pnl_pct=0.0, has_position_in_symbol=False,
    )
    assert result.approved
    assert result.position_pct == pytest.approx(0.10)
    assert result.position_pct * 100 == pytest.approx(10.0)  # $10 order
    assert any("raised to the 10 minimum" in r for r in result.reasons)


def test_bump_never_exceeds_the_ceiling():
    """If even the ceiling is under the floor, the trade is refused, never
    bumped past what was approved."""
    cfg = RiskConfig(
        max_position_pct=0.05, max_total_exposure_pct=0.45,
        max_open_positions=3, min_confidence=0.65, min_order_usd=10.0,
    )
    # $10 floor would need 10%, but the ceiling is 5% = $5.
    result = guard.evaluate(
        decision(position_pct=0.02), risk(max_position_pct=0.05), cfg,
        price=100.0, equity=100.0, open_positions=0,
        total_exposure_pct=0.0, daily_pnl_pct=0.0, has_position_in_symbol=False,
    )
    assert not result.approved
    assert any("no room to raise it" in r for r in result.reasons)


def test_bump_respects_exposure_headroom():
    """A bump cannot push total exposure past the cap."""
    cfg = RiskConfig(
        max_position_pct=0.15, max_total_exposure_pct=0.12,
        max_open_positions=3, min_confidence=0.65, min_order_usd=10.0,
    )
    # Headroom is only 8% (0.12 - 0.04); $10 floor needs 10%, so no bump.
    result = guard.evaluate(
        decision(position_pct=0.02), risk(max_position_pct=0.15), cfg,
        price=100.0, equity=100.0, open_positions=0,
        total_exposure_pct=0.04, daily_pnl_pct=0.0, has_position_in_symbol=False,
    )
    assert not result.approved


def test_normal_account_is_unaffected_by_the_bump():
    """A $10k account at 2% is a $200 order - well above the floor, so the
    bump logic must leave it untouched."""
    result = evaluate(equity=10_000.0)
    assert result.approved
    assert result.position_pct == pytest.approx(0.02)
    assert not any("raised to" in r for r in result.reasons)


def test_kill_switch_blocks_everything(monkeypatch):
    monkeypatch.setattr(guard, "kill_switch_engaged", lambda: True)
    result = evaluate()
    assert not result.approved
    assert "KILL_SWITCH" in result.reasons[0]


# --------------------------------------------------------------------------- #
# Sizing helper
# --------------------------------------------------------------------------- #

def test_compute_quantity():
    assert guard.compute_quantity(0.02, 10_000.0, 50.0) == pytest.approx(4.0)


def test_compute_quantity_rejects_bad_price():
    with pytest.raises(ValueError):
        guard.compute_quantity(0.02, 10_000.0, 0.0)
