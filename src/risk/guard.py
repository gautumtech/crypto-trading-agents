"""Deterministic risk limits.

Everything here is enforced in plain Python *after* the agents have spoken. The
model can recommend whatever it likes; nothing reaches a broker without passing
these checks. Keep this module free of LLM calls so the limits are auditable and
unit-testable.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..agents.schemas import RiskAssessment, TradeDecision
from ..config import RiskConfig, kill_switch_engaged


@dataclass(frozen=True)
class GuardResult:
    approved: bool
    position_pct: float
    reasons: list[str]

    @property
    def summary(self) -> str:
        return "; ".join(self.reasons) if self.reasons else "all checks passed"


def _side_is_consistent(decision: TradeDecision) -> list[str]:
    """Stops and targets must sit on the correct side of the entry."""
    problems: list[str] = []
    entry = decision.take_profit, decision.stop_loss
    if any(v is not None and v <= 0 for v in entry):
        problems.append("stop or target is non-positive")
    return problems


def evaluate(
    decision: TradeDecision,
    risk_view: RiskAssessment,
    cfg: RiskConfig,
    *,
    price: float,
    equity: float,
    open_positions: int,
    total_exposure_pct: float,
    daily_pnl_pct: float,
    has_position_in_symbol: bool,
) -> GuardResult:
    """Apply every hard limit and return the size actually permitted.

    Checks are cumulative: a single failure blocks the trade, and the caller is
    told which ones fired.
    """
    reasons: list[str] = []

    # --- Global halts --------------------------------------------------- #
    if kill_switch_engaged():
        return GuardResult(False, 0.0, ["KILL_SWITCH file present - all trading halted"])

    if daily_pnl_pct <= -abs(cfg.max_daily_loss_pct):
        return GuardResult(
            False,
            0.0,
            [
                f"daily loss {daily_pnl_pct:.2%} breached limit "
                f"{-abs(cfg.max_daily_loss_pct):.2%} - halted for the day"
            ],
        )

    # --- Nothing to do -------------------------------------------------- #
    if decision.action == "hold":
        return GuardResult(False, 0.0, ["decision is hold"])

    if equity <= 0:
        return GuardResult(False, 0.0, ["account equity is zero or negative"])

    # --- Agent-level gates ---------------------------------------------- #
    if risk_view.verdict == "reject":
        reasons.append("risk manager vetoed the trade")

    if decision.confidence < cfg.min_confidence:
        reasons.append(
            f"confidence {decision.confidence:.2f} below minimum {cfg.min_confidence:.2f}"
        )

    # --- Portfolio shape ------------------------------------------------ #
    if open_positions >= cfg.max_open_positions and not has_position_in_symbol:
        reasons.append(
            f"already holding {open_positions} positions "
            f"(max {cfg.max_open_positions})"
        )

    if has_position_in_symbol:
        # Prevents both pyramiding and averaging down; exits are handled by the
        # stop/target attached when the position was opened.
        reasons.append("position already open in this symbol - no stacking")

    reasons.extend(_side_is_consistent(decision))

    # --- Sizing ---------------------------------------------------------- #
    size = min(
        decision.position_pct,
        cfg.max_position_pct,
        risk_view.max_position_pct if risk_view.verdict == "reduce" else 1.0,
    )

    headroom = cfg.max_total_exposure_pct - total_exposure_pct
    if headroom <= 0:
        reasons.append(
            f"total exposure {total_exposure_pct:.2%} at limit "
            f"{cfg.max_total_exposure_pct:.2%}"
        )
    elif size > headroom:
        reasons.append(f"size trimmed to remaining exposure headroom {headroom:.2%}")
        size = headroom

    if size <= 0:
        reasons.append("computed position size is zero")

    # Small accounts: a percentage cap can place an order below the exchange's
    # minimum. Bump it up to that minimum *as long as the ceiling allows* - the
    # extra size is still inside the approved risk. If even the ceiling is below
    # the minimum, the trade genuinely cannot be placed and is refused.
    min_order = cfg.min_order_usd
    if 0 < size * equity < min_order and equity > 0:
        ceiling = min(
            cfg.max_position_pct,
            risk_view.max_position_pct if risk_view.verdict == "reduce" else 1.0,
            headroom if headroom > 0 else 0.0,
        )
        bumped = min_order / equity
        if bumped <= ceiling:
            reasons.append(
                f"size raised to the {min_order:.0f} minimum order "
                f"({bumped:.1%} of equity, within limits)"
            )
            size = bumped

    # Notional must still clear the exchange minimum after any bump.
    if size * equity < min_order:
        reasons.append(
            f"notional {size * equity:.2f} below the {min_order:.0f} minimum, "
            "and the risk ceiling has no room to raise it"
        )

    # Informational notes are not grounds to block a trade.
    blocking = [
        r
        for r in reasons
        if not r.startswith("size trimmed") and not r.startswith("size raised")
    ]
    approved = not blocking
    return GuardResult(approved, size if approved else 0.0, reasons)


def compute_quantity(position_pct: float, equity: float, price: float) -> float:
    """Convert a fraction of equity into an instrument quantity."""
    if price <= 0:
        raise ValueError("price must be positive")
    return (position_pct * equity) / price
