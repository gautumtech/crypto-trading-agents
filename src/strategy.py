"""Deterministic entry rules.

This module does not reason. It answers one narrow question from the indicator
snapshot alone - *is there a setup here at all?* - and it answers the same way
every time, which is the point: it is backtestable, auditable, and free.

It sits in front of the committee as a gate. When no rule fires, the cycle
stops there and no model is called, so most quiet cycles cost nothing. When a
rule does fire, the committee still has to agree and the risk guard still has
to approve, so the rule can never place a trade by itself.

A rule reports *why* it did or did not fire. That matters more than the verdict:
"ADX 10.8 below 20" tells you the market was chopping, and that reason is
journalled alongside the decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Signal:
    """What the rule saw. `direction` is 'long', 'short' or 'none'."""

    direction: str
    rule: str
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    @property
    def fired(self) -> bool:
        # "any" is what a disabled gate returns: it lets everything through
        # without claiming a direction.
        return self.direction in ("long", "short", "any")

    @property
    def summary(self) -> str:
        if self.fired:
            return f"{self.rule}: {self.direction.upper()} - " + "; ".join(self.passed)
        return f"{self.rule}: no setup - " + "; ".join(self.failed or ["no conditions met"])

    def as_dict(self) -> dict:
        return {
            "rule": self.rule,
            "direction": self.direction,
            "fired": self.fired,
            "passed": self.passed,
            "failed": self.failed,
        }


def _check(label: str, ok: bool | None) -> tuple[bool, str]:
    """A named condition. `None` means the indicator was unavailable."""
    if ok is None:
        return False, f"{label} (indicator unavailable)"
    return bool(ok), label


def trend_following(snap: dict, params: dict) -> Signal:
    """Trade with an established trend, but not once it is stretched.

    Long needs the moving averages stacked upward, a genuine trend by ADX, and
    momentum still positive - while RSI says there is room left to run. Short is
    the mirror. Anything else is chop, and chop is what the ADX floor exists to
    refuse.
    """
    adx_min = float(params.get("adx_min", 20))
    rsi_max = float(params.get("rsi_max", 70))
    rsi_min = float(params.get("rsi_min", 30))
    want_ema200 = bool(params.get("require_ema200", True))
    want_macd = bool(params.get("require_macd", True))

    ema20, ema50 = snap.get("ema_20"), snap.get("ema_50")
    ema200, adx = snap.get("ema_200"), snap.get("adx_14")
    rsi, hist = snap.get("rsi_14"), snap.get("macd_histogram")

    def side(direction: str) -> tuple[list[str], list[str]]:
        up = direction == "long"
        checks: list[tuple[bool, str]] = []

        if ema20 is None or ema50 is None:
            checks.append(_check("EMA20 vs EMA50", None))
        else:
            ok = ema20 > ema50 if up else ema20 < ema50
            checks.append(_check(
                f"EMA20 {ema20:,.4f} {'>' if up else '<'} EMA50 {ema50:,.4f}", ok))

        if want_ema200:
            if ema50 is None or ema200 is None:
                checks.append(_check("EMA50 vs EMA200", None))
            else:
                ok = ema50 > ema200 if up else ema50 < ema200
                checks.append(_check(
                    f"EMA50 {ema50:,.4f} {'>' if up else '<'} EMA200 {ema200:,.4f}",
                    ok))

        checks.append(_check(
            f"ADX {adx:.1f} >= {adx_min:g}" if adx is not None else "ADX",
            None if adx is None else adx >= adx_min))

        if rsi is None:
            checks.append(_check("RSI", None))
        elif up:
            checks.append(_check(f"RSI {rsi:.1f} < {rsi_max:g}", rsi < rsi_max))
        else:
            checks.append(_check(f"RSI {rsi:.1f} > {rsi_min:g}", rsi > rsi_min))

        if want_macd:
            if hist is None:
                checks.append(_check("MACD histogram", None))
            else:
                ok = hist > 0 if up else hist < 0
                checks.append(_check(
                    f"MACD histogram {hist:+.4f} {'>' if up else '<'} 0", ok))

        return ([label for ok, label in checks if ok],
                [label for ok, label in checks if not ok])

    long_pass, long_fail = side("long")
    short_pass, short_fail = side("short")

    if not long_fail:
        return Signal("long", "trend_following", long_pass, [])
    if not short_fail:
        return Signal("short", "trend_following", short_pass, [])

    # Neither fired. Report the side that came closer - it is the more
    # informative explanation of what the market was doing.
    if len(long_pass) >= len(short_pass):
        return Signal("none", "trend_following", long_pass, long_fail)
    return Signal("none", "trend_following", short_pass, short_fail)


#: Rules by name. Add a function here and it becomes selectable in config.yaml.
RULES = {
    "trend_following": trend_following,
}


def evaluate(snapshot: dict, cfg) -> Signal:
    """Run the configured rule. A disabled strategy always fires, so the
    committee sees every instrument exactly as it did before."""
    if not cfg.enabled:
        return Signal("any", "disabled", ["strategy gate disabled"], [])

    rule = RULES.get(cfg.rule)
    if rule is None:
        raise ValueError(
            f"unknown strategy rule {cfg.rule!r}; available: {sorted(RULES)}"
        )
    return rule(snapshot, cfg.params)
