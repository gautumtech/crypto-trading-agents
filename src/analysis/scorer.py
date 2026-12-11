"""Score past decisions against what price actually did next.

Reads the JSONL journal the engine already writes, looks up the forward price
`horizon` bars after each decision, and reports whether the committee was right.
Costs nothing in LLM calls - it replays data you already have.

This is the measurement layer. Without it, every change to prompts, agents or
limits is a guess.
"""
from __future__ import annotations

import glob
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..config import LOG_DIR
from ..datafeed import factory as data_factory

log = logging.getLogger(__name__)

#: How many bars ahead counts as "the outcome".
DEFAULT_HORIZON = 6

#: A move smaller than this is treated as noise, not a win or a loss.
FLAT_THRESHOLD_PCT = 0.15

_TIMEFRAME_MINUTES = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120,
    "4h": 240, "6h": 360, "12h": 720, "1d": 1440,
    "M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240,
    "D": 1440, "W": 10080,
}


def timeframe_minutes(timeframe: str) -> int:
    minutes = _TIMEFRAME_MINUTES.get(timeframe)
    if minutes is None:
        raise ValueError(f"unknown timeframe {timeframe!r}")
    return minutes


@dataclass
class ScoredDecision:
    ts: str
    symbol: str
    market: str
    timeframe: str
    action: str
    confidence: float
    approved: bool
    traded: bool
    decision_price: float
    future_price: float
    forward_return_pct: float
    #: "win" | "loss" | "flat" - judged against the direction the agent chose.
    outcome: str
    technical_stance: str
    context_stance: str
    risk_verdict: str

    @property
    def directional_return_pct(self) -> float:
        """Return signed in the direction the committee chose."""
        if self.action == "buy":
            return self.forward_return_pct
        if self.action == "sell":
            return -self.forward_return_pct
        return 0.0


def load_journal(log_dir: Path | None = None) -> list[dict]:
    """Read every journal line, newest file last."""
    log_dir = log_dir or LOG_DIR
    entries: list[dict] = []
    for path in sorted(glob.glob(str(Path(log_dir) / "decisions-*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    log.warning("skipping malformed journal line in %s", path)
    return entries


def _classify(action: str, forward_return_pct: float) -> str:
    """Judge the outcome from the perspective of the chosen action."""
    if abs(forward_return_pct) < FLAT_THRESHOLD_PCT:
        return "flat"
    if action == "buy":
        return "win" if forward_return_pct > 0 else "loss"
    if action == "sell":
        return "win" if forward_return_pct < 0 else "loss"
    # A hold is "right" when price went nowhere - it avoided a pointless trade.
    return "flat"


def score_entry(entry: dict, horizon: int = DEFAULT_HORIZON) -> ScoredDecision | None:
    """Score one journal entry, or return None if it cannot be scored yet."""
    if "decision" not in entry or "error" in entry:
        return None

    symbol, market = entry["symbol"], entry.get("market", "crypto")
    timeframe = entry.get("timeframe", "1h")
    decision, price = entry["decision"], entry.get("price")
    if not price:
        return None

    decided_at = datetime.fromisoformat(entry["ts"])
    minutes = timeframe_minutes(timeframe)
    # The outcome bar must already be in the past, or there is nothing to score.
    if datetime.now(timezone.utc) < decided_at + timedelta(minutes=minutes * horizon):
        return None

    provider = data_factory.get_provider(market)
    since_ms = int(decided_at.timestamp() * 1000)
    try:
        df = provider.fetch_ohlcv_since(symbol, timeframe, since_ms, limit=horizon + 2)
    except NotImplementedError:
        return None

    if len(df) <= horizon:
        return None

    future_price = float(df["close"].iloc[horizon])
    forward_return = (future_price / price - 1.0) * 100.0
    action = decision["action"]
    order = entry.get("order")

    return ScoredDecision(
        ts=entry["ts"],
        symbol=symbol,
        market=market,
        timeframe=timeframe,
        action=action,
        confidence=decision["confidence"],
        approved=entry.get("guard", {}).get("approved", False),
        traded=bool(order and order.get("ok")),
        decision_price=price,
        future_price=future_price,
        forward_return_pct=round(forward_return, 4),
        outcome=_classify(action, forward_return),
        technical_stance=entry.get("technical", {}).get("stance", "?"),
        context_stance=entry.get("context", {}).get("stance", "?"),
        risk_verdict=entry.get("risk", {}).get("verdict", "?"),
    )


@dataclass
class ScoreReport:
    scored: list[ScoredDecision] = field(default_factory=list)
    unscoreable: int = 0

    # ------------------------------------------------------------------ #
    @property
    def actionable(self) -> list[ScoredDecision]:
        """Buy/sell calls only - holds have no direction to be right about."""
        return [s for s in self.scored if s.action in ("buy", "sell")]

    def hit_rate(self, subset: list[ScoredDecision] | None = None) -> float | None:
        # `is None`, not falsiness: an *empty* subset means "this bucket has no
        # calls" and must report None, not silently fall back to the overall set.
        pool = self.actionable if subset is None else subset
        items = [s for s in pool if s.outcome != "flat"]
        if not items:
            return None
        return sum(s.outcome == "win" for s in items) / len(items)

    def avg_return(self, subset: list[ScoredDecision] | None = None) -> float | None:
        items = self.actionable if subset is None else subset
        if not items:
            return None
        return sum(s.directional_return_pct for s in items) / len(items)

    def by_confidence(self) -> dict[str, dict]:
        """Is high confidence actually more accurate? The key calibration check."""
        buckets = {
            "0.00-0.65": (0.0, 0.65),
            "0.65-0.75": (0.65, 0.75),
            "0.75-0.85": (0.75, 0.85),
            "0.85-1.00": (0.85, 1.01),
        }
        out: dict[str, dict] = {}
        for label, (lo, hi) in buckets.items():
            items = [s for s in self.actionable if lo <= s.confidence < hi]
            out[label] = {
                "n": len(items),
                "hit_rate": self.hit_rate(items),
                "avg_return_pct": self.avg_return(items),
            }
        return out

    def by_action(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for action in ("buy", "sell", "hold"):
            items = [s for s in self.scored if s.action == action]
            out[action] = {
                "n": len(items),
                "hit_rate": self.hit_rate(items) if action != "hold" else None,
                "avg_return_pct": self.avg_return(items) if action != "hold" else None,
            }
        return out

    def guard_impact(self) -> dict:
        """Did blocking trades help or hurt?

        Negative `avg_return_pct` on blocked trades means the guard saved money.
        """
        blocked = [s for s in self.actionable if not s.approved]
        allowed = [s for s in self.actionable if s.approved]
        return {
            "blocked": {
                "n": len(blocked),
                "avg_return_pct": self.avg_return(blocked),
                "verdict": self._guard_verdict(blocked),
            },
            "allowed": {"n": len(allowed), "avg_return_pct": self.avg_return(allowed)},
        }

    @staticmethod
    def _guard_verdict(blocked: list[ScoredDecision]) -> str:
        if not blocked:
            return "nothing blocked yet"
        avg = sum(s.directional_return_pct for s in blocked) / len(blocked)
        if avg < -0.1:
            return "blocking helped - those trades would have lost money"
        if avg > 0.1:
            return "blocking cost money - the limits may be too tight"
        return "blocking was roughly neutral"

    def by_symbol(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for symbol in sorted({s.symbol for s in self.actionable}):
            items = [s for s in self.actionable if s.symbol == symbol]
            out[symbol] = {
                "n": len(items),
                "hit_rate": self.hit_rate(items),
                "avg_return_pct": self.avg_return(items),
            }
        return out

    def as_dict(self) -> dict:
        return {
            "total_scored": len(self.scored),
            "actionable": len(self.actionable),
            "unscoreable": self.unscoreable,
            "overall_hit_rate": self.hit_rate(),
            "overall_avg_return_pct": self.avg_return(),
            "by_action": self.by_action(),
            "by_confidence": self.by_confidence(),
            "by_symbol": self.by_symbol(),
            "guard_impact": self.guard_impact(),
        }


def score_all(
    horizon: int = DEFAULT_HORIZON, log_dir: Path | None = None
) -> ScoreReport:
    report = ScoreReport()
    for entry in load_journal(log_dir):
        try:
            scored = score_entry(entry, horizon)
        except Exception as exc:  # noqa: BLE001 - a bad symbol must not stop scoring
            log.warning("could not score %s: %s", entry.get("symbol"), exc)
            scored = None
        if scored is None:
            report.unscoreable += 1
        else:
            report.scored.append(scored)
    return report
