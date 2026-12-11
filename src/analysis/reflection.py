"""Turn scored past decisions into a short lesson the committee can read.

This closes the loop: the engine journals decisions, the scorer grades them, and
this module feeds the grades back into the next prompt. It is deliberately
token-bounded - a long history would blow out the prompt and bury the signal.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .scorer import ScoreReport, score_all

log = logging.getLogger(__name__)

#: Never put more than this many past decisions in a prompt.
MAX_EXAMPLES = 6

#: Below this many scored calls, statistics are noise - say so rather than
#: inventing a trend from three data points.
MIN_SAMPLE = 5


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}%"


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def build_lesson(symbol: str, report: ScoreReport) -> str:
    """A compact performance note for one symbol, or '' when there is nothing
    trustworthy to say yet."""
    mine = [s for s in report.actionable if s.symbol == symbol]
    if len(mine) < MIN_SAMPLE:
        return ""

    hit = report.hit_rate(mine)
    avg = report.avg_return(mine)

    lines = [
        f"Your own track record on {symbol} ({len(mine)} scored calls):",
        f"  hit rate {_rate(hit)}, average directional return {_pct(avg)}",
    ]

    # Calibration: does the committee's confidence mean anything?
    buckets = report.by_confidence()
    high = buckets.get("0.85-1.00", {})
    mid = buckets.get("0.65-0.75", {})
    if (high.get("n") or 0) >= 3 and (mid.get("n") or 0) >= 3:
        if (high.get("hit_rate") or 0) <= (mid.get("hit_rate") or 0):
            lines.append(
                "  WARNING: your high-confidence calls have not beaten your "
                "medium-confidence ones. Your confidence is not calibrated - "
                "be more conservative with high numbers."
            )

    recent = sorted(mine, key=lambda s: s.ts, reverse=True)[:MAX_EXAMPLES]
    lines.append("  recent calls:")
    for s in recent:
        lines.append(
            f"    {s.ts[:16]} {s.action.upper()} @ conf {s.confidence:.2f} "
            f"-> {s.outcome} ({_pct(s.directional_return_pct)})"
        )

    if hit is not None and hit < 0.4:
        lines.append(
            "  Your recent calls on this instrument have been worse than a coin "
            "flip. Prefer hold unless this setup is clearly different."
        )

    return "\n".join(lines)


class ReflectionStore:
    """Caches one scoring pass and serves per-symbol lessons from it.

    Scoring hits the market-data API, so it is refreshed once per cycle at most,
    not once per instrument.
    """

    def __init__(self, horizon: int = 6, log_dir: Path | None = None,
                 enabled: bool = True):
        self.horizon = horizon
        self.log_dir = log_dir
        self.enabled = enabled
        self._report: ScoreReport | None = None

    def refresh(self) -> None:
        if not self.enabled:
            return
        try:
            self._report = score_all(self.horizon, self.log_dir)
            log.info(
                "reflection: %d scored decision(s) available",
                len(self._report.scored),
            )
        except Exception as exc:  # noqa: BLE001 - never let scoring break a cycle
            log.warning("reflection refresh failed (%s); continuing without it", exc)
            self._report = None

    def lesson_for(self, symbol: str) -> str:
        if not self.enabled or self._report is None:
            return ""
        try:
            return build_lesson(symbol, self._report)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not build lesson for %s: %s", symbol, exc)
            return ""
