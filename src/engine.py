"""The trading loop.

One cycle = for each instrument: pull candles -> compute indicators -> run the
committee -> apply the hard risk guard -> place or skip the order -> journal it.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from . import indicators, journal, strategy
from .agents.committee import Committee
from .config import Instrument, Settings, kill_switch_engaged
from .analysis.reflection import ReflectionStore
from .datafeed import factory as data_factory
from .datafeed.sentiment import fetch_fear_greed
from .execution import factory as broker_factory
from .execution.base import Broker, OrderResult
from .execution.paper import PaperBroker
from .risk import guard

log = logging.getLogger(__name__)


@dataclass
class DayTracker:
    """Tracks the daily loss limit across cycles."""

    day: date = field(default_factory=lambda: datetime.now(timezone.utc).date())
    starting_equity: dict[str, float] = field(default_factory=dict)

    def pnl_pct(self, venue: str, equity: float) -> float:
        today = datetime.now(timezone.utc).date()
        if today != self.day:
            self.day = today
            self.starting_equity.clear()

        start = self.starting_equity.setdefault(venue, equity)
        if start <= 0:
            return 0.0
        return (equity - start) / start


class TradingEngine:
    def __init__(self, settings: Settings, use_web_search: bool = True,
                 dry_run: bool = False):
        self.settings = settings
        self.committee = Committee(
            settings.model,
            settings.effort,
            settings.risk,
            use_web_search,
            enable_debate=settings.enable_debate,
            preferences=settings.preferences,
            provider=settings.provider,
        )
        self.tracker = DayTracker()
        self.reflection = ReflectionStore(
            horizon=settings.score_horizon, enabled=settings.enable_reflection
        )
        #: When True the committee runs and the guard is applied, but no order -
        #: not even a simulated one - is ever submitted.
        self.dry_run = dry_run

    # ------------------------------------------------------------------ #
    def _portfolio_snapshot(
        self, broker: Broker, prices: dict[str, float], equity: float
    ) -> dict:
        positions = broker.get_positions()
        exposure = sum(
            p.notional(prices.get(s, p.entry_price)) for s, p in positions.items()
        )
        return {
            "venue": broker.name,
            "mode": self.settings.mode,
            "equity": round(equity, 2),
            "open_positions": [
                {
                    "symbol": s,
                    "side": p.side,
                    "quantity": p.quantity,
                    "entry_price": p.entry_price,
                    "unrealised_pnl": round(
                        p.unrealised_pnl(prices[s]), 2
                    ) if s in prices else None,
                }
                for s, p in positions.items()
            ],
            "total_exposure_pct": round(exposure / equity, 4) if equity > 0 else 0.0,
            "daily_pnl_pct": round(self.tracker.pnl_pct(broker.name, equity), 4),
        }

    # ------------------------------------------------------------------ #
    def process(self, inst: Instrument) -> dict:
        """Run one instrument end to end. Returns the journal entry."""
        provider = data_factory.get_provider(inst.market)
        broker = broker_factory.get_broker(inst.market, self.settings.live)

        df = provider.fetch_ohlcv(inst.symbol, inst.timeframe, self.settings.lookback)
        snapshot = indicators.snapshot(df)
        price = provider.fetch_price(inst.symbol)
        prices = {inst.symbol: price}

        # Paper positions need stops checked manually; live venues do it for us.
        if isinstance(broker, PaperBroker):
            for event in broker.mark_to_market(prices):
                log.info("[%s] %s", inst.symbol, event)

        equity = (
            broker.get_equity(prices)
            if isinstance(broker, PaperBroker)
            else broker.get_equity()
        )
        portfolio = self._portfolio_snapshot(broker, prices, equity)

        # The deterministic gate runs before any model is called: when there is
        # no setup, the cycle stops here and costs nothing.
        signal = strategy.evaluate(snapshot, self.settings.strategy)
        if not signal.fired:
            log.info("[%s] %s", inst.symbol, signal.summary)
            entry = {
                "symbol": inst.symbol,
                "market": inst.market,
                "timeframe": inst.timeframe,
                "mode": self.settings.mode,
                "venue": broker.name,
                "price": price,
                "indicators": snapshot,
                "signal": signal.as_dict(),
                "skipped": True,
                "dry_run": self.dry_run,
            }
            journal.record(entry)
            return entry

        sentiment = (
            fetch_fear_greed()
            if self.settings.enable_sentiment and inst.market == "crypto"
            else None
        )

        result = self.committee.deliberate(
            inst.symbol, inst.market, inst.timeframe, price, snapshot, portfolio,
            sentiment=sentiment,
            lesson=self.reflection.lesson_for(inst.symbol),
        )

        verdict = guard.evaluate(
            result.decision,
            result.risk,
            self.settings.risk,
            price=price,
            equity=equity,
            open_positions=len(broker.get_positions()),
            total_exposure_pct=portfolio["total_exposure_pct"],
            daily_pnl_pct=portfolio["daily_pnl_pct"],
            has_position_in_symbol=inst.symbol in broker.get_positions(),
        )

        order: OrderResult | None = None
        if verdict.approved and self.dry_run:
            log.info(
                "[%s] DRY RUN - would %s %.2f%% of equity; no order submitted",
                inst.symbol, result.decision.action.upper(),
                verdict.position_pct * 100,
            )
        elif verdict.approved:
            quantity = guard.compute_quantity(verdict.position_pct, equity, price)
            side = "buy" if result.decision.action == "buy" else "sell"
            log.warning(
                "[%s] placing %s order: %.8f units (%.2f%% of %.2f equity) on %s",
                inst.symbol, side.upper(), quantity,
                verdict.position_pct * 100, equity, broker.name,
            )
            order = broker.place_order(
                inst.symbol, side, quantity,
                price=price,
                stop_loss=result.decision.stop_loss,
                take_profit=result.decision.take_profit,
            )
            if not order.ok:
                log.error("[%s] order failed: %s", inst.symbol, order.message)
        else:
            log.info("[%s] no trade - %s", inst.symbol, verdict.summary)

        entry = {
            "symbol": inst.symbol,
            "market": inst.market,
            "timeframe": inst.timeframe,
            "mode": self.settings.mode,
            "venue": broker.name,
            "price": price,
            "indicators": snapshot,
            "signal": signal.as_dict(),
            "sentiment": sentiment,
            "portfolio": portfolio,
            **result.as_dict(),
            "dry_run": self.dry_run,
            "guard": {
                "approved": verdict.approved,
                "position_pct": verdict.position_pct,
                "reasons": verdict.reasons,
            },
            "order": vars(order) if order else None,
        }
        journal.record(entry)
        return entry

    # ------------------------------------------------------------------ #
    def run_cycle(self) -> list[dict]:
        if kill_switch_engaged():
            log.error("KILL_SWITCH present - skipping cycle entirely")
            return []

        self.reflection.refresh()

        entries: list[dict] = []
        for inst in self.settings.watchlist:
            try:
                entries.append(self.process(inst))
            except Exception as exc:  # noqa: BLE001 - one bad symbol must not stop the rest
                log.exception("[%s] cycle failed: %s", inst.symbol, exc)
                failure = {
                    "symbol": inst.symbol,
                    "market": inst.market,
                    "error": str(exc),
                    "mode": self.settings.mode,
                }
                journal.record(failure)
                # Keep the failure in the result set so callers and the CLI
                # surface it instead of silently showing a shorter table.
                entries.append(failure)
        return entries

    def run_forever(self) -> None:
        log.info(
            "engine started: %s mode, %d instrument(s), %ds interval",
            self.settings.mode, len(self.settings.watchlist),
            self.settings.interval_seconds,
        )
        try:
            while True:
                started = time.monotonic()
                self.run_cycle()

                if kill_switch_engaged():
                    log.error("KILL_SWITCH detected - stopping the engine")
                    break

                elapsed = time.monotonic() - started
                sleep_for = max(0.0, self.settings.interval_seconds - elapsed)
                log.info("cycle done in %.1fs; next in %.0fs", elapsed, sleep_for)
                time.sleep(sleep_for)
        except KeyboardInterrupt:
            log.info("interrupted - shutting down")
        finally:
            data_factory.close_all()
            broker_factory.close_all()
