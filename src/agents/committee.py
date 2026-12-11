"""Runs the agents in sequence for one instrument.

    Technical  ─┐
                ├─► (optional) Bull vs Bear debate ─► Risk Manager ─► Head Trader
    Context    ─┘

Technical and context analysis are independent, so they run concurrently. The
committee produces a recommendation only - it never touches a broker.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ..config import RiskConfig
from .debate import Debate
from .roles import ContextAnalyst, HeadTrader, RiskManager, TechnicalAnalyst
from .schemas import ContextView, DebateRuling, RiskAssessment, TechnicalView, TradeDecision

log = logging.getLogger(__name__)


@dataclass
class CommitteeResult:
    symbol: str
    technical: TechnicalView
    context: ContextView
    risk: RiskAssessment
    decision: TradeDecision
    debate: DebateRuling | None = None

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "technical": self.technical.model_dump(),
            "context": self.context.model_dump(),
            "debate": self.debate.model_dump() if self.debate else None,
            "risk": self.risk.model_dump(),
            "decision": self.decision.model_dump(),
        }


class Committee:
    def __init__(
        self,
        model: str,
        effort: str,
        risk_cfg: RiskConfig,
        use_web_search: bool = True,
        enable_debate: bool = True,
        preferences: str = "",
        provider: str = "anthropic",
    ):
        self.technical = TechnicalAnalyst(model, effort, provider)
        self.context = ContextAnalyst(model, effort, provider)
        self.risk = RiskManager(model, effort, provider)
        self.trader = HeadTrader(model, effort, provider)
        self.debate = Debate(model, effort, provider) if enable_debate else None
        self.risk_cfg = risk_cfg
        self.use_web_search = use_web_search
        self.preferences = preferences

        if preferences:
            # Preferences are appended to each agent's stable system prompt, so
            # they stay part of the cacheable prefix.
            block = f"\n\nThe trader you work for states their preferences:\n{preferences}"
            for agent in (self.technical, self.context, self.risk, self.trader):
                agent.system = agent.system + block

    def deliberate(
        self,
        symbol: str,
        market: str,
        timeframe: str,
        price: float,
        indicators: dict,
        portfolio: dict,
        sentiment: dict | None = None,
        lesson: str = "",
    ) -> CommitteeResult:
        log.info("[%s] committee deliberating", symbol)

        with ThreadPoolExecutor(max_workers=2) as pool:
            tech_future = pool.submit(
                self.technical.analyse, symbol, timeframe, indicators
            )
            ctx_future = pool.submit(
                self.context.analyse, symbol, market, self.use_web_search, sentiment
            )
            technical = tech_future.result()
            try:
                context = ctx_future.result()
            except Exception as exc:  # noqa: BLE001 - search can fail; don't lose the cycle
                log.warning("[%s] context analysis failed (%s); continuing neutral",
                            symbol, exc)
                context = ContextView(
                    stance="neutral", confidence=0.0, themes=[], event_risk="none",
                    reasoning=f"Context analysis unavailable: {exc}",
                )

        log.info("[%s] technical=%s@%.2f context=%s@%.2f",
                 symbol, technical.stance, technical.confidence,
                 context.stance, context.confidence)

        ruling: DebateRuling | None = None
        if self.debate is not None:
            try:
                ruling = self.debate.run(symbol, indicators, technical, context)
            except Exception as exc:  # noqa: BLE001 - debate is enrichment, not critical
                log.warning("[%s] debate failed (%s); continuing without it",
                            symbol, exc)

        risk = self.risk.assess(
            symbol, indicators, technical, context, portfolio,
            self.risk_cfg.max_position_pct, ruling,
        )
        log.info("[%s] risk verdict=%s ceiling=%.3f",
                 symbol, risk.verdict, risk.max_position_pct)

        decision = self.trader.decide(
            symbol, price, indicators, technical, context, risk, portfolio,
            self.risk_cfg.stop_loss_atr_mult, self.risk_cfg.take_profit_atr_mult,
            ruling, lesson,
        )
        log.info("[%s] DECISION %s @ confidence %.2f, size %.3f",
                 symbol, decision.action.upper(), decision.confidence,
                 decision.position_pct)

        return CommitteeResult(symbol, technical, context, risk, decision, ruling)
