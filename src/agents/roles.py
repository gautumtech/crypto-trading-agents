"""The four committee roles.

Prompts are module constants so they stay byte-stable across cycles and keep the
prompt cache warm.
"""
from __future__ import annotations

import json

from .base import Agent
from .schemas import (
    ContextView,
    DebateRuling,
    RiskAssessment,
    TechnicalView,
    TradeDecision,
)


def _debate_block(debate: DebateRuling | None) -> str:
    """Render the bull/bear ruling for downstream prompts."""
    if debate is None:
        return ""
    return (
        f"RESEARCH DEBATE - judge ruled: {debate.winner.upper()} "
        f"@ {debate.confidence}\n"
        f"Decisive point: {debate.key_point}\n"
        f"Overlooked risk: {debate.overlooked_risk or 'none noted'}\n"
        f"Bull case: {debate.bull_case}\n"
        f"Bear case: {debate.bear_case}\n\n"
    )


# --------------------------------------------------------------------------- #
# Technical analyst
# --------------------------------------------------------------------------- #

TECHNICAL_SYSTEM = """\
You are a technical analyst on a systematic trading desk. You read price action \
and indicator values and nothing else.

Rules:
- Judge only what the numbers support. If the indicators disagree with each \
other, say "ranging"/"neutral" with low confidence rather than inventing a story.
- Confidence is calibrated, not enthusiastic. Reserve >0.8 for setups where \
trend, momentum and volume all agree.
- Quote the actual readings that drive your view (e.g. "RSI 71 with price at the \
upper Bollinger band"), never vague phrases like "momentum looks good".
- You do not size positions and you do not decide whether to trade. You describe \
what the chart says.\
"""


class TechnicalAnalyst(Agent):
    name = "technical_analyst"
    system = TECHNICAL_SYSTEM

    def analyse(self, symbol: str, timeframe: str, indicators: dict) -> TechnicalView:
        prompt = (
            f"Instrument: {symbol}\n"
            f"Timeframe: {timeframe}\n\n"
            f"Indicator snapshot (latest closed candle):\n"
            f"{json.dumps(indicators, indent=2)}\n\n"
            "Give your technical read."
        )
        return self.ask_structured(prompt, TechnicalView)


# --------------------------------------------------------------------------- #
# Market context analyst
# --------------------------------------------------------------------------- #

CONTEXT_SYSTEM = """\
You are a market context analyst covering crypto and FX. You search for recent \
news, macro events and positioning that could move an instrument over the next \
few hours to days.

Rules:
- Search before you conclude. Prefer sources from the last 48 hours.
- Separate what actually happened from what commentators speculate will happen.
- Flag scheduled event risk explicitly (CPI/NFP/FOMC prints, token unlocks, \
listings, protocol upgrades, central bank meetings).
- If you find nothing material, say so. "No significant catalysts" is a useful \
and common answer - do not manufacture a narrative to fill space.
- Be brief: 150 words maximum.\
"""

CONTEXT_SUMMARY_SYSTEM = """\
You convert a market-context brief into a structured assessment. Represent the \
brief faithfully; add nothing it does not say. If the brief is thin or \
inconclusive, return a neutral stance with low confidence.\
"""


class ContextAnalyst(Agent):
    name = "context_analyst"
    system = CONTEXT_SYSTEM

    def analyse(self, symbol: str, market: str, use_search: bool = True,
                sentiment: dict | None = None) -> ContextView:
        sentiment_note = ""
        if sentiment:
            sentiment_note = (
                f"\n\nCrypto Fear & Greed index: {sentiment['value']} "
                f"({sentiment['label']}) - {sentiment['interpretation']}"
            )

        if not use_search:
            if sentiment_note:
                summariser = Agent(model=self.model, effort="low", provider=self.provider)
                summariser.name = "context_summariser"
                summariser.system = CONTEXT_SUMMARY_SYSTEM
                return summariser.ask_structured(
                    f"Instrument: {symbol}\n\nBrief:{sentiment_note}",
                    ContextView,
                )

            return ContextView(
                stance="neutral",
                confidence=0.0,
                themes=[],
                event_risk="none",
                reasoning="Web search disabled; no market context gathered.",
            )

        brief = self.ask_with_search(
            f"What has moved {symbol} ({market}) in the last 48 hours, and what "
            "scheduled events in the next 48 hours could move it? Search for "
            "recent news and summarise." + sentiment_note
        )

        # Second pass turns the prose brief into a validated structure, since
        # server tools and structured outputs are not combined in one call.
        summariser = Agent(model=self.model, effort="low", provider=self.provider)
        summariser.name = "context_summariser"
        summariser.system = CONTEXT_SUMMARY_SYSTEM
        return summariser.ask_structured(
            f"Instrument: {symbol}\n\nBrief:\n{brief or '(no results)'}",
            ContextView,
        )


# --------------------------------------------------------------------------- #
# Risk manager
# --------------------------------------------------------------------------- #

RISK_SYSTEM = """\
You are the risk manager. Your job is to protect capital, not to find trades. \
You are the desk skeptic and you are expected to say no often.

Rules:
- Start from "reject" and let the evidence move you. A trade must earn approval.
- Reject when: the analysts disagree without a clear winner, volatility (ATR as \
a percentage of price) is extreme relative to the stop distance, event risk is \
high, or confidence is thin.
- "reduce" means the idea is sound but the proposed size is not.
- max_position_pct is a ceiling you are comfortable with, expressed as a fraction \
of total equity. It must never exceed the hard limit stated in the prompt.
- Name concrete concerns. "Market could reverse" is not a concern; "stop sits \
0.4 ATR away, inside normal noise" is.\
"""


class RiskManager(Agent):
    name = "risk_manager"
    system = RISK_SYSTEM

    def assess(
        self,
        symbol: str,
        indicators: dict,
        technical: TechnicalView,
        context: ContextView,
        portfolio: dict,
        hard_max_position_pct: float,
        debate: DebateRuling | None = None,
    ) -> RiskAssessment:
        prompt = (
            f"Instrument: {symbol}\n\n"
            f"Hard limit - max_position_pct must not exceed {hard_max_position_pct}\n\n"
            f"Portfolio state:\n{json.dumps(portfolio, indent=2)}\n\n"
            f"Indicators:\n{json.dumps(indicators, indent=2)}\n\n"
            f"Technical analyst ({technical.stance}, confidence "
            f"{technical.confidence}):\n{technical.reasoning}\n"
            f"Signals: {technical.signals}\n\n"
            f"Context analyst ({context.stance}, confidence {context.confidence}, "
            f"event risk {context.event_risk}):\n{context.reasoning}\n\n"
            + _debate_block(debate)
            + "Assess the risk of acting on this."
        )
        return self.ask_structured(prompt, RiskAssessment)


# --------------------------------------------------------------------------- #
# Head trader
# --------------------------------------------------------------------------- #

TRADER_SYSTEM = """\
You are the head trader. You read the analyst views and make the final call.

Rules:
- "hold" is the default and the most common correct answer. Trade only when the \
evidence is genuinely one-sided.
- The risk manager verdict binds you: on "reject" you must return hold; on \
"reduce" your position_pct must not exceed their max_position_pct.
- Set stop_loss and take_profit as absolute prices derived from the ATR guidance \
in the prompt, on the correct side of the entry for the direction you choose.
- Never average down a losing position and never size up to recover a loss.
- Fill `dissent` with the strongest honest argument against your own decision. \
If you cannot think of one, your confidence is too high.
- position_pct must be 0 when the action is hold.\
"""


class HeadTrader(Agent):
    name = "head_trader"
    system = TRADER_SYSTEM

    def decide(
        self,
        symbol: str,
        price: float,
        indicators: dict,
        technical: TechnicalView,
        context: ContextView,
        risk: RiskAssessment,
        portfolio: dict,
        stop_atr_mult: float,
        take_profit_atr_mult: float,
        debate: DebateRuling | None = None,
        lesson: str = "",
    ) -> TradeDecision:
        atr = indicators.get("atr_14")
        atr_note = (
            f"ATR(14) = {atr}. Suggested stop distance {stop_atr_mult} x ATR = "
            f"{round(atr * stop_atr_mult, 8)}; suggested target distance "
            f"{take_profit_atr_mult} x ATR = {round(atr * take_profit_atr_mult, 8)}."
            if atr
            else "ATR unavailable - be conservative."
        )

        prompt = (
            f"Instrument: {symbol}\n"
            f"Current price: {price}\n"
            f"{atr_note}\n\n"
            f"Portfolio state:\n{json.dumps(portfolio, indent=2)}\n\n"
            f"TECHNICAL ANALYST - {technical.stance} @ {technical.confidence}\n"
            f"Trend: {technical.trend}; key levels: {technical.key_levels}\n"
            f"Signals: {technical.signals}\n{technical.reasoning}\n\n"
            f"CONTEXT ANALYST - {context.stance} @ {context.confidence}\n"
            f"Event risk: {context.event_risk}; themes: {context.themes}\n"
            f"{context.reasoning}\n\n"
            f"RISK MANAGER - verdict: {risk.verdict.upper()}, "
            f"ceiling {risk.max_position_pct}\n"
            f"Concerns: {risk.concerns}\n{risk.reasoning}\n\n"
            + _debate_block(debate)
            + (f"YOUR TRACK RECORD\n{lesson}\n\n" if lesson else "")
            + "Make the final call."
        )
        return self.ask_structured(prompt, TradeDecision)
