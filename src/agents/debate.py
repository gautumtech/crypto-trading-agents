"""Adversarial bull/bear stage.

The Technical and Context analysts describe; these two *argue*. Each is told to
make the strongest honest case for one side, then a judge rules on which case
was better supported. This surfaces the counter-evidence that a single analyst
read tends to smooth over.

Costs two extra model calls per instrument, so it is toggleable in config.yaml.
"""
from __future__ import annotations

import json
import logging

from .base import Agent
from .schemas import ContextView, DebateRuling, TechnicalView

log = logging.getLogger(__name__)

BULL_SYSTEM = """\
You are the bull researcher. Make the strongest *honest* case for buying.

Rules:
- Argue from the evidence in front of you. You may emphasise what supports the
long case, but you may not invent readings or misstate a number.
- If the evidence genuinely does not support a long, say so plainly. A bull who
cries buy every time is worthless to the desk.
- Address the bear case head on rather than talking past it.
- Be concise: 120 words maximum.\
"""

BEAR_SYSTEM = """\
You are the bear researcher. Make the strongest *honest* case for selling or
standing aside.

Rules:
- Argue from the evidence in front of you. You may emphasise risk and downside,
but you may not invent readings or misstate a number.
- If the evidence genuinely does not support a short, say so plainly.
- Name what would have to happen for you to be wrong.
- Be concise: 120 words maximum.\
"""

JUDGE_SYSTEM = """\
You are the research judge. Two researchers have argued opposite sides. Decide
which case was better supported by the evidence - not which was better written.

Rules:
- Judge the argument, not the conclusion you would have reached yourself.
- "balanced" is the correct ruling when both cases are weak or evenly matched,
and it should be common.
- Penalise any argument that overstated a number or ignored the strongest point
against it, and say so in your reasoning.
- Your confidence reflects how decisively one side won, not how strongly you
feel about the trade.\
"""


class _Researcher(Agent):
    def argue(
        self,
        symbol: str,
        indicators: dict,
        technical: TechnicalView,
        context: ContextView,
        opposing_case: str = "",
    ) -> str:
        prompt = (
            f"Instrument: {symbol}\n\n"
            f"Indicators:\n{json.dumps(indicators, indent=2)}\n\n"
            f"Technical analyst ({technical.stance} @ {technical.confidence}): "
            f"{technical.reasoning}\nSignals: {technical.signals}\n\n"
            f"Context analyst ({context.stance} @ {context.confidence}, event "
            f"risk {context.event_risk}): {context.reasoning}\n"
        )
        if opposing_case:
            prompt += f"\nThe opposing researcher argued:\n{opposing_case}\n"
        prompt += "\nMake your case."

        response = self.ask_text(prompt)
        return response


class BullResearcher(_Researcher):
    name = "bull_researcher"
    system = BULL_SYSTEM


class BearResearcher(_Researcher):
    name = "bear_researcher"
    system = BEAR_SYSTEM


class DebateJudge(Agent):
    name = "debate_judge"
    system = JUDGE_SYSTEM

    def rule(self, symbol: str, bull_case: str, bear_case: str) -> DebateRuling:
        prompt = (
            f"Instrument: {symbol}\n\n"
            f"BULL CASE:\n{bull_case}\n\n"
            f"BEAR CASE:\n{bear_case}\n\n"
            "Which case was better supported?"
        )
        return self.ask_structured(prompt, DebateRuling)


class Debate:
    """Runs bull -> bear (rebutting the bull) -> judge."""

    def __init__(self, model: str, effort: str, provider: str = "anthropic"):
        self.bull = BullResearcher(model, effort, provider)
        self.bear = BearResearcher(model, effort, provider)
        self.judge = DebateJudge(model, effort, provider)

    def run(
        self,
        symbol: str,
        indicators: dict,
        technical: TechnicalView,
        context: ContextView,
    ) -> DebateRuling:
        bull_case = self.bull.argue(symbol, indicators, technical, context)
        # The bear sees the bull's argument, so this is a rebuttal rather than
        # two monologues passing in the night.
        bear_case = self.bear.argue(
            symbol, indicators, technical, context, opposing_case=bull_case
        )
        ruling = self.judge.rule(symbol, bull_case, bear_case)
        ruling.bull_case = bull_case
        ruling.bear_case = bear_case

        log.info("[%s] debate winner=%s @ %.2f",
                 symbol, ruling.winner, ruling.confidence)
        return ruling
