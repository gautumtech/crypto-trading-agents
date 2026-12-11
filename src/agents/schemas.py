"""Structured outputs exchanged between the agents.

Each analyst returns a validated Pydantic model, so the orchestrator never has
to parse prose or trust free-form JSON.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Action = Literal["buy", "sell", "hold"]
Stance = Literal["bullish", "bearish", "neutral"]


class TechnicalView(BaseModel):
    """The chart-reading analyst's verdict."""

    stance: Stance
    confidence: float = Field(ge=0.0, le=1.0)
    trend: Literal["uptrend", "downtrend", "ranging"]
    key_levels: list[float] = Field(
        default_factory=list,
        description="Nearby support/resistance prices that matter for this setup.",
    )
    signals: list[str] = Field(
        default_factory=list,
        description="Specific indicator readings driving the stance.",
    )
    reasoning: str


class ContextView(BaseModel):
    """Macro / news / sentiment read on the instrument."""

    stance: Stance
    confidence: float = Field(ge=0.0, le=1.0)
    themes: list[str] = Field(default_factory=list)
    event_risk: Literal["none", "low", "medium", "high"] = Field(
        description="Scheduled or unfolding events that could gap the price."
    )
    reasoning: str


class DebateRuling(BaseModel):
    """The research judge's ruling on the bull/bear exchange."""

    winner: Literal["bull", "bear", "balanced"]
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="How decisively one side won, not how strong the trade is.",
    )
    key_point: str = Field(description="The single argument that settled it.")
    overlooked_risk: str = Field(
        default="",
        description="Anything neither researcher addressed but should have.",
    )
    reasoning: str

    # Filled in by the orchestrator after the ruling, for the journal.
    bull_case: str = ""
    bear_case: str = ""


class RiskAssessment(BaseModel):
    """The risk manager's independent veto/approve opinion."""

    verdict: Literal["approve", "reduce", "reject"]
    max_position_pct: float = Field(
        ge=0.0, le=1.0,
        description="Largest fraction of equity this trade should be allowed.",
    )
    concerns: list[str] = Field(default_factory=list)
    reasoning: str


class TradeDecision(BaseModel):
    """The head trader's final, executable instruction."""

    action: Action
    confidence: float = Field(ge=0.0, le=1.0)
    position_pct: float = Field(
        ge=0.0, le=1.0,
        description="Fraction of account equity to deploy. 0 when action is hold.",
    )
    stop_loss: float | None = Field(
        default=None, description="Absolute price for the protective stop."
    )
    take_profit: float | None = Field(default=None)
    rationale: str
    dissent: str = Field(
        default="",
        description="The strongest argument against this trade, stated plainly.",
    )
