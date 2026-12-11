"""Configuration loading and the paper/live mode gate."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "state"
LOG_DIR = ROOT / "logs"
KILL_SWITCH = ROOT / "KILL_SWITCH"

#: Placing real orders requires TRADING_MODE=live *and* this exact string.
LIVE_CONFIRM_PHRASE = "I_UNDERSTAND_THE_RISK"


@dataclass(frozen=True)
class RiskConfig:
    max_position_pct: float = 0.02
    max_total_exposure_pct: float = 0.20
    max_open_positions: int = 3
    max_daily_loss_pct: float = 0.03
    min_confidence: float = 0.65
    stop_loss_atr_mult: float = 2.0
    take_profit_atr_mult: float = 3.0
    #: Smallest order the exchange will accept, in quote currency. An approved
    #: trade below this is raised up to it when the risk ceiling allows, so a
    #: small account can still trade.
    min_order_usd: float = 10.0


@dataclass(frozen=True)
class StrategyConfig:
    """The deterministic gate in front of the committee.

    Disabled by default so the system behaves exactly as before unless you ask
    for the gate. See src/strategy.py for the rules.
    """

    enabled: bool = False
    rule: str = "trend_following"
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Instrument:
    symbol: str
    market: str  # "crypto" | "forex"
    timeframe: str

    def __post_init__(self) -> None:
        if self.market not in ("crypto", "forex"):
            raise ValueError(
                f"{self.symbol}: market must be 'crypto' or 'forex', got {self.market!r}"
            )


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    effort: str
    watchlist: list[Instrument]
    lookback: int
    interval_seconds: int
    risk: RiskConfig
    enable_debate: bool = True
    enable_sentiment: bool = True
    enable_reflection: bool = True
    score_horizon: int = 6
    preferences: str = ""
    live: bool = False
    forex_backend: str = "oanda"
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    extras: dict = field(default_factory=dict)

    @property
    def mode(self) -> str:
        return "live" if self.live else "paper"


FOREX_BACKENDS = ("oanda", "mt5")

#: Which forex venue the factories build. The factories are handed only a
#: market name, so the choice lives here rather than being threaded through
#: every call site. load_settings() sets it; tests set it directly.
_forex_backend = "oanda"


def forex_backend() -> str:
    return _forex_backend


def set_forex_backend(name: str) -> str:
    """Validate and record the forex venue. Returns the normalised name."""
    global _forex_backend
    normalised = (name or "oanda").strip().lower()
    if normalised not in FOREX_BACKENDS:
        raise ValueError(
            f"forex_backend must be one of {FOREX_BACKENDS}, got {name!r}"
        )
    _forex_backend = normalised
    return normalised


def _resolve_live_mode() -> tuple[bool, str]:
    """Decide whether live trading is armed.

    Returns (is_live, reason). Live requires two independent opt-ins so that a
    stray env var alone can never start spending real money.
    """
    mode = os.getenv("TRADING_MODE", "paper").strip().lower()
    confirm = os.getenv("LIVE_TRADING_CONFIRM", "").strip()

    if mode != "live":
        return False, f"TRADING_MODE={mode!r} -> paper trading"
    if confirm != LIVE_CONFIRM_PHRASE:
        return False, (
            "TRADING_MODE=live but LIVE_TRADING_CONFIRM does not match "
            f"{LIVE_CONFIRM_PHRASE!r} -> falling back to paper trading"
        )
    return True, "live trading ARMED (real orders, real funds)"


def _load_preferences(filename: str | None) -> str:
    """Read the free-text trading style file, stripping comment lines."""
    if not filename:
        return ""
    path = ROOT / filename
    if not path.exists():
        return ""
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith("#")
    ]
    return "\n".join(lines).strip()


def load_settings(path: Path | str = ROOT / "config.yaml") -> tuple[Settings, str]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    watchlist = [Instrument(**item) for item in raw.get("watchlist", [])]
    if not watchlist:
        raise ValueError("config.yaml: 'watchlist' is empty - nothing to trade")

    live, reason = _resolve_live_mode()

    backend = set_forex_backend(
        os.getenv("FOREX_BACKEND", raw.get("forex_backend", "oanda"))
    )

    settings = Settings(
        provider=os.getenv("LLM_PROVIDER", raw.get("provider", "anthropic")).lower(),
        model=raw.get("model", "claude-opus-5-5"),
        effort=raw.get("effort", "high"),
        watchlist=watchlist,
        lookback=int(raw.get("lookback", 300)),
        interval_seconds=int(raw.get("interval_seconds", 900)),
        risk=RiskConfig(**(raw.get("risk") or {})),
        enable_debate=bool(raw.get("enable_debate", True)),
        enable_sentiment=bool(raw.get("enable_sentiment", True)),
        enable_reflection=bool(raw.get("enable_reflection", True)),
        score_horizon=int(raw.get("score_horizon", 6)),
        preferences=_load_preferences(raw.get("preferences_file")),
        live=live,
        forex_backend=backend,
        strategy=StrategyConfig(**(raw.get("strategy") or {})),
    )
    STATE_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    return settings, reason


def kill_switch_engaged() -> bool:
    """A file-based emergency stop: `touch KILL_SWITCH` halts all new orders."""
    return KILL_SWITCH.exists()
