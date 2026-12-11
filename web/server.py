"""Dashboard API.

Read-only by default. The two mutating endpoints - run a cycle, toggle the kill
switch - are deliberately explicit, and the server binds to localhost only:
this UI can place real orders when the engine is in live mode, so it must never
be exposed to a network.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import math
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.analysis.scorer import load_journal, score_all
from src.config import (
    KILL_SWITCH, forex_backend, load_settings, kill_switch_engaged,
)
from src.datafeed import factory as data_factory
from src.datafeed.sentiment import fetch_fear_greed
from src.engine import TradingEngine
from src.execution import factory as broker_factory
from src.execution.paper import PaperBroker
from src.risk import guard

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Crypto-Trading-Agents", docs_url="/api/docs")

# Optional HTTP Basic Auth. This server is localhost-only by default; if it is
# ever exposed on a network (a cloud deploy), set DASHBOARD_PASSWORD so the
# dashboard - which can toggle the kill switch and run cycles - is not open to
# anyone with the URL. When the var is empty (the local default) auth is off.
_DASH_USER = os.getenv("DASHBOARD_USER", "admin")
_DASH_PASS = os.getenv("DASHBOARD_PASSWORD", "")


@app.middleware("http")
async def _basic_auth(request: Request, call_next):
    if _DASH_PASS and request.url.path != "/healthz":
        header = request.headers.get("authorization", "")
        ok = False
        if header.startswith("Basic "):
            try:
                user, _, pw = base64.b64decode(header[6:]).decode().partition(":")
                ok = (secrets.compare_digest(user, _DASH_USER)
                      and secrets.compare_digest(pw, _DASH_PASS))
            except Exception:  # noqa: BLE001 - malformed header is just a 401
                ok = False
        if not ok:
            return Response(
                "Authentication required", status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="dashboard"'},
            )
    return await call_next(request)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# One cycle at a time - concurrent cycles would double-size positions.
_cycle_lock = asyncio.Lock()
_last_cycle: list[dict] = []


def _settings():
    settings, reason = load_settings()
    return settings, reason


@app.get("/healthz")
def healthz() -> dict:
    """Unauthenticated liveness probe for a host's health check."""
    return {"ok": True}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/guide")
def guide() -> FileResponse:
    return FileResponse(STATIC_DIR / "guide.html")


@app.get("/api/setup")
def setup() -> dict:
    """A live readiness check, one entry per setup step.

    The guide page polls this so each step turns green the moment it is done.
    Every check is wrapped: a step that cannot be verified reports "unknown"
    rather than taking the whole page down.
    """
    import os

    settings, _ = _settings()
    steps: list[dict] = []

    def step(id, title, ok, detail, fix="", optional=False):
        steps.append({"id": id, "title": title, "ok": ok,
                      "detail": detail, "fix": fix, "optional": optional})

    # 1. The AI key - the one hard requirement.
    provider = settings.provider
    env_var = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
    key = os.getenv(env_var, "")
    key_ok = bool(key) and not key.startswith("sk-...") and len(key) > 20
    step("llm", "Add your AI key",
         key_ok,
         f"{env_var} is set" if key_ok
         else f"{env_var} is missing or still a placeholder",
         f"Open the .env file, paste your real {env_var}, and restart the "
         "dashboard. The key also needs a few dollars of credit on the "
         "provider's billing page.")

    # 2. Crypto data - should be green with no setup at all.
    crypto = next((i for i in settings.watchlist if i.market == "crypto"), None)
    if crypto:
        try:
            price = data_factory.get_provider("crypto").fetch_price(crypto.symbol)
            step("crypto", "Crypto prices (automatic)", True,
                 f"{crypto.symbol} = {price:,.2f}",
                 "")
        except Exception as exc:  # noqa: BLE001
            step("crypto", "Crypto prices (automatic)", False,
                 str(exc)[:120],
                 "This needs no account. If it fails, your network may block "
                 "the exchange - try CRYPTO_EXCHANGE=kraken in .env.")

    # 3. Forex via MetaTrader 5 - optional.
    forex = next((i for i in settings.watchlist if i.market == "forex"), None)
    if forex and forex_backend() == "mt5":
        try:
            price = data_factory.get_provider("forex").fetch_price(forex.symbol)
            step("forex", "Connect MetaTrader 5 (optional)", True,
                 f"{forex.symbol} = {price:,.5f}", "", optional=True)
        except Exception as exc:  # noqa: BLE001
            step("forex", "Connect MetaTrader 5 (optional)", False,
                 str(exc).split(".")[0][:120],
                 "Open MetaTrader 5, then File > Open an Account and create a "
                 "demo trading account (not an MQL5.com login).", optional=True)

        # 3b. Algo trading toggle + account size - only meaningful once connected.
        try:
            from src.datafeed.mt5 import get_session

            s = get_session()
            s.ensure()
            terminal = s.mt5.terminal_info()
            account = s.mt5.account_info()
            algo_ok = bool(getattr(terminal, "trade_allowed", False))
            step("algo", "Turn on Algo Trading (for orders)", algo_ok,
                 "Algo Trading is enabled" if algo_ok
                 else "Algo Trading is OFF - forex orders would be rejected",
                 "Click the 'Algo Trading' button in the MT5 toolbar so it "
                 "turns green. Prices work without it; orders do not.",
                 optional=True)

            meta = s.symbol_meta(forex.symbol)
            price = data_factory.get_provider("forex").fetch_price(forex.symbol)
            needed = (meta["volume_min"] * meta["contract_size"] * price
                      / settings.risk.max_position_pct)
            big_enough = account.equity >= needed
            step("size", "Fund the forex account enough", big_enough,
                 f"Equity {account.equity:,.0f} {account.currency}" + (
                     "" if big_enough
                     else f" - a forex trade needs about {needed:,.0f} here"),
                 f"Open a demo account with about {needed:,.0f} deposit. Below "
                 "that the smallest allowed trade is bigger than your risk "
                 "limit, so forex trades are refused (crypto is unaffected).",
                 optional=True)
        except Exception:  # noqa: BLE001 - not connected yet; step 3 covers it
            pass

    # 4. Mode - informational, always "ok".
    step("mode", "Trading mode", True,
         "PAPER - simulated money, safe to run" if not settings.live
         else "LIVE - real orders, real funds",
         "Stay in paper mode (TRADING_MODE=paper) until you trust it.")

    ready = all(s["ok"] for s in steps if s["id"] in ("llm", "crypto"))
    return {"ready": ready, "mode": settings.mode, "steps": steps}


@app.get("/api/status")
def status() -> dict:
    settings, reason = _settings()
    return {
        "mode": settings.mode,
        "live": settings.live,
        "mode_reason": reason,
        "provider": settings.provider,
        "model": settings.model,
        "effort": settings.effort,
        "forex_backend": settings.forex_backend,
        "interval_seconds": settings.interval_seconds,
        "kill_switch": kill_switch_engaged(),
        "features": {
            "debate": settings.enable_debate,
            "sentiment": settings.enable_sentiment,
            "reflection": settings.enable_reflection,
            "preferences": bool(settings.preferences),
        },
        "risk": {
            "max_position_pct": settings.risk.max_position_pct,
            "max_total_exposure_pct": settings.risk.max_total_exposure_pct,
            "max_open_positions": settings.risk.max_open_positions,
            "max_daily_loss_pct": settings.risk.max_daily_loss_pct,
            "min_confidence": settings.risk.min_confidence,
        },
        "server_time": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/settings")
def settings_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "settings.html")


# Plain-language descriptions of the trend-following rule, resolved against the
# live params so the settings page explains the exact thresholds in force.
def _strategy_rules(strat) -> list[dict]:
    p = strat.params or {}
    adx = p.get("adx_min", 20)
    rsi_max = p.get("rsi_max", 70)
    rsi_min = p.get("rsi_min", 30)
    rows = [
        {"name": "Trend direction",
         "long": "EMA20 > EMA50" + (" > EMA200" if p.get("require_ema200", True) else ""),
         "short": "EMA20 < EMA50" + (" < EMA200" if p.get("require_ema200", True) else ""),
         "why": "Only trade with the trend, short- and long-term aligned."},
        {"name": "Trend strength",
         "long": f"ADX >= {adx}", "short": f"ADX >= {adx}",
         "why": "Below this the market is ranging (chop), so no trade."},
        {"name": "Not over-extended",
         "long": f"RSI < {rsi_max}", "short": f"RSI > {rsi_min}",
         "why": "Don't buy an already-stretched move or sell an exhausted one."},
    ]
    if p.get("require_macd", True):
        rows.append({"name": "Momentum agrees",
                     "long": "MACD histogram > 0", "short": "MACD histogram < 0",
                     "why": "Momentum must point the same way as the trend."})
    return rows


@app.get("/api/settings")
def settings_detail() -> dict:
    """Everything the agent is configured with, read-only, for the settings page."""
    settings, reason = _settings()
    broker = broker_factory.get_broker("crypto", settings.live)
    if isinstance(broker, PaperBroker):
        broker.reload_if_changed()

    equity = None
    try:
        equity = (broker.get_equity({}) if isinstance(broker, PaperBroker)
                  else broker.get_equity())
    except Exception:  # noqa: BLE001
        pass

    strat = settings.strategy
    return {
        "mode": settings.mode,
        "mode_reason": reason,
        "kill_switch": kill_switch_engaged(),
        "model": {
            "provider": settings.provider,
            "model": settings.model,
            "effort": settings.effort,
        },
        "forex_backend": settings.forex_backend,
        "interval_seconds": settings.interval_seconds,
        "account": {"venue": broker.name, "equity": equity,
                    "currency": "USD"},
        "features": {
            "debate": settings.enable_debate,
            "sentiment": settings.enable_sentiment,
            "reflection": settings.enable_reflection,
            "preferences": bool(settings.preferences),
        },
        "strategy": {
            "enabled": strat.enabled,
            "rule": strat.rule,
            "params": strat.params,
            "explained": _strategy_rules(strat) if strat.enabled else [],
        },
        "risk": {
            "max_position_pct": settings.risk.max_position_pct,
            "max_total_exposure_pct": settings.risk.max_total_exposure_pct,
            "max_open_positions": settings.risk.max_open_positions,
            "max_daily_loss_pct": settings.risk.max_daily_loss_pct,
            "min_confidence": settings.risk.min_confidence,
            "min_order_usd": settings.risk.min_order_usd,
            "stop_loss_atr_mult": settings.risk.stop_loss_atr_mult,
            "take_profit_atr_mult": settings.risk.take_profit_atr_mult,
        },
        "agents": [
            {"name": "Technical analyst",
             "role": "Reads price action and indicators only."},
            {"name": "Context analyst",
             "role": "Searches recent news and reads the Fear & Greed index."},
            {"name": "Bull researcher",
             "role": "Argues the strongest case FOR the trade.",
             "on": settings.enable_debate},
            {"name": "Bear researcher",
             "role": "Argues the strongest case AGAINST the trade.",
             "on": settings.enable_debate},
            {"name": "Debate judge",
             "role": "Decides which side won.",
             "on": settings.enable_debate},
            {"name": "Risk manager",
             "role": "Starts from 'reject'; protects capital, not profit."},
            {"name": "Head trader",
             "role": "Makes the final buy/sell/hold call, with a counter-argument."},
        ],
        "watchlist": [
            {"symbol": i.symbol, "market": i.market, "timeframe": i.timeframe}
            for i in settings.watchlist
        ],
    }


@app.get("/api/watchlist")
def watchlist() -> list[dict]:
    settings, _ = _settings()
    rows = []
    for inst in settings.watchlist:
        row = {
            "symbol": inst.symbol,
            "market": inst.market,
            "timeframe": inst.timeframe,
            "price": None,
            "error": None,
        }
        try:
            provider = data_factory.get_provider(inst.market)
            row["price"] = provider.fetch_price(inst.symbol)
        except Exception as exc:  # noqa: BLE001 - a dead feed is a UI state
            row["error"] = str(exc)[:140]
        rows.append(row)
    return rows


@app.get("/api/ohlcv")
def ohlcv(
    symbol: str, timeframe: str = "1h", limit: int = 120,
    before: float | None = None,
) -> dict:
    """Recent closed candles plus the EMAs the strategy reads, for the chart.

    The EMAs are computed with the same function the committee uses, so the lines
    on the chart are exactly what the trend gate sees - the picture and the
    decision cannot disagree.

    `before` (epoch ms) asks instead for the page of candles ending just before
    that time, so the chart can load older history as the user scrolls back.
    """
    from src import indicators

    settings, _ = _settings()
    inst = next((i for i in settings.watchlist if i.symbol == symbol), None)
    market = inst.market if inst else ("forex" if "_" in symbol else "crypto")
    limit = max(10, min(limit, 400))
    warm = 220  # extra lead-in bars so EMA200 is warm before the shown window

    try:
        provider = data_factory.get_provider(market)
        if before:
            # Older page: fetch the bars ending just before `before`, with extra
            # lead-in so EMA200 is warm, then keep the `limit` bars to display.
            df = provider.fetch_ohlcv_before(
                symbol, timeframe, int(before), limit + warm
            )
        else:
            # Pull enough history that EMA200 is warm even when `limit` is small.
            df = provider.fetch_ohlcv(symbol, timeframe, max(limit, warm))
    except NotImplementedError:
        return {"symbol": symbol, "market": market,
                "error": "history is not available for this venue", "candles": []}
    except Exception as exc:  # noqa: BLE001 - a dead feed is a UI state
        return {"symbol": symbol, "market": market, "error": str(exc)[:160],
                "candles": []}

    needed = {"timestamp", "open", "high", "low", "close"}
    if df is None or df.empty or not needed.issubset(df.columns):
        return {"symbol": symbol, "market": market,
                "error": "no candles available", "candles": []}

    ema20 = indicators.ema(df["close"], 20)
    ema50 = indicators.ema(df["close"], 50)
    ema200 = indicators.ema(df["close"], 200) if len(df) >= 200 else None

    tail = df.tail(limit)
    idx = tail.index
    candles = []
    for i in idx:
        candles.append({
            "ts": df.loc[i, "timestamp"].isoformat(),
            "open": float(df.loc[i, "open"]),
            "high": float(df.loc[i, "high"]),
            "low": float(df.loc[i, "low"]),
            "close": float(df.loc[i, "close"]),
            "ema20": float(ema20.loc[i]),
            "ema50": float(ema50.loc[i]),
            "ema200": (float(ema200.loc[i])
                       if ema200 is not None and ema200.loc[i] == ema200.loc[i]
                       else None),
        })
    return {"symbol": symbol, "market": market, "timeframe": timeframe,
            "candles": candles}


@app.get("/api/portfolio")
def portfolio() -> dict:
    settings, _ = _settings()
    broker = broker_factory.get_broker("crypto", settings.live)
    if isinstance(broker, PaperBroker):
        broker.reload_if_changed()  # pick up trades placed elsewhere

    prices: dict[str, float] = {}
    for inst in settings.watchlist:
        try:
            prices[inst.symbol] = data_factory.get_provider(inst.market).fetch_price(
                inst.symbol
            )
        except Exception:  # noqa: BLE001
            continue

    if isinstance(broker, PaperBroker):
        equity = broker.get_equity(prices)
        cash, realised = broker.cash, broker.realised_pnl
    else:
        equity, cash, realised = broker.get_equity(), None, None

    positions = []
    for symbol, pos in broker.get_positions().items():
        price = prices.get(symbol)
        positions.append(
            {
                "symbol": symbol,
                "side": pos.side,
                "quantity": pos.quantity,
                "entry_price": pos.entry_price,
                "current_price": price,
                "stop_loss": pos.stop_loss,
                "take_profit": pos.take_profit,
                "unrealised_pnl": pos.unrealised_pnl(price) if price else None,
                "unrealised_pct": (
                    (pos.unrealised_pnl(price) / (pos.entry_price * pos.quantity) * 100)
                    if price and pos.entry_price and pos.quantity
                    else None
                ),
            }
        )

    return {
        "venue": broker.name,
        "mode": settings.mode,
        "equity": equity,
        "cash": cash,
        "realised_pnl": realised,
        "positions": positions,
        "equity_curve": _equity_curve(broker),
    }


def _equity_curve(broker) -> list[dict]:
    """Running realised P&L from the paper broker's own trade history."""
    if not isinstance(broker, PaperBroker):
        return []
    running = 0.0
    curve = []
    for event in broker.history:
        if event.get("event") == "close":
            running += event.get("pnl", 0.0)
            curve.append({"ts": event["ts"], "realised": round(running, 2)})
    return curve


@app.get("/api/trades")
def trades(limit: int = 100) -> dict:
    """Round-trip trades, newest first, for the clickable history list.

    Pairs the paper broker's open/close events into completed trades - each with
    an entry and an exit - so the UI can jump the chart to any past trade and
    mark where it was opened and closed. Positions still open are listed on top
    with no exit yet. Only the paper broker keeps this journal; a live venue
    returns an empty list here (its fills live in the exchange/terminal history).
    """
    settings, _ = _settings()
    broker = broker_factory.get_broker("crypto", settings.live)
    if not isinstance(broker, PaperBroker):
        return {"trades": [], "note": "trade history is available in paper mode",
                "closed_count": 0, "open_count": 0}
    broker.reload_if_changed()

    tf_of = {i.symbol: i.timeframe for i in settings.watchlist}
    mkt_of = {i.symbol: i.market for i in settings.watchlist}

    def _tf(sym: str) -> str:
        return tf_of.get(sym, "1h")

    def _mkt(sym: str) -> str:
        return mkt_of.get(sym, "forex" if "_" in sym else "crypto")

    # One position per symbol, so opens and closes alternate: pair them up.
    open_ev: dict[str, dict] = {}
    done: list[dict] = []
    for ev in broker.history:
        kind = ev.get("event")
        if kind == "open":
            open_ev[ev["symbol"]] = ev
        elif kind == "close":
            o = open_ev.pop(ev["symbol"], None)
            if not o:
                continue
            entry = float(o["price"])
            qty = float(o.get("quantity", 0) or 0)
            pnl = ev.get("pnl")
            done.append({
                "symbol": o["symbol"], "market": _mkt(o["symbol"]),
                "timeframe": _tf(o["symbol"]),
                "side": "long" if o.get("side") == "buy" else "short",
                "quantity": qty,
                "entry_ts": o["ts"], "entry_price": entry,
                "exit_ts": ev["ts"], "exit_price": float(ev["price"]),
                "pnl": pnl,
                "pnl_pct": (pnl / (entry * qty) * 100)
                           if (pnl is not None and entry and qty) else None,
                "reason": ev.get("reason"), "open": False,
            })
    done.sort(key=lambda t: t["exit_ts"], reverse=True)

    # Currently open positions sit at the top of the list, exit not yet known.
    open_trades: list[dict] = []
    for sym, pos in broker.get_positions().items():
        open_trades.append({
            "symbol": sym, "market": _mkt(sym), "timeframe": _tf(sym),
            "side": pos.side, "quantity": pos.quantity,
            "entry_ts": pos.opened_at, "entry_price": pos.entry_price,
            "exit_ts": None, "exit_price": None,
            "pnl": None, "pnl_pct": None,
            "stop_loss": pos.stop_loss, "take_profit": pos.take_profit,
            "reason": None, "open": True,
        })

    return {"trades": (open_trades + done)[:limit],
            "closed_count": len(done), "open_count": len(open_trades)}


@app.get("/api/decisions")
def decisions(limit: int = 40) -> list[dict]:
    """Recent journal entries, newest first, trimmed for the UI."""
    entries = load_journal()[-limit:]
    out = []
    for e in reversed(entries):
        if "error" in e:
            out.append({"ts": e.get("ts"), "symbol": e.get("symbol"),
                        "error": e["error"]})
            continue
        if e.get("skipped"):
            # The strategy gate stopped the cycle before any model ran.
            signal = e.get("signal") or {}
            out.append({
                "ts": e.get("ts"), "symbol": e.get("symbol"),
                "market": e.get("market"), "price": e.get("price"),
                "skipped": True,
                "signal_rule": signal.get("rule"),
                "signal_failed": signal.get("failed", []),
            })
            continue
        decision = e.get("decision") or {}
        guard = e.get("guard") or {}
        order = e.get("order") or {}
        debate = e.get("debate") or {}
        out.append(
            {
                "ts": e.get("ts"),
                "symbol": e.get("symbol"),
                "market": e.get("market"),
                "price": e.get("price"),
                "action": decision.get("action"),
                "confidence": decision.get("confidence"),
                "position_pct": decision.get("position_pct"),
                "stop_loss": decision.get("stop_loss"),
                "take_profit": decision.get("take_profit"),
                "rationale": decision.get("rationale"),
                "dissent": decision.get("dissent"),
                "technical": (e.get("technical") or {}).get("stance"),
                "context": (e.get("context") or {}).get("stance"),
                "risk_verdict": (e.get("risk") or {}).get("verdict"),
                "debate_winner": debate.get("winner"),
                "approved": guard.get("approved"),
                "guard_reasons": guard.get("reasons", []),
                "filled": bool(order.get("ok")),
                "dry_run": e.get("dry_run", False),
            }
        )
    return out


@app.get("/api/sizing")
def sizing() -> dict:
    """What a trade would actually be, if one were approved right now.

    The committee decides *whether* to trade; this is the arithmetic that
    decides *how much* - and on a leveraged venue it is also where a position
    can turn out to be untradeable, because brokers have a minimum lot size
    that a small account cannot reach under a percentage cap.
    """
    settings, _ = _settings()
    broker = broker_factory.get_broker("crypto", settings.live)
    if isinstance(broker, PaperBroker):
        broker.reload_if_changed()  # pick up trades placed elsewhere
    pct = settings.risk.max_position_pct

    prices: dict[str, float] = {}
    for inst in settings.watchlist:
        try:
            prices[inst.symbol] = data_factory.get_provider(
                inst.market).fetch_price(inst.symbol)
        except Exception:  # noqa: BLE001
            continue

    equity = (
        broker.get_equity(prices) if isinstance(broker, PaperBroker)
        else broker.get_equity()
    )

    rows = []
    for inst in settings.watchlist:
        row: dict = {
            "symbol": inst.symbol, "market": inst.market,
            "price": prices.get(inst.symbol), "quantity": None,
            "notional": None, "tradeable": None, "note": None,
        }
        price = prices.get(inst.symbol)
        if not price:
            row["note"] = "no price"
            rows.append(row)
            continue

        quantity = guard.compute_quantity(pct, equity, price)
        row["quantity"] = quantity
        row["notional"] = quantity * price
        row["tradeable"] = True

        # Several floors can bite at once, and each is a separate reason the
        # trade would not happen - so they accumulate rather than overwrite.
        notes: list[str] = []

        # The $10 dust filter applies on every venue.
        if row["notional"] < 10:
            row["tradeable"] = False
            notes.append("below the $10 minimum order size")

        # A leveraged forex venue has its own floor, and it is much higher.
        if inst.market == "forex" and forex_backend() == "mt5":
            try:
                from src.datafeed.mt5 import get_session

                meta = get_session().symbol_meta(inst.symbol)
                lots = quantity / meta["contract_size"]
                step = meta["volume_step"]
                row["lots"] = lots
                row["lot_step"] = step
                # What the broker would actually receive: it is rounded DOWN
                # to the volume step, so an under-sized order becomes 0.
                row["lots_sent"] = (
                    math.floor(round(lots / step, 9)) * step if step else lots
                )
                row["min_lots"] = meta["volume_min"]
                min_notional = (
                    meta["volume_min"] * meta["contract_size"] * price
                )
                row["min_notional"] = min_notional
                if lots < meta["volume_min"]:
                    row["tradeable"] = False
                    notes.append(
                        f"{lots:.5f} lots is under the broker minimum "
                        f"{meta['volume_min']} - needs "
                        f"{min_notional / pct:,.0f} equity at {pct:.0%}"
                    )
            except Exception as exc:  # noqa: BLE001 - a dead feed is a UI state
                notes.append(str(exc)[:120])

        row["note"] = " · ".join(notes) or None
        rows.append(row)

    return {
        "equity": equity,
        "venue": broker.name,
        "position_pct": pct,
        "max_open_positions": settings.risk.max_open_positions,
        "rows": rows,
    }


@app.get("/api/performance")
def performance(horizon: int = 6) -> dict:
    """Scored track record. Hits the data API, so it is not free - the UI calls
    it on demand rather than on the poll timer."""
    report = score_all(horizon)
    data = report.as_dict()
    data["recent"] = [
        {
            "ts": s.ts, "symbol": s.symbol, "action": s.action,
            "confidence": s.confidence, "outcome": s.outcome,
            "return_pct": s.directional_return_pct, "traded": s.traded,
        }
        for s in sorted(report.scored, key=lambda x: x.ts, reverse=True)[:25]
    ]
    return data


@app.get("/api/sentiment")
def sentiment() -> dict:
    return fetch_fear_greed() or {"value": None, "label": "unavailable",
                                  "interpretation": ""}


@app.post("/api/cycle")
async def run_cycle(dry_run: bool = True) -> dict:
    """Run one decision cycle.

    Defaults to dry_run=True so a stray click cannot place an order; the UI
    must ask explicitly for a live cycle.
    """
    global _last_cycle

    if _cycle_lock.locked():
        raise HTTPException(409, "a cycle is already running")

    async with _cycle_lock:
        settings, _ = _settings()
        engine = TradingEngine(settings, dry_run=dry_run)
        # The engine is blocking (network + model calls) - keep the loop free.
        entries = await asyncio.to_thread(engine.run_cycle)
        _last_cycle = entries
        return {
            "ok": True,
            "dry_run": dry_run,
            "mode": settings.mode,
            "count": len(entries),
            "symbols": [e.get("symbol") for e in entries],
        }


@app.get("/api/cycle/last")
def last_cycle() -> list[dict]:
    return _last_cycle


@app.post("/api/kill")
def kill(engage: bool = True) -> dict:
    if engage:
        KILL_SWITCH.write_text("engaged from dashboard\n", encoding="utf-8")
    elif KILL_SWITCH.exists():
        KILL_SWITCH.unlink()
    return {"kill_switch": kill_switch_engaged()}
