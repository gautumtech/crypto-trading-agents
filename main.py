#!/usr/bin/env python3
"""Crypto-Trading-Agents - command line entry point.

    python main.py status          show config, mode and account state
    python main.py analyse         run one cycle, decide but never place orders
    python main.py once            run one full cycle (orders allowed)
    python main.py run             run continuously until interrupted
    python main.py score           grade past decisions against what price did
    python main.py serve           start the web dashboard
    python main.py panic           engage the kill switch
    python main.py resume          clear the kill switch
"""
from __future__ import annotations

import argparse
import logging
import sys

from rich.console import Console
from rich.table import Table

from src.config import KILL_SWITCH, LOG_DIR, load_settings, kill_switch_engaged
from src.datafeed import factory as data_factory
from src.engine import TradingEngine
from src.execution import factory as broker_factory
from src.execution.paper import PaperBroker

console = Console()


def setup_logging(verbose: bool) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stderr),
            logging.FileHandler(LOG_DIR / "engine.log", encoding="utf-8"),
        ],
    )
    for noisy in ("httpx", "httpx2", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def banner(settings, reason: str) -> None:
    if settings.live:
        console.print(
            "\n[bold white on red] LIVE TRADING ARMED - orders use real funds "
            "[/bold white on red]\n"
        )
    else:
        console.print("\n[bold green]PAPER MODE[/bold green] - no real orders\n")

    console.print(f"[dim]{reason}[/dim]")

    extras = [
        name
        for name, on in (
            ("debate", settings.enable_debate),
            ("sentiment", settings.enable_sentiment),
            ("reflection", settings.enable_reflection),
            ("preferences", bool(settings.preferences)),
        )
        if on
    ]
    console.print(
        f"[dim]provider={settings.provider} model={settings.model} "
        f"effort={settings.effort} "
        f"forex={settings.forex_backend} "
        f"interval={settings.interval_seconds}s "
        f"extras={','.join(extras) if extras else 'none'}[/dim]\n"
    )
    if kill_switch_engaged():
        console.print(
            "[bold yellow]KILL_SWITCH is engaged - no orders will be placed"
            "[/bold yellow]\n"
        )


def cmd_status(settings) -> None:
    table = Table(title="Watchlist", header_style="bold cyan")
    table.add_column("Symbol")
    table.add_column("Market")
    table.add_column("Timeframe")
    table.add_column("Last price", justify="right")
    table.add_column("Status")

    for inst in settings.watchlist:
        try:
            provider = data_factory.get_provider(inst.market)
            price = f"{provider.fetch_price(inst.symbol):,.6f}".rstrip("0").rstrip(".")
            status = "[green]ok[/green]"
        except Exception as exc:  # noqa: BLE001
            price, status = "-", f"[red]{str(exc)[:60]}[/red]"
        table.add_row(inst.symbol, inst.market, inst.timeframe, price, status)
    console.print(table)

    risk = settings.risk
    console.print(
        f"\n[bold]Risk limits[/bold]  position<={risk.max_position_pct:.1%}  "
        f"exposure<={risk.max_total_exposure_pct:.1%}  "
        f"open<={risk.max_open_positions}  "
        f"daily loss<={risk.max_daily_loss_pct:.1%}  "
        f"min confidence={risk.min_confidence:.2f}"
    )

    if not settings.live:
        broker = broker_factory.get_broker("crypto", False)
        if isinstance(broker, PaperBroker):
            console.print(
                f"[bold]Paper account[/bold]  cash={broker.cash:,.2f}  "
                f"realised P&L={broker.realised_pnl:,.2f}  "
                f"open positions={len(broker.positions)}"
            )


def cmd_score(horizon: int) -> None:
    """Grade past decisions against what price actually did next."""
    from src.analysis.scorer import score_all

    console.print(f"[dim]scoring journal at a {horizon}-bar horizon...[/dim]\n")
    data = score_all(horizon).as_dict()

    if not data["actionable"]:
        console.print(
            "[yellow]No buy/sell calls are old enough to score yet.[/yellow]\n"
            f"[dim]{data['unscoreable']} entries skipped - a decision becomes "
            "scoreable once the horizon has elapsed.[/dim]"
        )
        return

    hit = data["overall_hit_rate"]
    console.print(
        f"[bold]{data['actionable']} directional calls scored[/bold]  "
        f"hit rate [bold]{'n/a' if hit is None else format(hit, '.0%')}[/bold]  "
        f"avg return [bold]{data['overall_avg_return_pct']:+.2f}%[/bold]"
    )

    table = Table(title="Confidence calibration", header_style="bold cyan")
    table.add_column("Bucket")
    table.add_column("N", justify="right")
    table.add_column("Hit rate", justify="right")
    table.add_column("Avg return", justify="right")
    for bucket, row in data["by_confidence"].items():
        if not row["n"]:
            continue
        table.add_row(
            bucket,
            str(row["n"]),
            "-" if row["hit_rate"] is None else format(row["hit_rate"], ".0%"),
            "-" if row["avg_return_pct"] is None
            else f"{row['avg_return_pct']:+.2f}%",
        )
    console.print(table)
    console.print(
        "[dim]If the top bucket does not beat the lower ones, the committee's "
        "confidence is not calibrated.[/dim]"
    )

    guard = data["guard_impact"]
    console.print(
        f"\n[bold]Risk guard:[/bold] {guard['blocked']['verdict']}  "
        f"[dim]({guard['blocked']['n']} blocked, "
        f"{guard['allowed']['n']} allowed)[/dim]"
    )


def cmd_trade(settings, trade_args: list[str]) -> int:
    """Place a manual, user-directed order: SIDE SYMBOL NOTIONAL."""
    from src import manual

    if len(trade_args) != 3:
        console.print(
            "[red]Usage:[/red] python main.py trade SIDE SYMBOL NOTIONAL\n"
            "[dim]e.g.  python main.py trade sell EUR_USD 20[/dim]"
        )
        return 2

    side, symbol, notional_str = trade_args
    try:
        notional = float(notional_str)
    except ValueError:
        console.print(f"[red]NOTIONAL must be a number, got {notional_str!r}[/red]")
        return 2

    try:
        plan = manual.build_plan(symbol, side, notional, settings)
    except (ValueError, RuntimeError) as exc:
        console.print(f"[red]{exc}[/red]")
        return 1

    console.print(
        f"\n[bold]{plan.side.upper()} {plan.symbol}[/bold]  "
        f"({plan.market}, {'LIVE' if settings.live else 'PAPER'})\n"
        f"  price      {plan.price:,.6f}".rstrip("0").rstrip(".") + "\n"
        f"  size       {plan.notional:,.2f} -> {plan.quantity:,.8f} units\n"
        f"  stop loss  {plan.stop_loss:,.6f}".rstrip("0").rstrip(".") + "\n"
        f"  take profit {plan.take_profit:,.6f}".rstrip("0").rstrip(".")
    )

    if settings.live:
        console.print(
            "\n[bold white on red] LIVE ORDER - real funds [/bold white on red]"
        )

    _, order = manual.place(symbol, side, notional, settings)
    if order is None:
        console.print("[yellow]No order returned.[/yellow]")
        return 1
    if order.ok:
        console.print(
            f"\n[bold green]FILLED[/bold green] {order.quantity:,.8f} "
            f"{plan.symbol} @ {order.price:,.6f}".rstrip("0").rstrip(".")
            + f"  [dim]({order.message})[/dim]"
        )
        return 0
    console.print(f"\n[red]Order rejected:[/red] {order.message}")
    return 1


def cmd_close(settings, trade_args: list[str]) -> int:
    """Close an open position now: close SYMBOL."""
    from src import manual

    if len(trade_args) != 1:
        console.print(
            "[red]Usage:[/red] python main.py close SYMBOL\n"
            "[dim]e.g.  python main.py close EUR_USD[/dim]"
        )
        return 2

    res = manual.close(trade_args[0], settings)
    if not res["ok"]:
        console.print(f"[yellow]{res['message']}[/yellow]")
        return 1

    colour = "green" if res["pnl"] >= 0 else "red"
    console.print(
        f"\n[bold]CLOSED[/bold] {res['side'].upper()} {res['symbol']} "
        f"{res['quantity']:,.8f} @ {res['price']:,.6f}".rstrip("0").rstrip(".")
        + f"  realised P&L [bold {colour}]{res['pnl']:+,.4f}[/bold {colour}]"
    )
    if res.get("priced_at_entry"):
        console.print(
            "[dim]Price feed was unavailable, so it was closed at entry price "
            "(P&L is fees only).[/dim]"
        )
    return 0


def print_cycle(entries: list[dict]) -> None:
    table = Table(title="Cycle result", header_style="bold cyan")
    table.add_column("Symbol")
    table.add_column("Tech")
    table.add_column("Context")
    table.add_column("Debate")
    table.add_column("Risk")
    table.add_column("Decision")
    table.add_column("Conf", justify="right")
    table.add_column("Outcome")

    colours = {"buy": "green", "sell": "red", "hold": "yellow"}
    for e in entries:
        if "error" in e:
            table.add_row(
                e["symbol"], "-", "-", "-", "-", "-", "-",
                f"[red]{e['error'][:40]}[/red]",
            )
            continue

        if e.get("skipped"):
            # The strategy gate stopped before any agent ran.
            failed = "; ".join((e.get("signal") or {}).get("failed", []))
            table.add_row(
                e["symbol"], "-", "-", "-", "-", "[dim]no setup[/dim]", "-",
                f"[dim]{failed[:40]}[/dim]",
            )
            continue

        decision, g, order = e["decision"], e["guard"], e.get("order")
        if order and order.get("ok"):
            outcome = f"[bold green]FILLED {order['quantity']:.6g}[/bold green]"
        elif order:
            outcome = f"[red]rejected: {order['message'][:35]}[/red]"
        elif e.get("dry_run") and g["approved"]:
            outcome = "[cyan]would trade (dry run)[/cyan]"
        else:
            reason = g["reasons"][0][:40] if g["reasons"] else "no trade"
            outcome = f"[dim]{reason}[/dim]"

        action = decision["action"]
        colour = colours.get(action, "white")
        debate = (e.get("debate") or {}).get("winner", "-")
        table.add_row(
            e["symbol"],
            e["technical"]["stance"],
            e["context"]["stance"],
            debate,
            e["risk"]["verdict"],
            f"[{colour}]{action.upper()}[/{colour}]",
            f"{decision['confidence']:.2f}",
            outcome,
        )
    console.print(table)

    for e in entries:
        if "decision" in e and e["decision"]["action"] != "hold":
            console.print(
                f"\n[bold]{e['symbol']}[/bold]: {e['decision']['rationale']}"
            )
            if e["decision"].get("dissent"):
                console.print(
                    f"[dim]  counter-case: {e['decision']['dissent']}[/dim]"
                )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-agent crypto & forex trading"
    )
    parser.add_argument(
        "command",
        choices=[
            "status", "analyse", "once", "run", "score", "serve",
            "panic", "resume", "trade", "close",
        ],
    )
    parser.add_argument(
        "trade_args", nargs="*",
        help="for 'trade': SIDE SYMBOL NOTIONAL (e.g. trade sell EUR_USD 20); "
             "for 'close': SYMBOL (e.g. close EUR_USD)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--port", type=int, default=8000, help="port for the dashboard (serve)"
    )
    parser.add_argument(
        "--horizon", type=int, default=6,
        help="bars ahead used to grade a decision (score)",
    )
    parser.add_argument(
        "--no-search",
        action="store_true",
        help="skip the web-search context analyst (cheaper, faster)",
    )
    args = parser.parse_args()

    setup_logging(args.verbose)

    if args.command == "panic":
        KILL_SWITCH.write_text("engaged via CLI\n", encoding="utf-8")
        console.print(
            "[bold red]KILL SWITCH ENGAGED[/bold red] - no new orders will be placed."
        )
        console.print(
            "[dim]Open positions are NOT closed. Run 'resume' to clear.[/dim]"
        )
        return 0

    if args.command == "resume":
        if KILL_SWITCH.exists():
            KILL_SWITCH.unlink()
            console.print("[green]Kill switch cleared.[/green]")
        else:
            console.print("[dim]Kill switch was not engaged.[/dim]")
        return 0

    if args.command == "serve":
        import uvicorn

        console.print(
            f"\n[bold]Dashboard:[/bold] http://127.0.0.1:{args.port}\n"
            "[dim]Bound to localhost only - this UI can place orders in live "
            "mode, so do not expose it to a network.[/dim]\n"
        )
        uvicorn.run(
            "web.server:app", host="127.0.0.1", port=args.port, log_level="info"
        )
        return 0

    settings, reason = load_settings()
    banner(settings, reason)

    try:
        if args.command == "status":
            cmd_status(settings)
            return 0

        if args.command == "trade":
            return cmd_trade(settings, args.trade_args)

        if args.command == "close":
            return cmd_close(settings, args.trade_args)

        if args.command == "score":
            cmd_score(args.horizon)
            return 0

        dry_run = args.command == "analyse"
        if dry_run:
            console.print(
                "[dim]analyse: decisions only, no orders of any kind[/dim]\n"
            )

        engine = TradingEngine(
            settings, use_web_search=not args.no_search, dry_run=dry_run
        )

        if args.command == "run":
            engine.run_forever()
        else:
            print_cycle(engine.run_cycle())
        return 0
    finally:
        data_factory.close_all()
        broker_factory.close_all()


if __name__ == "__main__":
    sys.exit(main())
