# Crypto-Trading-Agents

[![CI](https://github.com/gautumtech/crypto-trading-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/gautumtech/crypto-trading-agents/actions/workflows/ci.yml)

A multi-agent trading system for **crypto and forex**. Four Claude agents analyse
each instrument and argue to a decision; a deterministic risk layer then decides
whether that decision is allowed to reach a broker.

Supports paper trading and live trading on real accounts.

**▶ Live strategy demo:** https://crypto-trading-demo.vercel.app — an interactive,
self-contained walkthrough of the entry gate (long & short). The full engine
(MetaTrader 5, live data, paper state) runs locally; only the static demo in
[`public/`](public/) is deployed to Vercel.

---

## How a decision is made

```
market data ──► indicators ──┐
                             ├──► Technical Analyst ─┐
                             │                       ├──► Risk Manager ──► Head Trader
            news / macro ────┴──► Context Analyst ───┘                          │
                                                                                ▼
                                                                    ╔═══════════════════╗
                                                                    ║  RISK GUARD       ║  ← plain Python,
                                                                    ║  (hard limits)    ║     no LLM
                                                                    ╚═══════════════════╝
                                                                                │
                                                                        broker (paper / live)
```

| Agent | Role |
|---|---|
| **Technical Analyst** | Reads indicator values only. Forbidden from storytelling. |
| **Context Analyst** | Searches recent news, reads the Fear & Greed index, flags event risk. |
| **Bull / Bear Researchers** | Argue opposite sides. The bear rebuts the bull rather than monologuing. |
| **Debate Judge** | Rules which case the evidence supported — "balanced" is common. |
| **Risk Manager** | Starts from "reject" and makes the trade earn approval. |
| **Head Trader** | Final call. Bound by the risk manager; reads its own scored track record; must state the counter-case. |

The agents produce a *recommendation*. The **risk guard**
([src/risk/guard.py](src/risk/guard.py)) decides what actually happens, in plain
Python with no model in the loop — so the limits are auditable and unit-tested.
A confident, unanimous "buy" still gets blocked if it breaches a limit.

---

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env     # then edit .env
```

Minimum to run: **one** LLM key in `.env` — either `OPENAI_API_KEY` or
`ANTHROPIC_API_KEY`, matching `provider:` in [config.yaml](config.yaml). Crypto
market data needs no credentials. Forex needs either an OANDA token or a local
MetaTrader 5 terminal — see [Venues](#venues).

### Choosing a provider

| provider | model example | key |
|---|---|---|
| `openai` | `gpt-5.1` | `OPENAI_API_KEY` |
| `anthropic` | `claude-opus-5-5` | `ANTHROPIC_API_KEY` |

Set it in `config.yaml`, or override with `LLM_PROVIDER` in `.env`. A model that
belongs to the other provider (a `claude-*` id under `openai`) is caught at
startup and replaced with that provider's default rather than failing mid-cycle.

Only [src/agents/base.py](src/agents/base.py) knows a vendor SDK exists. Every
agent talks to the model through three calls — structured, text, and text with
web search — so adding a provider means one new backend class and nothing else.

```bash
python main.py status                 # config, prices, account state
python main.py analyse                # full committee, decisions only, no orders
python main.py once                   # one cycle, orders allowed
python main.py run                    # continuous
python main.py score                  # grade past decisions against real prices
python main.py serve                  # web dashboard on http://127.0.0.1:8000
python main.py panic                  # engage kill switch
python main.py resume                 # clear it
```

`--no-search` skips the web-search analyst (cheaper and faster).
`-v` enables debug logging including per-agent token usage.

Edit [config.yaml](config.yaml) to change the watchlist, timeframes, interval and
risk limits. Edit [preferences.md](preferences.md) to tell the agents how you
actually trade — every agent reads it.

---

## Dashboard

```bash
python main.py serve            # then open http://127.0.0.1:8000
```

Live prices, equity and open positions, a realised-P&L line, the decision log
with each agent's stance, and the scored track record. Buttons run an analysis,
run a real cycle, score history, and throw the kill switch.

It binds to **localhost only** and is not authenticated: in live mode this UI can
place real orders, so never expose it to a network or put it behind a tunnel.
"Run cycle (orders)" asks for confirmation; the API defaults to dry-run so a
stray request cannot trade.

---

## Measuring whether any of this works

```bash
python main.py score --horizon 6
```

Replays the JSONL journal, looks up what price did `horizon` bars after each
decision, and reports hit rate, average directional return, and — the important
one — **whether high-confidence calls actually beat low-confidence ones**. If the
top bucket does not beat the others, the committee's confidence is not
calibrated and should not be trusted for sizing.

It also reports whether the risk guard's blocks saved or cost money, so the
limits can be tuned on evidence rather than nerves.

Scoring costs **no LLM calls** — it replays data you already have. With
`enable_reflection: true` the head trader reads this record before deciding.

---

## Trading modes

Live trading requires **two** independent opt-ins. Setting one alone silently
stays in paper mode — a stray environment variable can never start spending real
money.

```bash
TRADING_MODE=live
LIVE_TRADING_CONFIRM=I_UNDERSTAND_THE_RISK
```

The startup banner always states which mode is active and why.

| | Paper | Live |
|---|---|---|
| Market data | Production (real prices) | Production |
| Orders | Simulated, with fees + slippage | Real, on your account |
| Portfolio | `state/paper_portfolio.json` | Your broker account |
| Venues | One unified simulated account | Separate per market |

**Recommended path to live:** `analyse` for a few days → `run` in paper → live on
an exchange **testnet** (`CRYPTO_SANDBOX=true`), an OANDA **practice** account
or an MT5 **demo** account → only then a funded account, starting well below
your intended size.

An MT5 demo account is still reached through the live code path, so running it
needs `TRADING_MODE=live`. The broker logs `mt5:demo:...` and labels fills
`DEMO FILL`; a real-money account logs `mt5:real:...`, warns at startup, and
marks every fill `[REAL FUNDS]`.

### Venues

- **Crypto** — any [ccxt](https://github.com/ccxt/ccxt) exchange. Set
  `CRYPTO_EXCHANGE` to `binance`, `bybit`, `kraken`, `okx`, …
- **Forex** — two interchangeable backends, chosen by `forex_backend` in
  `config.yaml` (or `FOREX_BACKEND` in `.env`):

| `forex_backend` | How it connects | Credentials | Platform |
|---|---|---|---|
| `oanda` | OANDA v20 REST | `OANDA_API_TOKEN`, `OANDA_ACCOUNT_ID`, `OANDA_ENVIRONMENT` | any |
| `mt5` | IPC to a MetaTrader 5 terminal on this machine | **none**, if the terminal is open and logged in | Windows only |

  Write instruments OANDA-style (`EUR_USD`, `GBP_JPY`, `XAU_USD`) whichever
  backend you use; the MT5 adapter maps them onto whatever the broker calls
  them (`EURUSD`, `EURUSD.a`, `EURUSDm`). Timeframes accept OANDA
  (`H1`, `M15`, `D`), MT5 (`H1`, `M15`, `D1`) and ccxt (`1h`, `15m`, `1d`)
  spellings.

#### MetaTrader 5 setup

1. Install any broker's MT5 terminal and open a **demo** account inside it —
   free, instant, no deposit, no API key.
2. In the terminal: *Tools → Options → Expert Advisors → Allow algorithmic
   trading*.
3. `pip install MetaTrader5` (already in `requirements.txt`, Windows only).
4. Leave the terminal running. `python main.py status` should show a price.

Optional, for an unattended run that logs itself in:

```
MT5_LOGIN=5001234
MT5_PASSWORD=...
MT5_SERVER=MetaQuotes-Demo
MT5_TERMINAL_PATH=C:\Program Files\MetaTrader 5\terminal64.exe
```

**Minimum lot size matters.** MT5 trades in lots, and the smallest a broker
will take is usually 0.01 lots — about 1,000 units, or roughly $1,000 of
notional. A 2% `max_position_pct` therefore cannot be expressed until the
account holds about $50,000. Below that the broker adapter **refuses the
order and tells you the notional it would have needed**; it never rounds up
to the minimum, because that would place a position several times larger than
the risk manager approved. Use a cent/micro account, more demo equity, or
raise `max_position_pct` deliberately.

`CRYPTO_SANDBOX` controls **where orders go**, not where prices come from.
Market data is always read from production, because testnet order books are thin
and their prices drift far from the real market.

---

## Strategy gate

A deterministic rule runs **before** any model is called. No setup, no
deliberation — so quiet cycles cost nothing, which makes this the single
biggest saving on API credit.

```
indicators → STRATEGY RULE ──no signal──▶ journalled, no model called
                  │ fires
                  ▼
            LLM committee (can still veto)
                  │
            risk guard (can still block)
                  ▼
                ORDER
```

A rule can never place a trade by itself. It only decides whether there is
anything worth asking about.

Configured in `config.yaml`:

```yaml
strategy:
  enabled: true
  rule: trend_following
  params:
    adx_min: 20        # below this the market is chopping, not trending
    rsi_max: 70        # do not buy an already-stretched move
    rsi_min: 30
    require_ema200: true
    require_macd: true
```

`trend_following` fires **long** when EMA20 > EMA50 > EMA200, ADX is above the
floor, RSI still has room, and MACD momentum agrees — and **short** on the
mirror. Everything else is refused, with the failing condition recorded:

```
BTC/USDT  no setup   ✕ ADX 10.8 >= 20
ETH/USDT  no setup   ✕ ADX 13.7 >= 20
EUR_USD   FIRE SHORT
```

Set `enabled: false` to restore the previous behaviour, where every instrument
goes to the committee.

### Adding your own rule

Write a function in [src/strategy.py](src/strategy.py) taking
`(snapshot, params)` and returning a `Signal`, then register it in `RULES`.
The name becomes selectable as `rule:` in config. The 21 indicator keys
available in `snapshot` are listed in [src/indicators.py](src/indicators.py).

A missing indicator must never fire a trade — absent evidence is not a setup.
`_check(label, None)` handles that case.

---

## Risk controls

Configured in `config.yaml` under `risk:`, enforced in code after the agents speak:

| Control | Default | Behaviour |
|---|---|---|
| `max_position_pct` | 2% | Hard cap per position, regardless of what the model asks for |
| `max_total_exposure_pct` | 20% | New trades are trimmed to the remaining headroom |
| `max_open_positions` | 3 | Blocks new symbols beyond this |
| `max_daily_loss_pct` | 3% | Halts all trading for the rest of the UTC day |
| `min_confidence` | 0.65 | Below this, no trade |
| `stop_loss_atr_mult` | 2.0 × ATR | Stop distance handed to the trader |
| `take_profit_atr_mult` | 3.0 × ATR | Target distance |

Also enforced unconditionally:

- **No stacking** — one position per symbol. No pyramiding, no averaging down.
- **Dust filter** — orders below $10 notional are rejected.
- **Kill switch** — `python main.py panic` (or `touch KILL_SWITCH`) blocks every
  new order immediately. It does **not** close open positions.

Every cycle appends a full JSON record — agent views, guard reasoning, order
result — to `logs/decisions-YYYY-MM-DD.jsonl`. That is your audit trail when a
trade goes wrong, and your dataset for tuning the prompts.

---

## Tests

```bash
python -m pytest tests/ -q      # 52 tests
```

Covers indicator correctness, every risk-guard limit, paper broker accounting and
stop/target handling, and full engine orchestration with a stubbed model — no
API key or network needed.

---

## Known limitations

Read these before funding an account.

- **Stops are checked once per cycle, on the last price.** A move that pierces
  your stop and recovers inside the interval is missed in paper mode. Live
  crypto rests a stop order on the venue, and both OANDA and MT5 attach the
  stop to the entry order itself, so live positions are better protected than
  paper ones.
- **Venue stops can be rejected.** On spot crypto, if the reduce-only stop fails,
  the position is live and unprotected. This is logged as an error and reported
  in the order result — do not ignore it.
- **Exits are stop/target only.** The committee opens positions; it never decides
  to close one early. A position exits when a level is hit or you close it
  manually.
- **Shorting** works on derivatives and forex. On crypto *spot* a "sell" without
  an existing position will be rejected by the venue.
- **Live equity detection** looks for a USD-like balance (`USDT`, `USD`, `USDC`,
  `BUSD`). Accounts denominated otherwise need `get_equity()` adjusted.
- **The daily loss tracker resets on restart**, since the starting equity is held
  in memory.
- **Backtesting is not implemented.** Decisions are made on live data only. The
  scorer grades decisions *forward* from when they were made, which avoids the
  lookahead trap: the Context Analyst uses web search, so replaying it against a
  historical date would let it read news from after that date and make any
  backtest look brilliant and be worthless.
- **Reflection needs history.** Below 5 scored calls per symbol it stays silent
  rather than drawing conclusions from three data points.
- **Fear & Greed is crypto-only** and is a crowd gauge, not a signal.
- **The debate costs real money.** Three extra model calls per instrument per
  cycle. Set `enable_debate: false` to halve the per-cycle cost.

---

## Disclaimer

This software places real financial orders when configured to do so. Markets can
move faster than any stop. LLM agents can be confidently wrong, and past
behaviour of a strategy does not predict future results. You are responsible for
every order this system places on your behalf, and for any tax or regulatory
obligations that follow. Start in paper mode, go live small, and never risk money
you cannot afford to lose.
