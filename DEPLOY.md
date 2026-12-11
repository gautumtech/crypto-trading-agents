# Deploying the dashboard

The **static strategy demo** is on Vercel (see the README badge). This guide is
for the **full dashboard + engine**, which needs a stateful Python host — not
Vercel. The easiest is **Render** (free tier, deploys straight from GitHub).

> ⚠️ **Read first.** This dashboard can toggle the kill switch and run trading
> cycles. Never expose it without a password, and keep it in **paper mode**.
> Forex via MetaTrader 5 **cannot run on a Linux host** (it is Windows-only and
> needs a running terminal) — use OANDA for forex, or a crypto-only watchlist.

## Deploy to Render (recommended)

1. Go to <https://dashboard.render.com> and sign in with GitHub.
2. **New +  → Blueprint**, pick the `gautumtech/crypto-trading-agents` repo.
   Render reads [`render.yaml`](render.yaml) and proposes the service.
3. Set the secret env vars it asks for (the ones marked *sync: false*):
   - `DASHBOARD_PASSWORD` — **set a strong password.** This is your login
     (username `admin`). Without it the dashboard is open to anyone.
   - `ANTHROPIC_API_KEY` — only needed to *run a cycle*; viewing the dashboard
     works without it.
   - `OANDA_ACCOUNT_ID` / `OANDA_API_TOKEN` — only if you want forex via OANDA.
4. **Apply** / **Create**. First build takes a few minutes (pandas/ccxt).
5. Open the URL, log in with `admin` + your password.

### What works on a cloud host
- The dashboard UI, the strategy demo, decisions/sizing, and **paper trading**.
- **Crypto data** — if your exchange isn't geo-blocked. Binance blocks many
  cloud IPs; the blueprint defaults to `CRYPTO_EXCHANGE=kraken`.
- **Forex** — only via `FOREX_BACKEND=oanda` with OANDA credentials. MT5 cannot
  run here.

### Caveats
- **Free tier has no persistent disk** and sleeps when idle, so paper state and
  journals reset on restart/redeploy. For durable state, use a paid plan with a
  Render Disk mounted at the project's `state/` and `logs/` paths.
- Keep `TRADING_MODE=paper` and `LIVE_TRADING_CONFIRM=""`. Live trading from a
  public server is strongly discouraged.

## Other hosts

Any host that runs a long-lived process works. The start command is the same:

```
uvicorn web.server:app --host 0.0.0.0 --port $PORT
```

- **Railway:** `railway init` → `railway up`; set the same env vars. Add a
  volume for `state/` if you want persistence.
- **Fly.io:** `fly launch` (it generates a `fly.toml`); set secrets with
  `fly secrets set DASHBOARD_PASSWORD=... ANTHROPIC_API_KEY=...`; add a volume.
- **A VPS / your own machine:** run the command above behind a reverse proxy
  with TLS. This is the only way to use **MT5 forex** — on a **Windows** host
  with the MetaTrader 5 terminal running and logged in.

## Running MT5 forex for real

MT5 needs Windows + a running terminal, so the full forex engine only runs on a
Windows machine (your PC, or a Windows VPS/VM). There, set `FOREX_BACKEND=mt5`
and the `MT5_*` vars in `.env`, and run `python main.py serve` locally — exactly
as you do now.
