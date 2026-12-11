---
name: crypto-trading-agents
description: Set up, run and customise Tomortec/CryptoTradingAgents, a multi-agent LLM crypto analysis tool that writes Buy/Sell/Hold research reports for BTC, ETH and other coins. Use for any request to run or change it.
---

# CryptoTradingAgents

Repo: https://github.com/Tomortec/CryptoTradingAgents (Apache-2.0, v0.1.0-preview). It is a fork of TauricResearch/TradingAgents built for crypto, using LangGraph.

**Pipeline:** analysts (market, social, news, fundamentals) → bull/bear researcher debate → research judge → trader plan → risk debate (risky/safe/neutral) → risk judge → final **Buy / Sell / Hold**. The report is saved as PDF or Markdown in `tradingagents/reports/` as `{TICKER}_reports_{Decision}_{YYYYMMDD_HHMM}.{pdf|md}`. Partial output is written live to `logs/reports.log`.

**Always say this:** the output is LLM research for learning, not investment advice. Do not present the decision as a trade recommendation.

## Where to run it
The tool calls Binance, taapi.io, CoinDesk, CoinStats, Blockbeats, alternative.me, Reddit and the LLM API. The Claude cloud sandbox blocks most of these hosts. Run it on the user's own machine instead: use `device_bash` if it is connected, or give the user the commands. You can still clone, read and edit the code in the sandbox.

## Setup
```sh
git clone https://github.com/Tomortec/CryptoTradingAgents.git
cd CryptoTradingAgents          # the README says `cd TradingAgents`, which is wrong
python3.13 -m venv .venv && source .venv/bin/activate   # Windows: py -3.13 -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
cp cli/.env.example cli/.env    # then fill in the keys
```
- **Python must be 3.12 or newer.** The code uses nested quotes inside f-strings, which is a SyntaxError on 3.10/3.11, even though `.python-version` says 3.10.
- `cli/.env` needs **one LLM key**: `DASHSCOPE_API_KEY` (Qwen, the default) or `OPENAI_API_KEY`. Gitee, Anthropic and Google also have code paths but are untested.
- Data keys: `TAAPI_API_KEY` (technical indicators), `COINSTATS_API_KEY` and `COINDESK_API_KEY` (news), and `REDDIT_CLIENT_ID/SECRET/USERNAME/PASSWORD/USER_AGENT` (social). Binance, Blockbeats and alternative.me need no key. If a key is missing, that tool fails, so drop the matching analyst (for example, drop `social` when there are no Reddit keys).
- Email (optional): `cp mailsender/.env.example mailsender/.env`, then set `SMTP_SERVER`, `SMTP_PORT` (465 SSL or 587 TLS), `SENDER_EMAIL`, `RECEIVER_EMAIL` and `EMAIL_PASSWORD` (for Gmail, an app password).
- Never print, commit or echo key values back to the user.

## Config: `tradingagents/default_config.py`
Important defaults to know about:
- `language: "zh"`. **Reports come out in Chinese by default.** Set it to `"en"` for English.
- `llm_provider: "qwen"`, `deep_think_llm: "qwen-plus"`, `quick_think_llm: "qwen-turbo"`, `search_llm`, `backend_url` (DashScope).
- `report_type: "pdf"` or `"md"`, `save_report`, `send_report_to_email`.
- `max_debate_rounds` and `max_risk_discuss_rounds` (default 1). More rounds cost more tokens and add depth.
- `data_dir` points to the author's own Mac path. Crypto runs don't use it.

**Investment preferences:** `cli/investment_preferences` (free text; lines starting with `#` are ignored). The shipped file is written in Chinese and describes an *aggressive futures trader using 25–100x leverage who accepts a 50% loss*. Before any run, ask the user for their real style (spot or futures, holding period, leverage, risk tolerance, current holdings) and rewrite the file. Otherwise every report will be tilted toward high leverage.

## Running
**Interactive CLI:** `python -m cli.main`. It asks for the ticker, date, analysts, research depth, optional external reports (opens an editor), preferences and model.

**Script:** `python -m cli.run` (it hard-codes BTC, today, and the market/social/news analysts; edit `cli/run.py` to change them).

**Preferred: the flag-driven runner `run_cta.py`** (saved next to this SKILL.md). Copy it into the repo root; it changes settings at runtime without touching repo files.

Flags: `--ticker` (BTC), `--date` (today), `--analysts` (market,social,news; also fundamentals), `--lang` en|zh (en), `--report` md|pdf (md), `--provider` qwen|openai, `--deep`, `--quick`, `--rounds` (1), `--external file1.txt ...` (outside research), `--email`.

Example: `python run_cta.py --ticker ETH --analysts market,news --lang en --report md`

Use `--report md` when you need to read or summarise the result afterwards; PDF is for sharing. A run makes dozens of LLM calls and takes several minutes, so use a long timeout.

**OpenAI caveat:** the news-search tools (`get_asset_news_llm` and `get_global_news_llm` in `tradingagents/dataflows/interface.py`) send `extra_body={"enable_search": True}`, a DashScope-only parameter. If OpenAI rejects it, delete that line or switch the search model.

## After a run
1. Find the newest file in `tradingagents/reports/`. The decision is in its filename.
2. Give the user a short summary: the decision, the main drivers from each analyst, the bull and bear arguments, the trader plan (entry, stop, size, leverage if any) and the risk judge's view. Then add the disclaimer.
3. Send the report file to the user. If the run crashed, salvage the finished sections from `logs/reports.log`.

## Scheduled reports
Run the script from cron or Windows Task Scheduler with `--email` to get an hourly or daily emailed report (for example `0 8 * * * cd /path/CryptoTradingAgents && .venv/bin/python run_cta.py --ticker BTC --report pdf --email`). The script's own error handler also emails crashes.

## Customising
- **Prompts:** `tradingagents/i18n/prompts/en.py` and `zh.py`. Edit the language you run in.
- **New data source:** (1) add `dataflows/<name>_utils.py`; (2) wrap it in a function that returns a `str` in `dataflows/interface.py`; (3) export it in `dataflows/__init__.py`; (4) add an `@staticmethod @tool` to `Toolkit` in `agents/utils/agent_utils.py`; (5) register it in `_create_tool_nodes` in `graph/trading_graph.py` and in the right `agents/analysts/<x>_analyst.py`; (6) optionally mention it in the prompts.
- **New LLM provider:** add a branch in `TradingAgentsGraph.__init__` (`graph/trading_graph.py`) and in `agents/utils/memory.py` (embeddings).

## Troubleshooting
- `SyntaxError: f-string: unmatched '['`: the Python version is too old. Use 3.12 or newer.
- Chinese report when English was wanted: set `language` to `en`.
- `ModuleNotFoundError: cli`/`tradingagents`: run from the repo root with `python -m ...`, or use the runner script.
- 401/403 from a data API: that key is missing or wrong. Fix the key or drop that analyst.
- `Unsupported LLM provider`: `llm_provider` must be one of openai, ollama, openrouter, qwen, anthropic, google or gitee.
