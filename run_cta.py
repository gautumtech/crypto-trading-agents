"""Run CryptoTradingAgents without editing repo files. Run from the repo root:
python run_cta.py --ticker ETH --analysts market,news --lang en --report md
"""
import argparse, datetime, sys, os
sys.path.insert(0, os.getcwd())
from dotenv import load_dotenv
load_dotenv("cli/.env")
from tradingagents.default_config import DEFAULT_CONFIG
from cli.models import AnalystType
from cli import run as r

p = argparse.ArgumentParser()
p.add_argument("--ticker", default="BTC")
p.add_argument("--date", default=datetime.date.today().isoformat())
p.add_argument("--analysts", default="market,social,news")
p.add_argument("--lang", choices=["en", "zh"], default="en")
p.add_argument("--report", choices=["pdf", "md"], default="md")
p.add_argument("--provider", choices=["qwen", "openai"])
p.add_argument("--deep"); p.add_argument("--quick")
p.add_argument("--rounds", type=int, default=1)
p.add_argument("--external", nargs="*", default=[], help="text files with outside research")
p.add_argument("--email", action="store_true")
a = p.parse_args()

DEFAULT_CONFIG.update(language=a.lang, report_type=a.report,
                      max_debate_rounds=a.rounds, max_risk_discuss_rounds=a.rounds,
                      send_report_to_email=a.email)
if a.provider == "openai":
    DEFAULT_CONFIG.update(llm_provider="openai", backend_url="https://api.openai.com/v1",
                          search_backend_url="https://api.openai.com/v1",
                          api_key_env_name="OPENAI_API_KEY",
                          deep_think_llm=a.deep or "gpt-4.1", quick_think_llm=a.quick or "gpt-4.1-mini",
                          search_llm="gpt-4o-mini-search-preview")
elif a.provider == "qwen":
    DEFAULT_CONFIG.update(llm_provider="qwen")
if a.deep: DEFAULT_CONFIG["deep_think_llm"] = a.deep
if a.quick: DEFAULT_CONFIG["quick_think_llm"] = a.quick

externals = [open(f, encoding="utf-8").read() for f in a.external]
r.run_analysis(
    ticker=a.ticker.upper(), analysis_date=a.date,
    analysts=[AnalystType(x.strip()) for x in a.analysts.split(",")],
    investment_preferences=r.get_investment_preferences(),
    external_reports=externals,
)
if a.email:
    from mailsender import send
    send()
