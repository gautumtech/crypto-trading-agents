"""Decision scoring and the reflection lesson built from it."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.analysis import reflection
from src.analysis.scorer import (
    ScoreReport,
    ScoredDecision,
    _classify,
    load_journal,
    score_entry,
    timeframe_minutes,
)
from src.datafeed import factory as data_factory
from src.datafeed.base import MarketDataProvider


class StubProvider(MarketDataProvider):
    """Returns a flat series at `future_price` so forward return is exact."""

    market = "crypto"

    def __init__(self, future_price: float, bars: int = 10):
        self.future_price = future_price
        self.bars = bars

    def fetch_ohlcv(self, symbol, timeframe, limit):
        raise NotImplementedError

    def fetch_price(self, symbol):
        return self.future_price

    def fetch_ohlcv_since(self, symbol, timeframe, since_ms, limit=100):
        return pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01", periods=self.bars, freq="h", tz="UTC"
                ),
                "open": [self.future_price] * self.bars,
                "high": [self.future_price] * self.bars,
                "low": [self.future_price] * self.bars,
                "close": [self.future_price] * self.bars,
                "volume": [1.0] * self.bars,
            }
        )


def make_entry(action="buy", price=100.0, confidence=0.8, approved=True,
               filled=True, hours_ago=48, symbol="BTC/USDT"):
    ts = (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat()
    return {
        "ts": ts,
        "symbol": symbol,
        "market": "crypto",
        "timeframe": "1h",
        "price": price,
        "technical": {"stance": "bullish"},
        "context": {"stance": "neutral"},
        "risk": {"verdict": "approve"},
        "decision": {"action": action, "confidence": confidence},
        "guard": {"approved": approved, "reasons": []},
        "order": {"ok": filled} if filled else None,
    }


@pytest.fixture
def stub(request):
    """Install a stub provider returning the requested future price."""
    price = getattr(request, "param", 110.0)
    data_factory._cache["crypto"] = StubProvider(price)
    yield
    data_factory._cache.clear()


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #

def test_classify_buy_into_a_rally_is_a_win():
    assert _classify("buy", 2.0) == "win"


def test_classify_buy_into_a_drop_is_a_loss():
    assert _classify("buy", -2.0) == "loss"


def test_classify_sell_into_a_drop_is_a_win():
    assert _classify("sell", -2.0) == "win"


def test_classify_sell_into_a_rally_is_a_loss():
    assert _classify("sell", 2.0) == "loss"


def test_tiny_move_is_flat_not_a_win():
    assert _classify("buy", 0.05) == "flat"
    assert _classify("sell", -0.05) == "flat"


def test_hold_is_always_flat():
    assert _classify("hold", 5.0) == "flat"


def test_timeframe_minutes_known_and_unknown():
    assert timeframe_minutes("1h") == 60
    assert timeframe_minutes("H1") == 60
    with pytest.raises(ValueError):
        timeframe_minutes("banana")


# --------------------------------------------------------------------------- #
# Scoring one entry
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("stub", [110.0], indirect=True)
def test_buy_that_rallied_scores_a_win(stub):
    scored = score_entry(make_entry("buy", price=100.0), horizon=6)
    assert scored is not None
    assert scored.outcome == "win"
    assert scored.forward_return_pct == pytest.approx(10.0)
    assert scored.directional_return_pct == pytest.approx(10.0)


@pytest.mark.parametrize("stub", [90.0], indirect=True)
def test_buy_that_fell_scores_a_loss(stub):
    scored = score_entry(make_entry("buy", price=100.0), horizon=6)
    assert scored.outcome == "loss"
    assert scored.directional_return_pct == pytest.approx(-10.0)


@pytest.mark.parametrize("stub", [90.0], indirect=True)
def test_sell_that_fell_scores_a_win_with_positive_directional_return(stub):
    scored = score_entry(make_entry("sell", price=100.0), horizon=6)
    assert scored.outcome == "win"
    # Price fell 10%; a short gains 10%.
    assert scored.directional_return_pct == pytest.approx(10.0)


@pytest.mark.parametrize("stub", [110.0], indirect=True)
def test_recent_decision_is_not_scoreable_yet(stub):
    # Only 1 hour old, horizon is 6 bars of 1h.
    assert score_entry(make_entry(hours_ago=1), horizon=6) is None


def test_error_entry_is_skipped():
    assert score_entry({"ts": "2024-01-01T00:00:00+00:00", "symbol": "X",
                        "error": "boom"}) is None


def test_entry_without_price_is_skipped():
    entry = make_entry()
    entry["price"] = None
    assert score_entry(entry) is None


# --------------------------------------------------------------------------- #
# Aggregate report
# --------------------------------------------------------------------------- #

def scored(action="buy", outcome="win", ret=1.0, conf=0.8, approved=True,
           symbol="BTC/USDT"):
    return ScoredDecision(
        ts="2024-01-01T00:00:00+00:00", symbol=symbol, market="crypto",
        timeframe="1h", action=action, confidence=conf, approved=approved,
        traded=approved, decision_price=100.0, future_price=100 + ret,
        forward_return_pct=ret if action == "buy" else -ret,
        outcome=outcome, technical_stance="bullish", context_stance="neutral",
        risk_verdict="approve",
    )


def test_hit_rate_ignores_flat_outcomes():
    report = ScoreReport(scored=[
        scored(outcome="win"), scored(outcome="loss"), scored(outcome="flat"),
    ])
    # 1 win out of 2 non-flat calls.
    assert report.hit_rate() == pytest.approx(0.5)


def test_holds_are_excluded_from_actionable():
    report = ScoreReport(scored=[scored(), scored(action="hold")])
    assert len(report.actionable) == 1


def test_guard_impact_says_blocking_helped_on_losers():
    report = ScoreReport(scored=[
        scored(outcome="loss", ret=-3.0, approved=False),
        scored(outcome="loss", ret=-2.0, approved=False),
    ])
    assert "blocking helped" in report.guard_impact()["blocked"]["verdict"]


def test_guard_impact_says_blocking_cost_money_on_winners():
    report = ScoreReport(scored=[
        scored(outcome="win", ret=3.0, approved=False),
        scored(outcome="win", ret=2.0, approved=False),
    ])
    assert "cost money" in report.guard_impact()["blocked"]["verdict"]


def test_confidence_buckets_partition_calls():
    report = ScoreReport(scored=[
        scored(conf=0.50), scored(conf=0.70), scored(conf=0.80), scored(conf=0.95),
    ])
    buckets = report.by_confidence()
    assert buckets["0.00-0.65"]["n"] == 1
    assert buckets["0.65-0.75"]["n"] == 1
    assert buckets["0.75-0.85"]["n"] == 1
    assert buckets["0.85-1.00"]["n"] == 1


def test_report_as_dict_is_json_serialisable():
    report = ScoreReport(scored=[scored(), scored(outcome="loss", ret=-1.0)])
    json.dumps(report.as_dict())  # must not raise


# --------------------------------------------------------------------------- #
# Journal reading
# --------------------------------------------------------------------------- #

def test_load_journal_skips_malformed_lines(tmp_path):
    path = tmp_path / "decisions-2024-01-01.jsonl"
    path.write_text(
        json.dumps({"symbol": "A"}) + "\n"
        + "{ not json\n"
        + "\n"
        + json.dumps({"symbol": "B"}) + "\n",
        encoding="utf-8",
    )
    entries = load_journal(tmp_path)
    assert [e["symbol"] for e in entries] == ["A", "B"]


# --------------------------------------------------------------------------- #
# Reflection
# --------------------------------------------------------------------------- #

def test_no_lesson_below_the_minimum_sample():
    report = ScoreReport(scored=[scored() for _ in range(3)])
    assert reflection.build_lesson("BTC/USDT", report) == ""


def test_lesson_reports_hit_rate_once_there_is_a_sample():
    report = ScoreReport(scored=[scored(outcome="win") for _ in range(6)])
    lesson = reflection.build_lesson("BTC/USDT", report)
    assert "BTC/USDT" in lesson
    assert "100%" in lesson


def test_lesson_warns_when_track_record_is_poor():
    report = ScoreReport(scored=[
        scored(outcome="loss", ret=-1.0) for _ in range(6)
    ])
    lesson = reflection.build_lesson("BTC/USDT", report)
    assert "worse than a coin flip" in lesson


def test_lesson_is_token_bounded():
    report = ScoreReport(scored=[scored() for _ in range(200)])
    lesson = reflection.build_lesson("BTC/USDT", report)
    # Only MAX_EXAMPLES recent calls are listed, not all 200.
    assert lesson.count("-> ") <= reflection.MAX_EXAMPLES


def test_disabled_store_returns_no_lesson():
    store = reflection.ReflectionStore(enabled=False)
    store.refresh()
    assert store.lesson_for("BTC/USDT") == ""


# --------------------------------------------------------------------------- #
# Regression: an empty bucket must not inherit the overall statistics
# --------------------------------------------------------------------------- #

def test_empty_bucket_reports_none_not_the_overall_average():
    """`subset or self.actionable` used to fall back on an empty list, so a
    bucket with no calls displayed the overall hit rate and return."""
    report = ScoreReport(scored=[scored(conf=0.80, outcome="loss", ret=-5.0)])

    buckets = report.by_confidence()
    assert buckets["0.75-0.85"]["n"] == 1
    assert buckets["0.75-0.85"]["hit_rate"] == 0.0

    for empty in ("0.00-0.65", "0.65-0.75", "0.85-1.00"):
        assert buckets[empty]["n"] == 0
        assert buckets[empty]["hit_rate"] is None, empty
        assert buckets[empty]["avg_return_pct"] is None, empty


def test_action_with_no_calls_reports_none():
    report = ScoreReport(scored=[scored(action="sell", outcome="win", ret=2.0)])
    by_action = report.by_action()
    assert by_action["sell"]["n"] == 1
    assert by_action["buy"]["n"] == 0
    assert by_action["buy"]["hit_rate"] is None
    assert by_action["buy"]["avg_return_pct"] is None


def test_explicit_empty_subset_is_distinct_from_default():
    report = ScoreReport(scored=[scored(outcome="win", ret=1.0)])
    assert report.hit_rate() == 1.0        # default: whole actionable set
    assert report.hit_rate([]) is None     # explicit empty subset
    assert report.avg_return([]) is None
