"""Indicator correctness checks against hand-verifiable cases."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import indicators


def make_df(closes: list[float]) -> pd.DataFrame:
    """Build an OHLCV frame from a close series with small synthetic ranges."""
    n = len(closes)
    close = pd.Series(closes, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": pd.Series(np.full(n, 1000.0)),
        }
    )


def test_rsi_all_gains_is_100():
    df = make_df([100 + i for i in range(40)])
    assert indicators.rsi(df["close"]).iloc[-1] == pytest.approx(100.0)


def test_rsi_all_losses_is_0():
    df = make_df([200 - i for i in range(40)])
    assert indicators.rsi(df["close"]).iloc[-1] == pytest.approx(0.0)


def test_rsi_stays_in_range_on_noisy_data():
    rng = np.random.default_rng(42)
    closes = list(100 + np.cumsum(rng.normal(0, 1, 300)))
    series = indicators.rsi(make_df(closes)["close"]).dropna()
    assert series.between(0, 100).all()


def test_ema_converges_to_constant_series():
    df = make_df([50.0] * 60)
    assert indicators.ema(df["close"], 20).iloc[-1] == pytest.approx(50.0)


def test_macd_histogram_is_macd_minus_signal():
    rng = np.random.default_rng(7)
    closes = list(100 + np.cumsum(rng.normal(0, 2, 200)))
    out = indicators.macd(make_df(closes)["close"]).dropna()
    assert np.allclose(out["histogram"], out["macd"] - out["signal"])


def test_atr_is_positive_and_scales_with_range():
    df = make_df([100.0] * 60)
    atr = indicators.atr(df).iloc[-1]
    # Constant closes still have a 2% high-low band, so ATR ~= 2.
    assert atr == pytest.approx(2.0, rel=0.05)


def test_bollinger_bands_are_ordered():
    rng = np.random.default_rng(3)
    closes = list(100 + np.cumsum(rng.normal(0, 1, 100)))
    bb = indicators.bollinger(make_df(closes)["close"]).dropna()
    assert (bb["upper"] >= bb["middle"]).all()
    assert (bb["middle"] >= bb["lower"]).all()


def test_snapshot_is_json_safe_and_complete():
    rng = np.random.default_rng(11)
    closes = list(100 + np.cumsum(rng.normal(0, 1, 250)))
    snap = indicators.snapshot(make_df(closes))

    assert snap["candles_analysed"] == 250
    assert snap["rsi_14"] is not None
    assert snap["atr_14"] > 0
    assert 0 <= snap["bb_position"] <= 1.5
    # No NaN or inf may reach the prompt.
    for key, value in snap.items():
        assert value is None or isinstance(value, (int, float)), key
        if isinstance(value, float):
            assert np.isfinite(value), key


def test_snapshot_rejects_short_history():
    with pytest.raises(ValueError, match="at least 30 candles"):
        indicators.snapshot(make_df([100.0] * 10))


def test_snapshot_rejects_missing_columns():
    df = make_df([100.0] * 50).drop(columns=["volume"])
    with pytest.raises(ValueError, match="missing columns"):
        indicators.snapshot(df)
