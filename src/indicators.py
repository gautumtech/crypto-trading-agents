"""Technical indicators computed with plain pandas/numpy.

Every function takes an OHLCV DataFrame with columns
['timestamp', 'open', 'high', 'low', 'close', 'volume'] and returns either a
Series or a float. No third-party TA library, so behaviour is explicit and
testable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # All-gain window -> RSI 100; all-loss window -> RSI 0.
    out = out.where(avg_loss != 0.0, 100.0)
    return out.where(avg_gain != 0.0, 0.0).where(~(avg_gain.isna() | avg_loss.isna()))


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return pd.DataFrame(
        {
            "macd": macd_line,
            "signal": signal_line,
            "histogram": macd_line - signal_line,
        }
    )


def bollinger(close: pd.Series, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    mid = sma(close, period)
    dev = close.rolling(window=period, min_periods=period).std(ddof=0)
    return pd.DataFrame(
        {"upper": mid + std * dev, "middle": mid, "lower": mid - std * dev}
    )


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range - the volatility unit used for position sizing."""
    return true_range(df).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Trend strength. >25 is conventionally a trending market."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)

    atr_ = true_range(df).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean() / atr_
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean() / atr_

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def _f(value) -> float | None:
    """Coerce to a JSON-safe float, mapping NaN/inf to None."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(out) else round(out, 8)


def snapshot(df: pd.DataFrame) -> dict:
    """Condense an OHLCV frame into the indicator dict handed to the agents.

    Returns only the latest value of each indicator plus a little recent
    context, so the prompt stays small and cacheable.
    """
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"OHLCV frame is missing columns: {missing}")
    if len(df) < 30:
        raise ValueError(f"need at least 30 candles, got {len(df)}")

    close = df["close"]
    macd_df = macd(close)
    bb = bollinger(close)
    atr_series = atr(df)
    last_close = float(close.iloc[-1])
    atr_now = _f(atr_series.iloc[-1])

    def pct_change(periods: int) -> float | None:
        if len(close) <= periods:
            return None
        return _f((last_close / float(close.iloc[-1 - periods]) - 1.0) * 100.0)

    bb_upper, bb_lower = _f(bb["upper"].iloc[-1]), _f(bb["lower"].iloc[-1])
    bb_pos = None
    if bb_upper is not None and bb_lower is not None and bb_upper > bb_lower:
        bb_pos = _f((last_close - bb_lower) / (bb_upper - bb_lower))

    vol_avg = _f(df["volume"].rolling(20, min_periods=20).mean().iloc[-1])
    vol_now = _f(df["volume"].iloc[-1])

    return {
        "close": _f(last_close),
        "atr_14": atr_now,
        "atr_pct_of_price": _f(atr_now / last_close * 100) if atr_now else None,
        "rsi_14": _f(rsi(close).iloc[-1]),
        "adx_14": _f(adx(df).iloc[-1]),
        "ema_20": _f(ema(close, 20).iloc[-1]),
        "ema_50": _f(ema(close, 50).iloc[-1]),
        "ema_200": _f(ema(close, 200).iloc[-1]) if len(close) >= 200 else None,
        "macd": _f(macd_df["macd"].iloc[-1]),
        "macd_signal": _f(macd_df["signal"].iloc[-1]),
        "macd_histogram": _f(macd_df["histogram"].iloc[-1]),
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
        "bb_position": bb_pos,  # 0 = lower band, 1 = upper band
        "volume": vol_now,
        "volume_vs_20d_avg": _f(vol_now / vol_avg) if vol_avg else None,
        "pct_change_1": pct_change(1),
        "pct_change_6": pct_change(6),
        "pct_change_24": pct_change(24),
        "recent_high_50": _f(df["high"].tail(50).max()),
        "recent_low_50": _f(df["low"].tail(50).min()),
        "candles_analysed": int(len(df)),
    }
