"""Pure deterministic technical indicators and 1h market regime classification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np

from src.models import Candle, IndicatorsSnapshot, MarketRegime, StrategyParams

NumericSeries: TypeAlias = Sequence[float] | np.ndarray
CandleOrSeries: TypeAlias = Sequence[Candle] | NumericSeries
HLCInput: TypeAlias = Sequence[Candle] | tuple[NumericSeries, NumericSeries, NumericSeries]


def _validate_period(period: int, name: str = "period") -> None:
    if period < 1:
        raise ValueError(f"{name} must be >= 1, got {period}")


def _extract_closes(data: CandleOrSeries) -> np.ndarray:
    if len(data) == 0:
        return np.empty(0, dtype=np.float64)
    first = data[0]
    if isinstance(first, Candle):
        return np.array([c.close for c in data], dtype=np.float64)  # type: ignore[union-attr]
    return np.asarray(data, dtype=np.float64)


def _extract_volumes(data: CandleOrSeries) -> np.ndarray:
    if len(data) == 0:
        return np.empty(0, dtype=np.float64)
    first = data[0]
    if isinstance(first, Candle):
        return np.array([c.volume for c in data], dtype=np.float64)  # type: ignore[union-attr]
    return np.asarray(data, dtype=np.float64)


def _extract_hlc(candles: HLCInput) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(candles, tuple) and len(candles) == 3:
        high = np.asarray(candles[0], dtype=np.float64)
        low = np.asarray(candles[1], dtype=np.float64)
        close = np.asarray(candles[2], dtype=np.float64)
        if not (len(high) == len(low) == len(close)):
            raise ValueError("high, low, and close arrays must have equal length")
        return high, low, close

    candle_seq = candles  # type: ignore[assignment]
    if len(candle_seq) == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    high = np.array([c.high for c in candle_seq], dtype=np.float64)  # type: ignore[union-attr]
    low = np.array([c.low for c in candle_seq], dtype=np.float64)  # type: ignore[union-attr]
    close = np.array([c.close for c in candle_seq], dtype=np.float64)  # type: ignore[union-attr]
    return high, low, close


def compute_ema(data: CandleOrSeries, period: int = 20) -> np.ndarray:
    """Compute Exponential Moving Average (SMA-seeded) over close prices or a 1D series."""
    _validate_period(period, "ema period")
    values = _extract_closes(data)
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out

    out[period - 1] = float(np.mean(values[:period]))
    alpha = 2.0 / (period + 1.0)
    one_minus_alpha = 1.0 - alpha
    for i in range(period, n):
        out[i] = alpha * values[i] + one_minus_alpha * out[i - 1]
    return out


def compute_atr(candles: HLCInput, period: int = 14) -> np.ndarray:
    """Compute Average True Range using Wilder's RMA smoothing."""
    _validate_period(period, "atr period")
    high, low, close = _extract_hlc(candles)
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out

    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    if n > 1:
        hl = high[1:] - low[1:]
        hc = np.abs(high[1:] - close[:-1])
        lc = np.abs(low[1:] - close[:-1])
        tr[1:] = np.maximum(hl, np.maximum(hc, lc))

    out[period - 1] = float(np.mean(tr[:period]))
    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_gain == 0.0 and avg_loss == 0.0:
        return 50.0
    if avg_loss == 0.0:
        return 100.0
    if avg_gain == 0.0:
        return 0.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_rsi(data: CandleOrSeries, period: int = 14) -> np.ndarray:
    """Compute Wilder's Relative Strength Index (RSI)."""
    _validate_period(period, "rsi period")
    close = _extract_closes(data)
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period + 1:
        return out

    delta = np.diff(close)
    gains = np.where(delta > 0.0, delta, 0.0)
    losses = np.where(delta < 0.0, -delta, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    out[period] = _rsi_value(avg_gain, avg_loss)

    for i in range(period, n - 1):
        avg_gain = (avg_gain * (period - 1) + float(gains[i])) / period
        avg_loss = (avg_loss * (period - 1) + float(losses[i])) / period
        out[i + 1] = _rsi_value(avg_gain, avg_loss)

    return out


def compute_adx(candles: HLCInput, period: int = 14) -> np.ndarray:
    """Compute Wilder's Average Directional Index (ADX)."""
    _validate_period(period, "adx period")
    high, low, close = _extract_hlc(candles)
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < 2 * period:
        return out

    tr = np.zeros(n, dtype=np.float64)
    plus_dm = np.zeros(n, dtype=np.float64)
    minus_dm = np.zeros(n, dtype=np.float64)

    up_move = high[1:] - high[:-1]
    down_move = low[:-1] - low[1:]

    plus_dm[1:] = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm[1:] = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

    hl = high[1:] - low[1:]
    hc = np.abs(high[1:] - close[:-1])
    lc = np.abs(low[1:] - close[:-1])
    tr[1:] = np.maximum(hl, np.maximum(hc, lc))

    tr_smooth = float(np.mean(tr[1 : period + 1]))
    pdm_smooth = float(np.mean(plus_dm[1 : period + 1]))
    mdm_smooth = float(np.mean(minus_dm[1 : period + 1]))

    dx = np.full(n, np.nan, dtype=np.float64)
    for i in range(period, n):
        if i > period:
            tr_smooth = (tr_smooth * (period - 1) + float(tr[i])) / period
            pdm_smooth = (pdm_smooth * (period - 1) + float(plus_dm[i])) / period
            mdm_smooth = (mdm_smooth * (period - 1) + float(minus_dm[i])) / period

        if tr_smooth > 0.0:
            plus_di = 100.0 * pdm_smooth / tr_smooth
            minus_di = 100.0 * mdm_smooth / tr_smooth
        else:
            plus_di = 0.0
            minus_di = 0.0

        di_sum = plus_di + minus_di
        dx[i] = 100.0 * abs(plus_di - minus_di) / di_sum if di_sum > 0.0 else 0.0

    out[2 * period - 1] = float(np.mean(dx[period : 2 * period]))
    for i in range(2 * period, n):
        out[i] = (out[i - 1] * (period - 1) + float(dx[i])) / period

    return out


def compute_volume_sma(data: CandleOrSeries, period: int = 20) -> np.ndarray:
    """Compute Simple Moving Average of candle volumes or a 1D volume array."""
    _validate_period(period, "volume_sma period")
    vol = _extract_volumes(data)
    n = len(vol)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out

    cumsum = np.cumsum(np.insert(vol, 0, 0.0))
    out[period - 1 :] = (cumsum[period:] - cumsum[:-period]) / period
    return out


def compute_bb_squeeze(
    data: CandleOrSeries,
    bb_period: int = 20,
    lookback: int = 48,
    percentile: float = 0.25,
    recent_bars: int = 6,
) -> np.ndarray:
    """Return boolean array where Bollinger Band width recently compressed below lookback quantile."""
    closes = _extract_closes(data)
    n = len(closes)
    out = np.zeros(n, dtype=bool)
    if n < bb_period + lookback:
        return out

    cs = np.cumsum(np.insert(closes, 0, 0.0))
    cs2 = np.cumsum(np.insert(closes * closes, 0, 0.0))
    mean = (cs[bb_period:] - cs[:-bb_period]) / bb_period
    var = np.maximum(0.0, (cs2[bb_period:] - cs2[:-bb_period]) / bb_period - mean * mean)
    width = np.full(n, np.nan, dtype=np.float64)
    width[bb_period - 1 :] = (4.0 * np.sqrt(var)) / np.maximum(mean, 1e-9)

    valid_w = width[bb_period - 1 :]
    if len(valid_w) < lookback:
        return out
    win = np.lib.stride_tricks.sliding_window_view(valid_w, lookback)
    q = float(np.clip(percentile, 0.01, 0.99))
    thresh = np.quantile(win, q, axis=1)
    raw = np.zeros(n, dtype=np.int32)
    start_idx = bb_period - 1 + lookback - 1
    raw[start_idx:] = (valid_w[lookback - 1 :] <= thresh).astype(np.int32)

    if recent_bars > 1:
        active = np.convolve(raw, np.ones(recent_bars, dtype=np.int32), mode="full")[:n] > 0
        return active
    return raw > 0


def compute_snapshot(
    candles: list[Candle],
    params: StrategyParams,
) -> IndicatorsSnapshot | None:
    """Compute the latest IndicatorsSnapshot from a candle series, or None if insufficient data."""
    min_required = max(
        params.ema_fast,
        params.ema_slow,
        params.atr_period,
        params.rsi_period + 1,
        2 * params.adx_period,
    )
    if len(candles) < min_required:
        return None

    ema_fast_arr = compute_ema(candles, params.ema_fast)
    ema_slow_arr = compute_ema(candles, params.ema_slow)
    atr_arr = compute_atr(candles, params.atr_period)
    rsi_arr = compute_rsi(candles, params.rsi_period)
    adx_arr = compute_adx(candles, params.adx_period)

    ema_fast_val = float(ema_fast_arr[-1])
    ema_slow_val = float(ema_slow_arr[-1])
    atr_val = float(atr_arr[-1])
    rsi_val = float(rsi_arr[-1])
    adx_val = float(adx_arr[-1])

    if not all(np.isfinite([ema_fast_val, ema_slow_val, atr_val, rsi_val, adx_val])):
        return None

    ema_macro_val: float | None = None
    if len(candles) >= params.ema_macro:
        ema_macro_arr = compute_ema(candles, params.ema_macro)
        if np.isfinite(ema_macro_arr[-1]):
            ema_macro_val = float(ema_macro_arr[-1])

    volume_sma_val: float | None = None
    if len(candles) >= params.ema_fast:
        vol_sma_arr = compute_volume_sma(candles, params.ema_fast)
        if np.isfinite(vol_sma_arr[-1]):
            volume_sma_val = float(vol_sma_arr[-1])

    bb_squeeze_val = False
    if params.bb_squeeze_filter_enabled:
        sq_arr = compute_bb_squeeze(
            candles,
            bb_period=20,
            lookback=params.bb_squeeze_lookback,
            percentile=params.bb_squeeze_percentile,
        )
        bb_squeeze_val = bool(sq_arr[-1])

    return IndicatorsSnapshot(
        ema_fast=ema_fast_val,
        ema_slow=ema_slow_val,
        ema_macro=ema_macro_val,
        atr=atr_val,
        rsi=rsi_val,
        adx=adx_val,
        volume_sma=volume_sma_val,
        bb_squeeze=bb_squeeze_val,
    )


def classify_regime_1h(
    candles_1h: list[Candle],
    params: StrategyParams,
) -> MarketRegime:
    """Classify 1h market regime using EMA(20), EMA(50), and ADX(14).

    - ADX < adx_trend_threshold -> RANGE
    - ADX >= adx_trend_threshold and EMA(20) > EMA(50) -> UPTREND
    - ADX >= adx_trend_threshold and EMA(20) < EMA(50) -> DOWNTREND
    """
    min_required = max(params.ema_fast, params.ema_slow, 2 * params.adx_period)
    if len(candles_1h) < min_required:
        return MarketRegime.RANGE

    ema_fast_arr = compute_ema(candles_1h, params.ema_fast)
    ema_slow_arr = compute_ema(candles_1h, params.ema_slow)
    adx_arr = compute_adx(candles_1h, params.adx_period)

    ema_fast_val = float(ema_fast_arr[-1])
    ema_slow_val = float(ema_slow_arr[-1])
    adx_val = float(adx_arr[-1])

    if not all(np.isfinite([ema_fast_val, ema_slow_val, adx_val])):
        return MarketRegime.RANGE

    if adx_val < params.adx_trend_threshold:
        return MarketRegime.RANGE
    if ema_fast_val > ema_slow_val:
        return MarketRegime.UPTREND
    if ema_fast_val < ema_slow_val:
        return MarketRegime.DOWNTREND
    return MarketRegime.RANGE


def is_macro_bull_4h(
    candles_4h: list[Candle],
    params: StrategyParams,
) -> bool:
    """Return True if 4h chart is in a confirmed macro bull trend (close > EMA50 and EMA20 > EMA50 * 1.005)."""
    min_required = max(params.ema_fast, params.ema_slow)
    if len(candles_4h) < min_required:
        return False

    ema_fast_arr = compute_ema(candles_4h, params.ema_fast)
    ema_slow_arr = compute_ema(candles_4h, params.ema_slow)
    ef = float(ema_fast_arr[-1])
    es = float(ema_slow_arr[-1])
    if not (np.isfinite(ef) and np.isfinite(es)) or es <= 0.0:
        return False

    return candles_4h[-1].close > es and ef > es * 1.005
