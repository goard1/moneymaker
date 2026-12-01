"""Deterministic synthetic 1m market data generator and candle resampler."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.models import Candle, MarketRegime

ONE_MINUTE_MS = 60_000
EIGHT_HOURS_MS = 8 * 3_600_000


def _normalize_regime(regime: str | MarketRegime) -> str:
    if isinstance(regime, MarketRegime):
        if regime == MarketRegime.EXTREME_RISK:
            return "flash_crash"
        return regime.value.lower()
    return regime.strip().lower()


def generate_synthetic_1m_candles(
    num_candles: int = 10_080,
    start_ms: int = 1_704_067_200_000,
    start_price: float = 42_000.0,
    regime: str | MarketRegime = "mixed",
    seed: int = 42,
    volatility_1m: float = 0.0012,
    base_volume: float = 120.0,
) -> list[Candle]:
    """Generate deterministic synthetic 1-minute OHLCV candles across market regimes.

    Supported regimes:
    - ``"mixed"``: range oscillation -> sharp bull rally -> flash crash + recovery -> range
    - ``"range"``: mean-reverting oscillation around ``start_price``
    - ``"uptrend"``: persistent bull rally with periodic pullbacks
    - ``"downtrend"``: persistent bear trend with dead-cat bounces
    - ``"flash_crash"``: calm baseline -> sharp liquidation cascade -> V-recovery
    """
    if num_candles <= 0:
        return []
    if start_price <= 0:
        raise ValueError("start_price must be positive")

    regime_key = _normalize_regime(regime)
    valid_regimes = {"mixed", "range", "uptrend", "downtrend", "flash_crash"}
    if regime_key not in valid_regimes:
        raise ValueError(f"Unsupported synthetic regime {regime!r}; expected one of {sorted(valid_regimes)}")

    rng = np.random.default_rng(seed)
    candles: list[Candle] = []

    price = float(start_price)
    anchor = float(start_price)

    # Precompute segment boundaries for "mixed" regime
    p1_end = int(num_candles * 0.35)
    p2_end = int(num_candles * 0.60)
    p3_crash_end = int(num_candles * 0.68)
    p3_recover_end = int(num_candles * 0.80)

    for i in range(num_candles):
        ts = start_ms + i * ONE_MINUTE_MS
        open_price = price

        if regime_key == "range":
            phase = 2.0 * math.pi * (i / max(1, min(num_candles, 180)))
            cycle_pull = 0.00025 * math.sin(phase)
            mean_reversion = 0.015 * ((anchor - price) / anchor)
            vol_mult = 1.0
            drift = mean_reversion + cycle_pull

        elif regime_key == "uptrend":
            pullback = -0.0006 if (i % 95) in (60, 61, 62, 63, 64) else 0.0
            drift = 0.00025 + pullback
            vol_mult = 1.25

        elif regime_key == "downtrend":
            bounce = 0.0006 if (i % 95) in (60, 61, 62, 63, 64) else 0.0
            drift = -0.00025 + bounce
            vol_mult = 1.25

        elif regime_key == "flash_crash":
            crash_start = int(num_candles * 0.30)
            crash_bottom = int(num_candles * 0.45)
            recover_end = int(num_candles * 0.70)
            if i < crash_start:
                drift = 0.01 * ((anchor - price) / anchor)
                vol_mult = 0.9
            elif i < crash_bottom:
                steps = max(1, crash_bottom - crash_start)
                drift = -0.16 / steps
                vol_mult = 3.2
            elif i < recover_end:
                steps = max(1, recover_end - crash_bottom)
                drift = 0.11 / steps
                vol_mult = 2.1
            else:
                drift = 0.012 * ((price - open_price) / max(open_price, 1.0)) + 0.008 * (
                    (anchor * 0.95 - price) / anchor
                )
                vol_mult = 1.1

        else:  # "mixed"
            if i < p1_end:
                phase = 2.0 * math.pi * (i / 180.0)
                drift = 0.015 * ((anchor - price) / anchor) + 0.00022 * math.sin(phase)
                vol_mult = 1.0
            elif i < p2_end:
                pullback = -0.00055 if (i % 80) in (50, 51, 52, 53) else 0.0
                drift = 0.00028 + pullback
                vol_mult = 1.3
            elif i < p3_crash_end:
                steps = max(1, p3_crash_end - p2_end)
                drift = -0.14 / steps
                vol_mult = 3.5
            elif i < p3_recover_end:
                steps = max(1, p3_recover_end - p3_crash_end)
                drift = 0.10 / steps
                vol_mult = 2.2
            else:
                if i == p3_recover_end:
                    anchor = price
                phase = 2.0 * math.pi * ((i - p3_recover_end) / 150.0)
                drift = 0.012 * ((anchor - price) / anchor) + 0.00018 * math.sin(phase)
                vol_mult = 1.05

        shock = float(rng.normal(0.0, volatility_1m * vol_mult))
        ret = drift + shock
        # Clamp single-minute move to prevent negative or absurd prices
        ret = max(-0.08, min(0.08, ret))
        close_price = max(open_price * (1.0 + ret), 1e-6)

        wick_scale = abs(float(rng.normal(0.0, volatility_1m * vol_mult * 0.65)))
        high_price = max(open_price, close_price) * (1.0 + wick_scale)
        low_price = max(min(open_price, close_price) * (1.0 - wick_scale), 1e-6)

        move_factor = 1.0 + abs(ret) / max(volatility_1m, 1e-9)
        vol_noise = float(rng.lognormal(mean=0.0, sigma=0.35))
        volume = round(base_volume * vol_mult * move_factor * vol_noise, 4)

        candles.append(
            Candle(
                timestamp=ts,
                open=round(open_price, 6),
                high=round(high_price, 6),
                low=round(low_price, 6),
                close=round(close_price, 6),
                volume=max(volume, 0.0001),
            )
        )
        price = close_price

    return candles


def resample_candles(
    candles_1m: list[Candle],
    timeframe_minutes: int,
    drop_incomplete: bool = False,
) -> list[Candle]:
    """Aggregate lower-timeframe candles into ``timeframe_minutes`` OHLCV bars."""
    if timeframe_minutes < 1:
        raise ValueError("timeframe_minutes must be >= 1")
    if not candles_1m:
        return []

    ordered = sorted(candles_1m, key=lambda c: c.timestamp)
    if timeframe_minutes == 1:
        deduped = {c.timestamp: c for c in ordered}
        return [deduped[ts] for ts in sorted(deduped)]

    period_ms = timeframe_minutes * ONE_MINUTE_MS
    buckets: dict[int, list[Candle]] = {}

    for candle in ordered:
        bucket_ts = (candle.timestamp // period_ms) * period_ms
        buckets.setdefault(bucket_ts, []).append(candle)

    resampled: list[Candle] = []
    for bucket_ts in sorted(buckets):
        group = buckets[bucket_ts]
        if drop_incomplete and len(group) < timeframe_minutes:
            continue
        resampled.append(
            Candle(
                timestamp=bucket_ts,
                open=group[0].open,
                high=max(c.high for c in group),
                low=min(c.low for c in group),
                close=group[-1].close,
                volume=round(sum(c.volume for c in group), 6),
            )
        )
    return resampled


def generate_synthetic_funding(
    start_ms: int,
    end_ms: int,
    symbol: str = "BTCUSDT",
    base_rate: float = 0.0001,
    seed: int = 42,
    interval_hours: int = 8,
    candles_1m: list[Candle] | None = None,
) -> list[dict[str, Any]]:
    """Generate deterministic 8-hour funding rate history within ``[start_ms, end_ms]``."""
    if start_ms > end_ms:
        raise ValueError(f"start_ms ({start_ms}) must be <= end_ms ({end_ms})")
    if interval_hours <= 0:
        raise ValueError("interval_hours must be > 0")

    step_ms = interval_hours * 3_600_000
    first_ts = ((start_ms + step_ms - 1) // step_ms) * step_ms
    if first_ts > end_ms:
        return []

    price_by_ts: list[tuple[int, float]] = []
    if candles_1m:
        price_by_ts = [(c.timestamp, c.close) for c in sorted(candles_1m, key=lambda x: x.timestamp)]

    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []

    ts = first_ts
    prev_ref_price: float | None = None
    price_idx = 0

    while ts <= end_ms:
        momentum_adj = 0.0
        if price_by_ts:
            while price_idx + 1 < len(price_by_ts) and price_by_ts[price_idx + 1][0] <= ts:
                price_idx += 1
            cur_price = price_by_ts[price_idx][1]
            if prev_ref_price is not None and prev_ref_price > 0:
                pct_change = (cur_price - prev_ref_price) / prev_ref_price
                momentum_adj = pct_change * 0.005
            prev_ref_price = cur_price

        noise = float(rng.normal(0.0, 0.00005))
        rate = max(-0.002, min(0.002, base_rate + momentum_adj + noise))
        records.append(
            {
                "symbol": symbol,
                "timestamp_ms": ts,
                "funding_rate": round(rate, 8),
            }
        )
        ts += step_ms

    return records
