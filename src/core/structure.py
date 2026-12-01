"""Causal market structure engine: diagonal trendlines (빗각) + horizontal range boxes."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.core.indicators import compute_atr
from src.models import Candle, StrategyParams, StructureSnapshot


def extract_causal_pivots(
    candles: Sequence[Candle],
    left_bars: int = 3,
    right_bars: int = 3,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Extract strictly causal swing highs and swing lows from closed candles.

    A pivot at index ``p`` is confirmed only after ``right_bars`` subsequent candles
    have closed (i.e. ``p + right_bars < len(candles)``), guaranteeing zero
    lookahead bias. Returns ``(swing_highs, swing_lows)`` where each item is
    ``(bar_index, price)``.
    """
    n = len(candles)
    if left_bars < 1 or right_bars < 1 or n < left_bars + right_bars + 1:
        return [], []

    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []

    end_idx = n - right_bars
    for p in range(left_bars, end_idx):
        pivot_high = candles[p].high
        pivot_low = candles[p].low

        is_high = True
        for j in range(p - left_bars, p):
            if candles[j].high >= pivot_high:
                is_high = False
                break
        if is_high:
            for j in range(p + 1, p + right_bars + 1):
                if candles[j].high > pivot_high:
                    is_high = False
                    break
        if is_high:
            swing_highs.append((p, pivot_high))

        is_low = True
        for j in range(p - left_bars, p):
            if candles[j].low <= pivot_low:
                is_low = False
                break
        if is_low:
            for j in range(p + 1, p + right_bars + 1):
                if candles[j].low < pivot_low:
                    is_low = False
                    break
        if is_low:
            swing_lows.append((p, pivot_low))

    return swing_highs, swing_lows


def fit_pivot_trendline(
    candles: Sequence[Candle],
    pivots: Sequence[tuple[int, float]],
    is_support: bool,
    current_atr: float,
    lookback_bars: int = 120,
    max_pivots: int = 8,
) -> tuple[float | None, float | None]:
    """Fit the cleanest causal diagonal trendline through recent confirmed pivots.

    Evaluates pivot pairs ``(i_a, v_a) -> (i_b, v_b)`` inside the lookback window,
    preferring lines not violated by intermediate pivots with strong touch count and
    recency. Projects the trendline to the latest closed bar ``len(candles) - 1``.

    Returns ``(projected_price, slope_per_bar)``, or ``(None, None)`` if fewer than
    two pivots are available.
    """
    n = len(candles)
    if n == 0:
        return None, None

    min_idx = max(0, n - lookback_bars)
    recent_pivots = [(idx, px) for idx, px in pivots if idx >= min_idx]
    if len(recent_pivots) < 2:
        recent_pivots = list(pivots[-max_pivots:])
    else:
        recent_pivots = recent_pivots[-max_pivots:]

    if len(recent_pivots) < 2:
        return None, None

    last_idx = n - 1
    tol = max(current_atr * 0.35, candles[-1].close * 0.001)
    best_score = float("-inf")
    best_result: tuple[float, float] | None = None

    m_pivots = len(recent_pivots)
    for a in range(m_pivots - 1):
        i_a, v_a = recent_pivots[a]
        for b in range(a + 1, m_pivots):
            i_b, v_b = recent_pivots[b]
            span = i_b - i_a
            if span <= 0:
                continue

            slope = (v_b - v_a) / span
            projected = v_a + slope * (last_idx - i_a)
            if projected <= 0.0:
                continue

            # Reject lines invalidated by intermediate pivots between i_a and i_b
            invalid = False
            for k in range(a + 1, b):
                i_k, v_k = recent_pivots[k]
                line_k = v_a + slope * (i_k - i_a)
                if is_support and v_k < line_k - tol:
                    invalid = True
                    break
                if not is_support and v_k > line_k + tol:
                    invalid = True
                    break
            if invalid:
                continue

            # Count historical pivot touches confirming the line
            touches = 0
            for i_p, v_p in recent_pivots:
                line_p = v_a + slope * (i_p - i_a)
                if abs(v_p - line_p) <= tol:
                    touches += 1

            # Penalize intermediate candle closes breaching the line up to pivot i_b
            close_violations = 0
            for t in range(i_a + 1, i_b):
                line_t = v_a + slope * (t - i_a)
                c_close = candles[t].close
                if is_support and c_close < line_t - tol:
                    close_violations += 1
                elif not is_support and c_close > line_t + tol:
                    close_violations += 1

            recency_score = (i_b - min_idx) / max(lookback_bars, 1)
            span_score = min(span / 24.0, 2.0)
            score = touches * 3.0 + recency_score * 2.0 + span_score - close_violations * 0.5

            if score > best_score:
                best_score = score
                best_result = (projected, slope)

    if best_result is not None:
        return best_result

    # Fallback: connect the two most recent pivots directly
    i_a, v_a = recent_pivots[-2]
    i_b, v_b = recent_pivots[-1]
    if i_b <= i_a:
        return None, None
    slope = (v_b - v_a) / (i_b - i_a)
    projected = v_a + slope * (last_idx - i_a)
    if projected <= 0.0:
        return None, None
    return projected, slope


def compute_range_box(
    candles: Sequence[Candle],
    swing_highs: Sequence[tuple[int, float]],
    swing_lows: Sequence[tuple[int, float]],
    lookback: int = 72,
) -> tuple[float | None, float | None, float | None]:
    """Compute causal horizontal range box ``(box_low, box_high, box_position_pct)``.

    Uses recent confirmed swing highs/lows within ``lookback`` bars, falling back
    to candle highs/lows if fewer swings exist. ``box_position_pct`` equals
    ``(close - box_low) / (box_high - box_low)`` (unclamped so breakouts >1.0 or <0.0
    are also visible).
    """
    n = len(candles)
    if n == 0:
        return None, None, None

    start_idx = max(0, n - lookback)
    recent_window = candles[start_idx:]
    close = candles[-1].close

    recent_high_pivots = [px for idx, px in swing_highs if idx >= start_idx][-4:]
    recent_low_pivots = [px for idx, px in swing_lows if idx >= start_idx][-4:]

    box_high = (
        max(recent_high_pivots)
        if recent_high_pivots
        else max(c.high for c in recent_window)
    )
    box_low = (
        min(recent_low_pivots)
        if recent_low_pivots
        else min(c.low for c in recent_window)
    )

    if box_high <= box_low:
        box_high = max(c.high for c in recent_window)
        box_low = min(c.low for c in recent_window)

    span = box_high - box_low
    if span <= 0.0:
        return box_low, box_high, 0.5

    box_position_pct = (close - box_low) / span
    return box_low, box_high, box_position_pct


def _safe_atr(candles: Sequence[Candle], period: int) -> float:
    if not candles:
        return 0.0
    if len(candles) >= period:
        atr_arr = compute_atr(list(candles), period)
        if len(atr_arr) > 0:
            last_atr = float(atr_arr[-1])
            if math.isfinite(last_atr) and last_atr > 0.0:
                return last_atr
    ranges = [c.high - c.low for c in candles[-min(len(candles), period) :]]
    mean_range = sum(ranges) / len(ranges) if ranges else 0.0
    if mean_range > 0.0:
        return mean_range
    return candles[-1].close * 0.005


def analyze_market_structure(
    candles_1h: Sequence[Candle],
    candles_4h: Sequence[Candle],
    params: StrategyParams,
    left_bars: int = 3,
    right_bars: int = 3,
) -> StructureSnapshot | None:
    """Analyze 1h + 4h causal diagonal trendlines (빗각) and 1h horizontal range box."""
    if len(candles_1h) < left_bars + right_bars + 5:
        return None

    close = candles_1h[-1].close
    if close <= 0.0:
        return None

    atr_1h = _safe_atr(candles_1h, params.atr_period)
    if atr_1h <= 0.0:
        return None

    highs_1h, lows_1h = extract_causal_pivots(candles_1h, left_bars=left_bars, right_bars=right_bars)
    sup_1h, sup_slope_1h = fit_pivot_trendline(
        candles_1h, lows_1h, is_support=True, current_atr=atr_1h, lookback_bars=120
    )
    res_1h, res_slope_1h = fit_pivot_trendline(
        candles_1h, highs_1h, is_support=False, current_atr=atr_1h, lookback_bars=120
    )
    box_low, box_high, box_pos = compute_range_box(
        candles_1h, highs_1h, lows_1h, lookback=72
    )

    sup_4h: float | None = None
    res_4h: float | None = None
    if len(candles_4h) >= left_bars + right_bars + 5:
        atr_4h = _safe_atr(candles_4h, params.atr_period)
        highs_4h, lows_4h = extract_causal_pivots(
            candles_4h, left_bars=left_bars, right_bars=right_bars
        )
        sup_4h, _ = fit_pivot_trendline(
            candles_4h, lows_4h, is_support=True, current_atr=atr_4h, lookback_bars=90
        )
        res_4h, _ = fit_pivot_trendline(
            candles_4h, highs_4h, is_support=False, current_atr=atr_4h, lookback_bars=90
        )

    touch_tol = params.structure_touch_atr * atr_1h
    break_tol = params.structure_break_atr * atr_1h

    primary_sup = sup_1h if sup_1h is not None else sup_4h
    primary_res = res_1h if res_1h is not None else res_4h

    support_broken = primary_sup is not None and close < (primary_sup - break_tol)
    resistance_broken = primary_res is not None and close > (primary_res + break_tol)

    near_support = (not support_broken) and (
        (sup_1h is not None and abs(close - sup_1h) <= touch_tol)
        or (sup_4h is not None and abs(close - sup_4h) <= touch_tol)
        or (box_low is not None and abs(close - box_low) <= touch_tol)
    )
    near_resistance = (not resistance_broken) and (
        (res_1h is not None and abs(close - res_1h) <= touch_tol)
        or (res_4h is not None and abs(close - res_4h) <= touch_tol)
        or (box_high is not None and abs(close - box_high) <= touch_tol)
    )

    return StructureSnapshot(
        support_1h=round(sup_1h, 6) if sup_1h is not None else None,
        resistance_1h=round(res_1h, 6) if res_1h is not None else None,
        support_slope_1h=round(sup_slope_1h, 6) if sup_slope_1h is not None else None,
        resistance_slope_1h=round(res_slope_1h, 6) if res_slope_1h is not None else None,
        support_4h=round(sup_4h, 6) if sup_4h is not None else None,
        resistance_4h=round(res_4h, 6) if res_4h is not None else None,
        box_low=round(box_low, 6) if box_low is not None else None,
        box_high=round(box_high, 6) if box_high is not None else None,
        box_position_pct=round(box_pos, 4) if box_pos is not None else None,
        near_support=near_support,
        near_resistance=near_resistance,
        support_broken=support_broken,
        resistance_broken=resistance_broken,
    )
