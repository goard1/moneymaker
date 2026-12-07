"""Build the full 4-source AI MarketContext for the live Bybit runner.

The backtest engine and the paper broker hand the AI Review Gate a multi-timeframe
chart summary, position state and derivatives data. The live runner used to send
only the structure snapshot, so the same gate saw much less in real trading than
in the tests that justified it. This module keeps the three paths in step.
"""

from __future__ import annotations

from typing import Any

from src.core.indicators import compute_snapshot
from src.core.ledger import position_state_summary
from src.models import (
    Candle,
    MarketContext,
    MarketRegime,
    OrderIntent,
    StrategyParams,
    StructureSnapshot,
    SymbolPositions,
)

VOLATILITY_SPIKE_ATR_MULT = 3.5


def summarize_timeframe(candles: list[Candle], params: StrategyParams) -> dict[str, Any] | None:
    """Indicator summary of the last bar of ``candles`` (same keys as the backtest engine)."""
    if not candles:
        return None
    snap = compute_snapshot(candles, params)
    if snap is None:
        return None
    last = candles[-1]
    vol_ratio = (
        last.volume / snap.volume_sma
        if snap.volume_sma is not None and snap.volume_sma > 0.0
        else 1.0
    )
    return {
        "close": last.close,
        "ema_fast": snap.ema_fast,
        "ema_slow": snap.ema_slow,
        "ema_macro": snap.ema_macro,
        "atr": snap.atr,
        "rsi": snap.rsi,
        "adx": snap.adx,
        "volume_ratio": round(vol_ratio, 3),
    }


def build_live_market_context(
    *,
    symbol: str,
    timestamp_ms: int,
    mark_price: float,
    regime_1h: MarketRegime,
    candles_by_tf: dict[str, list[Candle]],
    params: StrategyParams,
    positions: SymbolPositions,
    total_equity: float,
    leverage: int,
    funding_rate: float | None = None,
    structure: StructureSnapshot | None = None,
    news_headlines: list[str] | None = None,
    intent: OrderIntent | None = None,
) -> MarketContext:
    """Assemble chart summary, position state, derivatives data and news for the AI gate.

    ``candles_by_tf`` must hold CLOSED bars only (keys ``5m``, ``15m``, ``1h``, ``4h``).
    """
    summary: dict[str, dict[str, Any]] = {}
    for tf_name in ("5m", "15m", "1h", "4h"):
        entry = summarize_timeframe(candles_by_tf.get(tf_name) or [], params)
        if entry is not None:
            summary[tf_name] = entry
    if structure is not None:
        summary["structure"] = structure.as_dict()

    px = mark_price
    position_state = position_state_summary(positions, px, total_equity, leverage)

    c5 = candles_by_tf.get("5m") or []
    vol_spike = False
    snap5 = compute_snapshot(c5, params) if c5 else None
    if c5 and snap5 is not None and snap5.atr > 0.0:
        vol_spike = (c5[-1].high - c5[-1].low) > (VOLATILITY_SPIKE_ATR_MULT * snap5.atr)

    derivatives: dict[str, Any] = {
        "funding_rate": float(funding_rate) if funding_rate is not None else 0.0,
        "volatility_spike": vol_spike,
    }

    return MarketContext(
        symbol=symbol,
        timestamp_ms=timestamp_ms,
        current_price=px,
        regime_1h=regime_1h,
        timeframe_summary=summary,
        position_state=position_state,
        derivatives_data=derivatives,
        news_headlines=list(news_headlines or []),
        proposed_order=intent.model_dump(mode="json") if intent is not None else {},
    )
