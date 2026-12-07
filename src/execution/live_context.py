"""Build the full 4-source AI MarketContext for the live Bybit runner.

The backtest engine and the paper broker hand the AI Review Gate a multi-timeframe
chart summary, position state and derivatives data. The live runner used to send
only the structure snapshot, so the same gate saw much less in real trading than
in the tests that justified it. This module keeps the three paths in step.
"""

from __future__ import annotations

from typing import Any

from src.core.indicators import compute_snapshot
from src.models import (
    Candle,
    MarketContext,
    MarketRegime,
    OrderIntent,
    PositionLeg,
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
    equity = max(total_equity, 1e-9)
    long_notional = positions.long_leg.notional(px) if px > 0 else 0.0
    short_notional = positions.short_leg.notional(px) if px > 0 else 0.0
    sym_margin = (long_notional + short_notional) / max(leverage, 1)

    def _u_pct(leg: PositionLeg) -> float:
        if not leg.is_open or leg.avg_price <= 0.0 or px <= 0.0:
            return 0.0
        return round((leg.unrealized_pnl(px) / (leg.avg_price * leg.qty)) * 100.0, 4)

    hedge_ratio = 0.0
    if max(long_notional, short_notional) > 0.0:
        hedge_ratio = round(min(long_notional, short_notional) / max(long_notional, short_notional), 4)

    position_state = {
        "long_layers": positions.long_leg.layers,
        "long_qty": positions.long_leg.qty,
        "long_avg_price": positions.long_leg.avg_price,
        "long_unrealized_pnl_pct": _u_pct(positions.long_leg),
        "short_layers": positions.short_leg.layers,
        "short_qty": positions.short_leg.qty,
        "short_avg_price": positions.short_leg.avg_price,
        "short_unrealized_pnl_pct": _u_pct(positions.short_leg),
        "hedge_ratio": hedge_ratio,
        "account_margin_usage_pct": round((sym_margin / equity) * 100.0, 4),
    }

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
