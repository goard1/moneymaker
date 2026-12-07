"""Fill rules shared by the backtest engine, the paper broker and the live runner.

``conservative`` (default) models a maker book: an entry limit rests until price
trades through it or it times out, and a maker take-profit fills only when price
trades strictly through it. ``optimistic`` fills every maker order on touch.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.core.strategy import AdaptiveHedgeMartingaleStrategy
from src.models import Candle, OrderIntent, Side

ONE_MINUTE_MS = 60_000


def limit_or(price: float | None, fallback: float) -> float:
    return price if price is not None and price > 0.0 else fallback


def maker_tp_fills(side: Side, tp_price: float, candle: Candle, conservative: bool) -> bool:
    """A resting maker TP fills on a trade-through (conservative) or a touch (optimistic)."""
    if not conservative:
        return True
    return candle.high > tp_price if side == Side.LONG else candle.low < tp_price


def apply_gate_result(
    strategy: AdaptiveHedgeMartingaleStrategy,
    symbol: str,
    intent: OrderIntent,
    gated: OrderIntent | None,
) -> OrderIntent | None:
    """Final order after the AI gate: None if vetoed, qty re-rounded if the gate resized it."""
    if gated is None:
        return None
    if gated.qty == intent.qty:
        return gated
    rounded = strategy.round_qty(symbol, gated.qty)
    if rounded <= 0.0:
        return None
    return gated.model_copy(update={"qty": rounded})


@dataclass
class PendingEntry:
    intent: OrderIntent
    placed_ts: int
    prev_layers: int


class PendingEntryBook:
    """Resting maker entry orders, one per (symbol, side)."""

    def __init__(self, timeout_minutes: int) -> None:
        self.timeout_ms = max(1, int(timeout_minutes)) * ONE_MINUTE_MS
        self.orders: dict[tuple[str, Side], PendingEntry] = {}
        self.placed = 0
        self.expired = 0

    def __contains__(self, key: tuple[str, Side]) -> bool:
        return key in self.orders

    def __bool__(self) -> bool:
        return bool(self.orders)

    def clear(self) -> None:
        self.orders.clear()

    def place(self, symbol: str, side: Side, intent: OrderIntent, price: float, ts: int, prev_layers: int) -> None:
        self.orders[(symbol, side)] = PendingEntry(
            intent.model_copy(update={"limit_price": price}), ts, prev_layers
        )

    def check(
        self, symbol: str, side: Side, current_layers: int, candle: Candle | None, ts: int
    ) -> PendingEntry | None:
        """Return the order if ``candle`` fills it (and remove it); expire stale orders."""
        key = (symbol, side)
        order = self.orders.get(key)
        if order is None:
            return None
        if current_layers != order.prev_layers:
            # The leg changed underneath the order (TP/CB/liquidation): it is void.
            self.orders.pop(key, None)
            self.expired += 1
            return None
        if ts <= order.placed_ts:
            return None
        limit_px = float(order.intent.limit_price or 0.0)
        if candle is not None and limit_px > 0.0:
            through = candle.low < limit_px if side == Side.LONG else candle.high > limit_px
            if through:
                self.orders.pop(key, None)
                return order
        if ts - order.placed_ts >= self.timeout_ms:
            self.orders.pop(key, None)
            self.expired += 1
        return None
