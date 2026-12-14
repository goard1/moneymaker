"""Three-layer risk management and hedge partial-unwind calculator."""

from __future__ import annotations

from src.core.strategy import round_price_with_cfg, round_qty_with_cfg
from src.models import (
    AppConfig,
    OrderAction,
    OrderIntent,
    PositionLeg,
    Side,
    SymbolPositions,
)


class RiskManager:
    """Rule-based risk controls: exposure caps, hold timeout, circuit breaker, and partial unwind."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.risk_params = config.risk
        self.exchange_cfg = config.exchange
        self.strategy_params = config.strategy
        self._cooldown_until_ms: int | None = None

    @property
    def cooldown_until_ms(self) -> int | None:
        return self._cooldown_until_ms

    def restore_cooldown(self, cooldown_until_ms: int | None, current_time_ms: int) -> bool:
        """Restore a persisted circuit-breaker cooldown (e.g. after a process restart).

        Returns True if the restored cooldown is still active at ``current_time_ms``.
        """
        if cooldown_until_ms is None:
            return False
        try:
            until = int(cooldown_until_ms)
        except (TypeError, ValueError):
            return False
        if until <= current_time_ms:
            return False
        self._cooldown_until_ms = until
        return True

    def is_in_cooldown(self, current_time_ms: int) -> bool:
        """Return True if circuit breaker cooldown is currently active."""
        return self._cooldown_until_ms is not None and current_time_ms < self._cooldown_until_ms

    def check_entry_limits(
        self,
        symbol: str,
        intent: OrderIntent,
        all_positions: dict[str, SymbolPositions],
        mark_prices: dict[str, float],
        total_equity: float,
    ) -> tuple[bool, str]:
        """Validate per-symbol margin usage cap and account-wide effective leverage cap."""
        if intent.action != OrderAction.OPEN_LAYER:
            return True, "OK"

        if total_equity <= 0.0:
            return False, "Total equity must be positive"

        if self.exchange_cfg.leverage <= 0:
            return False, "Exchange leverage must be positive"

        sym_mark = mark_prices.get(symbol, 0.0)
        intent_price = (
            intent.limit_price
            if intent.limit_price is not None and intent.limit_price > 0.0
            else sym_mark
        )
        if intent_price <= 0.0:
            return False, f"Invalid price for symbol {symbol}"

        intent_notional = intent.qty * intent_price

        # 1. Per-symbol initial margin check
        sym_pos = all_positions.get(symbol)
        sym_price_for_existing = sym_mark if sym_mark > 0.0 else intent_price
        existing_sym_notional = 0.0
        if sym_pos is not None:
            existing_sym_notional = (
                sym_pos.long_leg.notional(sym_price_for_existing)
                + sym_pos.short_leg.notional(sym_price_for_existing)
            )

        projected_sym_margin = (existing_sym_notional + intent_notional) / self.exchange_cfg.leverage
        projected_sym_margin_pct = projected_sym_margin / total_equity
        if projected_sym_margin_pct > self.risk_params.max_symbol_margin_pct:
            return (
                False,
                f"{symbol} margin {projected_sym_margin_pct:.2%} exceeds limit "
                f"{self.risk_params.max_symbol_margin_pct:.2%}",
            )

        # 2. Account-wide effective leverage check
        total_existing_notional = 0.0
        for pos_symbol, pos in all_positions.items():
            px = mark_prices.get(pos_symbol, 0.0)
            if pos.long_leg.is_open:
                leg_px = px if px > 0.0 else pos.long_leg.avg_price
                total_existing_notional += pos.long_leg.notional(leg_px)
            if pos.short_leg.is_open:
                leg_px = px if px > 0.0 else pos.short_leg.avg_price
                total_existing_notional += pos.short_leg.notional(leg_px)

        projected_total_notional = total_existing_notional + intent_notional
        effective_leverage = projected_total_notional / total_equity
        if effective_leverage > self.risk_params.max_account_effective_leverage:
            return (
                False,
                f"Effective leverage {effective_leverage:.2f}x exceeds limit "
                f"{self.risk_params.max_account_effective_leverage:.2f}x",
            )

        return True, "OK"

    def check_time_exit(self, leg: PositionLeg, current_time_ms: int) -> bool:
        """Return True if an open leg has exceeded max_hold_hours since first entry."""
        if self.risk_params.max_hold_hours <= 0.0:
            return False
        if not leg.is_open or leg.first_entry_time_ms is None:
            return False
        max_hold_ms = int(self.risk_params.max_hold_hours * 3600.0 * 1000.0)
        return (current_time_ms - leg.first_entry_time_ms) >= max_hold_ms

    def has_pending_cooldown(self) -> bool:
        """Return True if a circuit breaker cooldown timestamp is currently recorded."""
        return self._cooldown_until_ms is not None

    def check_circuit_breaker(
        self,
        total_equity: float,
        peak_equity_or_initial: float,
        unrealized_pnl_total: float,
        current_time_ms: int,
        risk_unit_equity: float | None = None,
    ) -> bool:
        """Check account drawdown / unrealized loss circuit breaker and enforce cooldown.

        When ``risk_unit_equity`` is provided (e.g. Profit-Sweep ``active_wallet_unit``
        while the account holds extra funds), both realized drawdown from peak and
        unrealized loss are measured against ``min(peak_equity_or_initial, risk_unit_equity)``
        so accumulated realized losses still trigger the breaker.
        """
        if self._cooldown_until_ms is not None:
            if current_time_ms < self._cooldown_until_ms:
                return True
            self._cooldown_until_ms = None
            return False

        dd_threshold = self.risk_params.circuit_breaker_dd_pct
        triggered = total_equity <= 0.0

        if not triggered and peak_equity_or_initial > 0.0:
            denom = (
                min(peak_equity_or_initial, risk_unit_equity)
                if risk_unit_equity is not None and risk_unit_equity > 0.0
                else peak_equity_or_initial
            )
            equity_dd = (total_equity - peak_equity_or_initial) / denom
            unrealized_dd = unrealized_pnl_total / denom
            if equity_dd <= -dd_threshold or unrealized_dd <= -dd_threshold:
                triggered = True

        max_loss_usd = float(getattr(self.risk_params, "circuit_breaker_max_loss_usd", 0.0) or 0.0)
        if not triggered and max_loss_usd > 0.0:
            realized_drop = max(0.0, peak_equity_or_initial - total_equity)
            if realized_drop >= max_loss_usd or unrealized_pnl_total <= -max_loss_usd:
                triggered = True

        if triggered:
            cooldown_ms = int(self.risk_params.circuit_breaker_cooldown_hours * 3600.0 * 1000.0)
            self._cooldown_until_ms = current_time_ms + cooldown_ms
            return True

        return False

    def compute_partial_unwind(
        self,
        realized_profit: float,
        opposite_leg: PositionLeg,
        mark_price: float,
        symbol: str,
    ) -> OrderIntent | None:
        """Use a fraction of realized profit to partially unwind a losing opposite leg (layer >= 3)."""
        if realized_profit <= 0.0 or mark_price <= 0.0:
            return None
        if not opposite_leg.is_open:
            return None
        if opposite_leg.layers < self.strategy_params.partial_unwind_min_opp_layer:
            return None
        if symbol not in self.config.symbols:
            raise KeyError(f"Unknown symbol '{symbol}' in AppConfig.symbols")

        if opposite_leg.side == Side.LONG:
            loss_per_unit = opposite_leg.avg_price - mark_price
        else:
            loss_per_unit = mark_price - opposite_leg.avg_price

        if loss_per_unit <= 0.0:
            return None

        unwind_budget = realized_profit * self.strategy_params.partial_unwind_ratio
        raw_qty = min(unwind_budget / loss_per_unit, opposite_leg.qty)

        sym_cfg = self.config.symbols[symbol]
        rounded_qty = round_qty_with_cfg(sym_cfg, raw_qty)
        if rounded_qty <= 0.0:
            return None

        final_qty = min(rounded_qty, opposite_leg.qty)
        if final_qty + 1e-12 < sym_cfg.min_qty:
            return None

        return OrderIntent(
            symbol=symbol,
            side=opposite_leg.side,
            action=OrderAction.PARTIAL_UNWIND,
            qty=final_qty,
            limit_price=round_price_with_cfg(sym_cfg, mark_price),
            is_maker=False,
            target_layer=opposite_leg.layers,
            is_countertrend=False,
            requires_ai_review=False,
            reason=(
                f"Partial unwind {opposite_leg.side.value} L{opposite_leg.layers}: "
                f"budget={unwind_budget:.4f}, loss_per_unit={loss_per_unit:.4f}, qty={final_qty}"
            ),
        )
