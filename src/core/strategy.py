"""Adaptive Hedge-Martingale rule-based strategy engine."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

from src.models import (
    AppConfig,
    Candle,
    ExchangeConfig,
    IndicatorsSnapshot,
    MarketRegime,
    OrderAction,
    OrderIntent,
    PositionLeg,
    Side,
    StructureSnapshot,
    SymbolConfig,
)


def _step_decimals(step: float) -> int:
    dec = Decimal(str(step)).normalize()
    exponent = dec.as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def round_qty_with_cfg(symbol_cfg: SymbolConfig, qty: float) -> float:
    """Round quantity down to qty_step; return 0.0 if below min_qty."""
    if qty <= 0.0:
        return 0.0
    step = symbol_cfg.qty_step
    if step <= 0.0:
        return qty if qty >= symbol_cfg.min_qty else 0.0

    steps = int((qty / step) + 1e-9)
    rounded = round(steps * step, _step_decimals(step))
    if rounded + 1e-12 < symbol_cfg.min_qty:
        return 0.0
    return rounded


def round_price_with_cfg(symbol_cfg: SymbolConfig, price: float) -> float:
    """Round price to the nearest tick_size."""
    if price <= 0.0:
        return 0.0
    tick = symbol_cfg.tick_size
    if tick <= 0.0:
        return price

    tick_dec = Decimal(str(tick))
    price_dec = Decimal(str(price))
    ticks = (price_dec / tick_dec).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return float(ticks * tick_dec)


class AdaptiveHedgeMartingaleStrategy:
    """Pure rule-based Adaptive Hedge-Martingale strategy engine."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.strategy_params = config.strategy
        self.exchange_cfg = config.exchange
        self.ai_gate = config.ai_gate

    def _get_symbol_cfg(self, symbol: str) -> SymbolConfig:
        if symbol not in self.config.symbols:
            raise KeyError(f"Unknown symbol '{symbol}' in AppConfig.symbols")
        return self.config.symbols[symbol]

    def round_qty(self, symbol: str, qty: float) -> float:
        """Floor quantity to symbol qty_step, returning 0.0 if below min_qty."""
        return round_qty_with_cfg(self._get_symbol_cfg(symbol), qty)

    def round_price(self, symbol: str, price: float) -> float:
        """Round price to symbol tick_size."""
        return round_price_with_cfg(self._get_symbol_cfg(symbol), price)

    def estimate_layers_from_qty(
        self,
        symbol: str,
        position_qty: float,
        price: float,
        allocated_equity: float,
    ) -> int:
        """Best-effort layer count for an existing position when no local state survives.

        Finds the smallest layer count whose cumulative martingale size
        (base * sum(mult^k)) covers ``position_qty``. Errs on the side of a deeper
        layer so TP/DCA sizing never treats a heavy position as a light one.
        """
        if position_qty <= 0.0 or price <= 0.0 or allocated_equity <= 0.0:
            return 1
        base_qty = (allocated_equity * self.strategy_params.base_notional_pct) / price
        if base_qty <= 0.0:
            return 1
        mult = self.strategy_params.martingale_mult
        cumulative = 0.0
        max_layers = max(1, self.strategy_params.max_layers)
        for layer in range(1, max_layers + 1):
            cumulative += base_qty * (mult ** (layer - 1))
            # 10% tolerance for rounding / equity drift since entry
            if position_qty <= cumulative * 1.10:
                return layer
        return max_layers

    @staticmethod
    def _is_countertrend(side: Side, regime: MarketRegime) -> bool:
        if side == Side.LONG and regime == MarketRegime.DOWNTREND:
            return True
        if side == Side.SHORT and regime == MarketRegime.UPTREND:
            return True
        return False

    def _requires_ai_review(self, target_layer: int, is_countertrend: bool) -> bool:
        return (
            target_layer >= self.ai_gate.ai_required_from_layer
            or (is_countertrend and self.ai_gate.require_ai_on_countertrend)
        )

    def evaluate_entry_and_dca(
        self,
        symbol: str,
        leg: PositionLeg,
        regime: MarketRegime,
        candles_5m: list[Candle],
        snap_5m: IndicatorsSnapshot,
        prev_snap_5m: IndicatorsSnapshot | None,
        allocated_equity: float,
        macro_bull_4h: bool = False,
        structure: StructureSnapshot | None = None,
    ) -> OrderIntent | None:
        """Evaluate Layer 1 entry or Martingale DCA layer (2..max_layers) on 5m close."""
        if regime == MarketRegime.EXTREME_RISK:
            return None
        if not candles_5m or allocated_equity <= 0.0:
            return None
        if leg.layers >= self.strategy_params.max_layers:
            return None

        current_candle = candles_5m[-1]
        close = current_candle.close
        if close <= 0.0 or snap_5m.atr <= 0.0:
            return None

        side = leg.side
        if (
            self.strategy_params.macro_bull_disable_short
            and macro_bull_4h
            and side == Side.SHORT
        ):
            if leg.layers == 0 or self.strategy_params.block_countertrend_dca:
                return None

        use_structure = self.strategy_params.structure_filter_enabled and structure is not None
        size_mult = self._structure_size_multiplier(side, structure)
        size_mult *= self._volatility_size_multiplier(close, snap_5m.atr)

        is_countertrend = self._is_countertrend(side, regime)
        base_qty = (allocated_equity * self.strategy_params.base_notional_pct) / close

        # Layer 1 Entry
        if leg.layers == 0:
            if is_countertrend:
                return None

            if use_structure and structure is not None:
                if self.strategy_params.structure_block_bad_zone_l1 and structure.box_position_pct is not None:
                    if side == Side.LONG and structure.box_position_pct > self.strategy_params.structure_box_long_max:
                        return None
                    if side == Side.SHORT and structure.box_position_pct < self.strategy_params.structure_box_short_min:
                        return None
                if self.strategy_params.structure_require_touch_l1:
                    if side == Side.LONG and not structure.near_support:
                        return None
                    if side == Side.SHORT and not structure.near_resistance:
                        return None

            if (
                self.strategy_params.bb_squeeze_filter_enabled
                and snap_5m.bb_squeeze
                and snap_5m.atr > 0.0
                and candles_5m
            ):
                bar_range = candles_5m[-1].high - candles_5m[-1].low
                if bar_range >= self.strategy_params.bb_squeeze_breakout_atr_mult * snap_5m.atr:
                    return None

            if side == Side.LONG:
                price_trigger = close <= snap_5m.ema_fast - self.strategy_params.entry_atr_mult * snap_5m.atr
                rsi_trigger = snap_5m.rsi <= self.strategy_params.rsi_oversold
            else:
                price_trigger = close >= snap_5m.ema_fast + self.strategy_params.entry_atr_mult * snap_5m.atr
                rsi_trigger = snap_5m.rsi >= self.strategy_params.rsi_overbought

            if not (price_trigger and rsi_trigger):
                return None

            qty = self.round_qty(symbol, base_qty * size_mult)
            if qty <= 0.0:
                return None

            limit_price = self.round_price(symbol, close)
            target_layer = 1
            return OrderIntent(
                symbol=symbol,
                side=side,
                action=OrderAction.OPEN_LAYER,
                qty=qty,
                limit_price=limit_price,
                is_maker=True,
                target_layer=target_layer,
                is_countertrend=is_countertrend,
                requires_ai_review=self._requires_ai_review(target_layer, is_countertrend),
                reason=f"Layer 1 {side.value} entry: close={close:.4f}, rsi={snap_5m.rsi:.2f}",
            )

        # Layers 2..max_layers (Capped Martingale DCA)
        if self.strategy_params.block_countertrend_dca and is_countertrend:
            return None
        if use_structure and structure is not None and self.strategy_params.structure_pause_dca_on_break:
            if side == Side.LONG and structure.support_broken:
                return None
            if side == Side.SHORT and structure.resistance_broken:
                return None
        ref_entry_price = leg.last_entry_price if leg.last_entry_price > 0.0 else leg.avg_price
        if ref_entry_price <= 0.0:
            return None

        target_layer = leg.layers + 1
        gaps = self.strategy_params.layer_atr_gaps
        gap_idx = min(leg.layers - 1, len(gaps) - 1)
        required_gap = gaps[gap_idx] * snap_5m.atr

        if side == Side.LONG:
            gap_reached = close <= ref_entry_price - required_gap
        else:
            gap_reached = close >= ref_entry_price + required_gap

        if not gap_reached:
            return None

        if target_layer >= self.strategy_params.reversal_required_from_layer:
            if prev_snap_5m is None:
                return None
            if side == Side.LONG:
                reversed_ok = (
                    current_candle.close > current_candle.open
                    and snap_5m.rsi > prev_snap_5m.rsi
                )
            else:
                reversed_ok = (
                    current_candle.close < current_candle.open
                    and snap_5m.rsi < prev_snap_5m.rsi
                )
            if not reversed_ok:
                return None

        raw_qty = base_qty * (self.strategy_params.martingale_mult ** (target_layer - 1)) * size_mult
        qty = self.round_qty(symbol, raw_qty)
        if qty <= 0.0:
            return None

        limit_price = self.round_price(symbol, close)
        return OrderIntent(
            symbol=symbol,
            side=side,
            action=OrderAction.OPEN_LAYER,
            qty=qty,
            limit_price=limit_price,
            is_maker=True,
            target_layer=target_layer,
            is_countertrend=is_countertrend,
            requires_ai_review=self._requires_ai_review(target_layer, is_countertrend),
            reason=(
                f"Layer {target_layer} {side.value} DCA: close={close:.4f}, "
                f"last={leg.last_entry_price:.4f}, gap={required_gap:.4f}"
            ),
        )

    def _structure_size_multiplier(
        self,
        side: Side,
        structure: StructureSnapshot | None,
    ) -> float:
        if not self.strategy_params.structure_sizing_enabled or structure is None:
            return 1.0
        pos = structure.box_position_pct
        if pos is None:
            return 1.0
        if side == Side.LONG:
            if pos <= self.strategy_params.structure_box_fav_long_max or structure.near_support:
                return self.strategy_params.structure_favorable_mult
            if pos >= self.strategy_params.structure_box_long_max:
                return self.strategy_params.structure_unfavorable_mult
        else:
            if pos >= self.strategy_params.structure_box_fav_short_min or structure.near_resistance:
                return self.strategy_params.structure_favorable_mult
            if pos <= self.strategy_params.structure_box_short_min:
                return self.strategy_params.structure_unfavorable_mult
        return 1.0

    def _volatility_size_multiplier(self, close: float, atr: float) -> float:
        """Scale notional size by ATR% regime when vol_boost_enabled is True."""
        if not self.strategy_params.vol_boost_enabled or close <= 0.0 or atr <= 0.0:
            return 1.0
        atr_pct = atr / close
        if atr_pct >= self.strategy_params.vol_atr_pct_high:
            return self.strategy_params.vol_high_mult
        if atr_pct <= self.strategy_params.vol_atr_pct_low:
            return self.strategy_params.vol_low_mult
        return 1.0

    def get_maker_tp_price(
        self,
        symbol: str,
        leg: PositionLeg,
        exchange_cfg: ExchangeConfig,
    ) -> float | None:
        """Return the fixed Maker TP target price for pre-placing Reduce-Only orders, or None if trailing."""
        if not leg.is_open or leg.avg_price <= 0.0 or leg.qty <= 0.0:
            return None
        side = leg.side
        if leg.layers < self.strategy_params.tp_mid_layer:
            if self.strategy_params.tp_light_mode != "maker_fixed":
                return None
            pct = self.strategy_params.tp_light_maker_pct
            raw = leg.avg_price * (1.0 + pct if side == Side.LONG else 1.0 - pct)
            return self.round_price(symbol, raw)
        if leg.layers == self.strategy_params.tp_mid_layer:
            pct = self.strategy_params.tp_mid_pct
            raw = leg.avg_price * (1.0 + pct if side == Side.LONG else 1.0 - pct)
            return self.round_price(symbol, raw)
        roundtrip_fees = 2.0 * exchange_cfg.maker_fee_rate * leg.avg_price * leg.qty
        total_cost = roundtrip_fees + abs(leg.accumulated_funding)
        cost_per_unit = total_cost / leg.qty
        extra_per_unit = leg.avg_price * self.strategy_params.tp_heavy_extra_pct
        if side == Side.LONG:
            raw = leg.avg_price + cost_per_unit + extra_per_unit
        else:
            raw = leg.avg_price - cost_per_unit - extra_per_unit
        return self.round_price(symbol, raw)

    def evaluate_exit(
        self,
        symbol: str,
        leg: PositionLeg,
        candle_1m_or_5m: Candle,
        snap_5m: IndicatorsSnapshot,
        exchange_cfg: ExchangeConfig,
    ) -> OrderIntent | None:
        """Evaluate layer-dependent Take Profit rules (trailing, fixed mid, or breakeven escape)."""
        if not leg.is_open or leg.avg_price <= 0.0:
            return None

        side = leg.side

        # Layers 1-2: Maker fixed TP or ATR-based trailing Take Profit
        if leg.layers < self.strategy_params.tp_mid_layer:
            if self.strategy_params.tp_light_mode == "maker_fixed":
                if side == Side.LONG:
                    tp_price = self.round_price(
                        symbol, leg.avg_price * (1.0 + self.strategy_params.tp_light_maker_pct)
                    )
                    hit = candle_1m_or_5m.high >= tp_price
                else:
                    tp_price = self.round_price(
                        symbol, leg.avg_price * (1.0 - self.strategy_params.tp_light_maker_pct)
                    )
                    hit = candle_1m_or_5m.low <= tp_price
                if hit:
                    return OrderIntent(
                        symbol=symbol,
                        side=side,
                        action=OrderAction.CLOSE_TP,
                        qty=leg.qty,
                        limit_price=tp_price,
                        is_maker=True,
                        target_layer=leg.layers,
                        reason=f"Maker fixed TP L{leg.layers} {side.value} hit at {tp_price:.4f}",
                    )
                return None

            atr = snap_5m.atr
            if atr <= 0.0:
                return None

            activation_dist = self.strategy_params.tp_light_activation_atr * atr
            trail_dist = self.strategy_params.tp_light_trail_atr * atr
            was_active = leg.trailing_active

            if side == Side.LONG:
                activation_price = leg.avg_price + activation_dist
                if not was_active:
                    if candle_1m_or_5m.high >= activation_price:
                        leg.trailing_active = True
                        leg.trailing_extreme_price = candle_1m_or_5m.high
                        stop_price = leg.trailing_extreme_price - trail_dist
                        if candle_1m_or_5m.close <= stop_price:
                            return OrderIntent(
                                symbol=symbol,
                                side=side,
                                action=OrderAction.CLOSE_TP,
                                qty=leg.qty,
                                limit_price=self.round_price(symbol, stop_price),
                                is_maker=False,
                                target_layer=leg.layers,
                                reason=(
                                    f"Trailing TP L{leg.layers} LONG triggered on activation bar: "
                                    f"peak={leg.trailing_extreme_price:.4f}, stop={stop_price:.4f}"
                                ),
                            )
                else:
                    prev_extreme = (
                        leg.trailing_extreme_price
                        if leg.trailing_extreme_price is not None
                        else candle_1m_or_5m.high
                    )
                    leg.trailing_extreme_price = max(prev_extreme, candle_1m_or_5m.high)
                    stop_price = leg.trailing_extreme_price - trail_dist
                    if candle_1m_or_5m.low <= stop_price:
                        exec_price = min(stop_price, candle_1m_or_5m.open) if candle_1m_or_5m.open < stop_price else stop_price
                        return OrderIntent(
                            symbol=symbol,
                            side=side,
                            action=OrderAction.CLOSE_TP,
                            qty=leg.qty,
                            limit_price=self.round_price(symbol, exec_price),
                            is_maker=False,
                            target_layer=leg.layers,
                            reason=(
                                f"Trailing TP L{leg.layers} LONG triggered: "
                                f"peak={leg.trailing_extreme_price:.4f}, stop={stop_price:.4f}"
                            ),
                        )
            else:
                activation_price = leg.avg_price - activation_dist
                if not was_active:
                    if candle_1m_or_5m.low <= activation_price:
                        leg.trailing_active = True
                        leg.trailing_extreme_price = candle_1m_or_5m.low
                        stop_price = leg.trailing_extreme_price + trail_dist
                        if candle_1m_or_5m.close >= stop_price:
                            return OrderIntent(
                                symbol=symbol,
                                side=side,
                                action=OrderAction.CLOSE_TP,
                                qty=leg.qty,
                                limit_price=self.round_price(symbol, stop_price),
                                is_maker=False,
                                target_layer=leg.layers,
                                reason=(
                                    f"Trailing TP L{leg.layers} SHORT triggered on activation bar: "
                                    f"trough={leg.trailing_extreme_price:.4f}, stop={stop_price:.4f}"
                                ),
                            )
                else:
                    prev_extreme = (
                        leg.trailing_extreme_price
                        if leg.trailing_extreme_price is not None
                        else candle_1m_or_5m.low
                    )
                    leg.trailing_extreme_price = min(prev_extreme, candle_1m_or_5m.low)
                    stop_price = leg.trailing_extreme_price + trail_dist
                    if candle_1m_or_5m.high >= stop_price:
                        exec_price = max(stop_price, candle_1m_or_5m.open) if candle_1m_or_5m.open > stop_price else stop_price
                        return OrderIntent(
                            symbol=symbol,
                            side=side,
                            action=OrderAction.CLOSE_TP,
                            qty=leg.qty,
                            limit_price=self.round_price(symbol, exec_price),
                            is_maker=False,
                            target_layer=leg.layers,
                            reason=(
                                f"Trailing TP L{leg.layers} SHORT triggered: "
                                f"trough={leg.trailing_extreme_price:.4f}, stop={stop_price:.4f}"
                            ),
                        )
            return None

        # Layer 3: Fixed percentage Take Profit
        if leg.layers == self.strategy_params.tp_mid_layer:
            if side == Side.LONG:
                tp_price = self.round_price(symbol, leg.avg_price * (1.0 + self.strategy_params.tp_mid_pct))
                hit = candle_1m_or_5m.high >= tp_price
            else:
                tp_price = self.round_price(symbol, leg.avg_price * (1.0 - self.strategy_params.tp_mid_pct))
                hit = candle_1m_or_5m.low <= tp_price

            if hit:
                return OrderIntent(
                    symbol=symbol,
                    side=side,
                    action=OrderAction.CLOSE_TP,
                    qty=leg.qty,
                    limit_price=tp_price,
                    is_maker=True,
                    target_layer=leg.layers,
                    reason=f"Fixed TP L{leg.layers} {side.value} hit at {tp_price:.4f}",
                )
            return None

        # Layers 4-6: Breakeven escape TP covering roundtrip maker fees + funding + extra buffer
        roundtrip_fees = 2.0 * exchange_cfg.maker_fee_rate * leg.avg_price * leg.qty
        total_cost = roundtrip_fees + abs(leg.accumulated_funding)
        cost_per_unit = total_cost / leg.qty
        extra_per_unit = leg.avg_price * self.strategy_params.tp_heavy_extra_pct

        if side == Side.LONG:
            raw_tp = leg.avg_price + cost_per_unit + extra_per_unit
            tp_price = self.round_price(symbol, raw_tp)
            hit = candle_1m_or_5m.high >= tp_price
        else:
            raw_tp = leg.avg_price - cost_per_unit - extra_per_unit
            tp_price = self.round_price(symbol, raw_tp)
            hit = candle_1m_or_5m.low <= tp_price

        if hit:
            return OrderIntent(
                symbol=symbol,
                side=side,
                action=OrderAction.CLOSE_TP,
                qty=leg.qty,
                limit_price=tp_price,
                is_maker=True,
                target_layer=leg.layers,
                reason=f"Escape TP L{leg.layers} {side.value} hit at {tp_price:.4f}",
            )
        return None
