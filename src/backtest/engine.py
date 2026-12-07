"""1-minute precision Hedge-Mode backtest engine for Adaptive Hedge-Martingale."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from collections.abc import Coroutine
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from src.ai.gate import AIReviewGate
from src.ai.providers import MockAIReviewer
from src.core.indicators import (
    compute_adx,
    compute_atr,
    compute_bb_squeeze,
    compute_ema,
    compute_rsi,
    compute_volume_sma,
)
from src.core.risk import RiskManager
from src.core.strategy import AdaptiveHedgeMartingaleStrategy
from src.core.structure import analyze_market_structure
from src.data.synthetic import resample_candles
from src.models import (
    AppConfig,
    BacktestResult,
    Candle,
    IndicatorsSnapshot,
    MarketContext,
    MarketRegime,
    OrderAction,
    OrderIntent,
    PositionLeg,
    Side,
    StrategyParams,
    StructureSnapshot,
    SymbolPositions,
    TradeRecord,
)

logger = logging.getLogger(__name__)

ONE_MINUTE_MS = 60_000
FIVE_MINUTES_MS = 5 * ONE_MINUTE_MS
FIFTEEN_MINUTES_MS = 15 * ONE_MINUTE_MS
ONE_HOUR_MS = 60 * ONE_MINUTE_MS
FOUR_HOURS_MS = 240 * ONE_MINUTE_MS

T = TypeVar("T")


def _run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Execute a coroutine from synchronous backtest code safely."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


@dataclass
class _PrecomputedTF:
    """Precomputed causal indicator series for a single timeframe."""

    candles: list[Candle]
    close_times: list[int]
    snapshots: list[IndicatorsSnapshot | None]
    ema_fast: np.ndarray
    ema_slow: np.ndarray
    adx: np.ndarray


def _detect_base_interval_ms(candles: list[Candle]) -> int:
    """Most common spacing between consecutive input bars (1m data -> 60_000)."""
    if len(candles) < 2:
        return ONE_MINUTE_MS
    diffs: dict[int, int] = {}
    for a, b in zip(candles, candles[1:]):
        d = b.timestamp - a.timestamp
        if d > 0:
            diffs[d] = diffs.get(d, 0) + 1
    if not diffs:
        return ONE_MINUTE_MS
    return max(diffs.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def _precompute_tf(
    candles: list[Candle],
    tf_minutes: int,
    params: StrategyParams,
    base_ms: int = ONE_MINUTE_MS,
) -> _PrecomputedTF:
    """Precompute strictly causal indicators and snapshots for every bar index.

    ``base_ms`` is the spacing of the simulation clock (the input bars). A bar of
    this timeframe is "closed" on the clock tick of its LAST input bar, so 5m input
    data closes 5m bars on their own tick instead of one bar late.
    """
    tf_ms = tf_minutes * ONE_MINUTE_MS
    step = min(max(base_ms, ONE_MINUTE_MS), tf_ms)
    close_times = [c.timestamp + tf_ms - step for c in candles]

    if not candles:
        empty = np.empty(0, dtype=np.float64)
        return _PrecomputedTF(
            candles=[],
            close_times=[],
            snapshots=[],
            ema_fast=empty,
            ema_slow=empty,
            adx=empty,
        )

    ema_fast = compute_ema(candles, params.ema_fast)
    ema_slow = compute_ema(candles, params.ema_slow)
    ema_macro = compute_ema(candles, params.ema_macro)
    atr = compute_atr(candles, params.atr_period)
    rsi = compute_rsi(candles, params.rsi_period)
    adx = compute_adx(candles, params.adx_period)
    vol_sma = compute_volume_sma(candles, params.ema_fast)
    bb_squeeze_arr = (
        compute_bb_squeeze(
            candles,
            bb_period=20,
            lookback=params.bb_squeeze_lookback,
            percentile=params.bb_squeeze_percentile,
        )
        if params.bb_squeeze_filter_enabled
        else None
    )

    min_required = max(
        params.ema_fast,
        params.ema_slow,
        params.atr_period,
        params.rsi_period + 1,
        2 * params.adx_period,
    )

    snapshots: list[IndicatorsSnapshot | None] = []
    for i in range(len(candles)):
        if i + 1 < min_required:
            snapshots.append(None)
            continue

        ef = float(ema_fast[i])
        es = float(ema_slow[i])
        at = float(atr[i])
        rs = float(rsi[i])
        ax = float(adx[i])

        if not all(np.isfinite([ef, es, at, rs, ax])):
            snapshots.append(None)
            continue

        em: float | None = None
        if i + 1 >= params.ema_macro and np.isfinite(ema_macro[i]):
            em = float(ema_macro[i])

        vs: float | None = None
        if i + 1 >= params.ema_fast and np.isfinite(vol_sma[i]):
            vs = float(vol_sma[i])

        snapshots.append(
            IndicatorsSnapshot(
                ema_fast=ef,
                ema_slow=es,
                ema_macro=em,
                atr=at,
                rsi=rs,
                adx=ax,
                volume_sma=vs,
                bb_squeeze=bool(bb_squeeze_arr[i]) if bb_squeeze_arr is not None else False,
            )
        )

    return _PrecomputedTF(
        candles=candles,
        close_times=close_times,
        snapshots=snapshots,
        ema_fast=ema_fast,
        ema_slow=ema_slow,
        adx=adx,
    )


def _regime_at_1h_index(tf_1h: _PrecomputedTF, idx: int, params: StrategyParams) -> MarketRegime:
    """Equivalent to classify_regime_1h(candles_1h[:idx+1], params) in O(1)."""
    if idx < 0:
        return MarketRegime.RANGE
    min_required = max(params.ema_fast, params.ema_slow, 2 * params.adx_period)
    if idx + 1 < min_required:
        return MarketRegime.RANGE

    ef = float(tf_1h.ema_fast[idx])
    es = float(tf_1h.ema_slow[idx])
    ax = float(tf_1h.adx[idx])

    if not all(np.isfinite([ef, es, ax])):
        return MarketRegime.RANGE
    if ax < params.adx_trend_threshold:
        return MarketRegime.RANGE
    if ef > es:
        return MarketRegime.UPTREND
    if ef < es:
        return MarketRegime.DOWNTREND
    return MarketRegime.RANGE


def _is_macro_bull_4h_index(tf_4h: _PrecomputedTF, idx: int, params: StrategyParams) -> bool:
    """Equivalent to is_macro_bull_4h(candles_4h[:idx+1], params) in O(1)."""
    min_required = max(params.ema_fast, params.ema_slow)
    if idx < 0 or idx + 1 < min_required:
        return False
    ef = float(tf_4h.ema_fast[idx])
    es = float(tf_4h.ema_slow[idx])
    if not (np.isfinite(ef) and np.isfinite(es)) or es <= 0.0:
        return False
    return tf_4h.candles[idx].close > es and ef > es * 1.005


def _tf_summary_entry(
    tf: _PrecomputedTF,
    idx: int,
) -> dict[str, Any] | None:
    if idx < 0 or idx >= len(tf.candles):
        return None
    snap = tf.snapshots[idx]
    if snap is None:
        return None
    candle = tf.candles[idx]
    vol_ratio = (
        candle.volume / snap.volume_sma
        if snap.volume_sma is not None and snap.volume_sma > 0
        else 1.0
    )
    return {
        "close": candle.close,
        "ema_fast": snap.ema_fast,
        "ema_slow": snap.ema_slow,
        "ema_macro": snap.ema_macro,
        "atr": snap.atr,
        "rsi": snap.rsi,
        "adx": snap.adx,
        "volume_ratio": round(vol_ratio, 3),
    }


def _reset_leg(leg: PositionLeg) -> None:
    leg.layers = 0
    leg.qty = 0.0
    leg.avg_price = 0.0
    leg.last_entry_price = 0.0
    leg.last_entry_qty = 0.0
    leg.first_entry_time_ms = None
    leg.accumulated_funding = 0.0
    leg.accumulated_fees = 0.0
    leg.trailing_active = False
    leg.trailing_extreme_price = None


class HedgeBacktestEngine:
    """1-minute precision Hedge-Mode backtest engine for Adaptive Hedge-Martingale."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.strategy = AdaptiveHedgeMartingaleStrategy(config)
        self.risk_manager = RiskManager(config)

    def run(
        self,
        candles_1m_by_symbol: dict[str, list[Candle]],
        funding_by_symbol: dict[str, list[dict[str, Any]]] | None = None,
        use_ai_gate: bool = False,
        ai_gate: AIReviewGate | None = None,
        trade_start_ms: int | None = None,
    ) -> BacktestResult:
        """Run chronological 1m simulation across all configured symbols.

        ``trade_start_ms``: bars before this time only warm up indicators; no
        entries are placed and the equity curve / drawdown start here. Used by
        walk-forward testing so each out-of-sample window starts with warm
        indicators instead of a cold start.
        """
        self.risk_manager = RiskManager(self.config)
        initial_capital = float(self.config.risk.initial_capital)
        ps_cfg = self.config.risk.profit_sweep
        ps_enabled = bool(ps_cfg.enabled)
        base_wallet_unit = float(ps_cfg.wallet_unit) if ps_enabled else initial_capital
        wallet_unit = base_wallet_unit
        sweep_ratio = (
            float(ps_cfg.sweep_target) / max(base_wallet_unit, 1e-9)
            if ps_enabled
            else 2.0
        )
        current_sweep_target = float(ps_cfg.sweep_target) if ps_enabled else initial_capital * 2.0
        reserve_base = max(initial_capital, wallet_unit) if ps_enabled else initial_capital
        cash = wallet_unit if ps_enabled else initial_capital
        total_capital_injected = wallet_unit if ps_enabled else 0.0
        vault_swept_total = 0.0
        sweep_count = 0
        blowup_count = 0

        active_gate: AIReviewGate | None = None
        if use_ai_gate:
            active_gate = (
                ai_gate
                if ai_gate is not None
                else AIReviewGate(MockAIReviewer(), self.config.ai_gate)
            )

        # Normalize, validate, and resample candles per symbol
        candles_1m_map: dict[str, dict[int, Candle]] = {}
        tf_5m: dict[str, _PrecomputedTF] = {}
        tf_15m: dict[str, _PrecomputedTF] = {}
        tf_1h: dict[str, _PrecomputedTF] = {}
        tf_4h: dict[str, _PrecomputedTF] = {}
        funding_queues: dict[str, list[tuple[int, float]]] = {}
        funding_ptr: dict[str, int] = {}

        all_timestamps_set: set[int] = set()
        for symbol, raw_1m in candles_1m_by_symbol.items():
            if symbol not in self.config.symbols:
                raise KeyError(f"Unknown symbol '{symbol}' in AppConfig.symbols")
            ordered_1m = resample_candles(raw_1m, 1)
            if not ordered_1m:
                continue

            candles_1m_map[symbol] = {c.timestamp: c for c in ordered_1m}
            for c in ordered_1m:
                all_timestamps_set.add(c.timestamp)

            base_ms = _detect_base_interval_ms(ordered_1m)
            if base_ms > FIVE_MINUTES_MS:
                raise ValueError(
                    f"{symbol}: input bars are {base_ms // ONE_MINUTE_MS}m; the engine needs 1m or 5m data"
                )
            if base_ms != ONE_MINUTE_MS:
                logger.warning(
                    "%s: input bars are %dm, not 1m. Intrabar TP/liquidation precision is reduced.",
                    symbol,
                    base_ms // ONE_MINUTE_MS,
                )

            c5 = resample_candles(ordered_1m, 5, drop_incomplete=False)
            c15 = resample_candles(ordered_1m, 15, drop_incomplete=False)
            c1h = resample_candles(ordered_1m, 60, drop_incomplete=False)
            c4h = resample_candles(ordered_1m, 240, drop_incomplete=False)

            tf_5m[symbol] = _precompute_tf(c5, 5, self.config.strategy, base_ms)
            tf_15m[symbol] = _precompute_tf(c15, 15, self.config.strategy, base_ms)
            tf_1h[symbol] = _precompute_tf(c1h, 60, self.config.strategy, base_ms)
            tf_4h[symbol] = _precompute_tf(c4h, 240, self.config.strategy, base_ms)

            raw_funding = (funding_by_symbol or {}).get(symbol, [])
            parsed_funding = sorted(
                (int(item["timestamp_ms"]), float(item["funding_rate"]))
                for item in raw_funding
            )
            funding_queues[symbol] = parsed_funding
            funding_ptr[symbol] = 0

        symbols = list(candles_1m_map.keys())
        all_timestamps = sorted(all_timestamps_set)

        if not symbols or not all_timestamps:
            return BacktestResult(
                initial_capital=initial_capital,
                final_equity=initial_capital,
                total_return_pct=0.0,
                max_drawdown_pct=0.0,
                win_rate_pct=0.0,
                total_trades=0,
                closing_trades=0,
                liquidations=0,
                circuit_breakers=0,
                max_layer_reached=0,
                total_fees_paid=0.0,
                total_funding_paid=0.0,
                partial_unwind_count=0,
                trades=[],
                equity_curve=[],
                layer_distribution={},
            )

        positions: dict[str, SymbolPositions] = {
            sym: SymbolPositions.empty(sym) for sym in symbols
        }
        mark_prices: dict[str, float] = {
            sym: next(iter(candles_1m_map[sym].values())).close for sym in symbols
        }

        # Closed higher-timeframe bar pointers (-1 means no bar closed yet)
        idx_5m: dict[str, int] = {sym: -1 for sym in symbols}
        idx_15m: dict[str, int] = {sym: -1 for sym in symbols}
        idx_1h: dict[str, int] = {sym: -1 for sym in symbols}
        idx_4h: dict[str, int] = {sym: -1 for sym in symbols}
        structure_cache: dict[str, StructureSnapshot | None] = {sym: None for sym in symbols}

        trades: list[TradeRecord] = []
        equity_curve: list[tuple[int, float]] = []
        layer_distribution: dict[int, int] = {}

        peak_equity = reserve_base
        cb_anchor_equity = wallet_unit
        max_drawdown_pct = 0.0
        liquidations = 0
        circuit_breakers = 0
        max_layer_reached = 0
        total_fees_paid = 0.0
        total_funding_paid = 0.0
        partial_unwind_count = 0

        conservative = self.config.backtest.fill_model == "conservative"
        entry_timeout_ms = max(1, int(self.config.backtest.entry_fill_timeout_minutes)) * ONE_MINUTE_MS
        # Resting maker entry orders: (sym, side) -> dict(intent, placed_ts, prev_layers)
        pending_entries: dict[tuple[str, Side], dict[str, Any]] = {}
        entry_orders_placed = 0
        entry_orders_expired = 0
        tp_touch_no_fill = 0

        def total_unrealized_pnl() -> float:
            total = 0.0
            for sym in symbols:
                px = mark_prices[sym]
                pos = positions[sym]
                total += pos.long_leg.unrealized_pnl(px)
                total += pos.short_leg.unrealized_pnl(px)
            return total

        def any_leg_open() -> bool:
            return any(p.long_leg.is_open or p.short_leg.is_open for p in positions.values())

        def check_profit_sweep_when_flat() -> None:
            nonlocal cash, vault_swept_total, sweep_count, blowup_count, total_capital_injected, cb_anchor_equity
            nonlocal wallet_unit, current_sweep_target
            if not ps_enabled or any_leg_open():
                return
            if cash >= current_sweep_target:
                swept_profit = cash - wallet_unit
                if ps_cfg.compound_enabled:
                    max_wallet = base_wallet_unit * max(1.0, float(ps_cfg.compound_max_mult))
                    if ps_cfg.compound_mode == "step_10pct":
                        # First sweep all profit to vault, then resize wallet_unit to 10% of total net bankroll
                        vault_swept_total += swept_profit
                        net_bankroll = max(
                            base_wallet_unit,
                            reserve_base + vault_swept_total - (total_capital_injected - base_wallet_unit),
                        )
                        target_wallet = min(
                            max_wallet,
                            max(base_wallet_unit, net_bankroll * max(0.01, float(ps_cfg.compound_wallet_pct))),
                        )
                        # Fund wallet step-up from vault so total equity stays conserved
                        delta = target_wallet - wallet_unit
                        if delta > 0.0 and vault_swept_total >= delta:
                            vault_swept_total -= delta
                            wallet_unit = target_wallet
                        current_sweep_target = wallet_unit * sweep_ratio
                    elif ps_cfg.compound_mode == "ratchet_10pct":
                        # 90% permanent vault sweep + 10% continuous reinvest (capped at max_wallet if > 1x)
                        reinvest_rate = max(0.0, float(ps_cfg.compound_reinvest_pct))
                        raw_new_wallet = wallet_unit + swept_profit * reinvest_rate
                        new_wallet = min(max_wallet, raw_new_wallet) if ps_cfg.compound_max_mult > 0 else raw_new_wallet
                        reinvested = max(0.0, new_wallet - wallet_unit)
                        vault_swept_total += max(0.0, swept_profit - reinvested)
                        wallet_unit = new_wallet
                        current_sweep_target = wallet_unit * sweep_ratio
                    else:
                        new_wallet = min(
                            max_wallet,
                            wallet_unit + swept_profit * max(0.0, float(ps_cfg.compound_reinvest_pct)),
                        )
                        reinvested = max(0.0, new_wallet - wallet_unit)
                        vault_swept_total += max(0.0, swept_profit - reinvested)
                        wallet_unit = new_wallet
                        current_sweep_target = wallet_unit * sweep_ratio
                else:
                    vault_swept_total += swept_profit
                cash = wallet_unit
                sweep_count += 1
                cb_anchor_equity = wallet_unit
            elif cash <= wallet_unit * ps_cfg.blowup_floor_pct:
                blowup_count += 1
                if ps_cfg.auto_refill_on_blowup:
                    if ps_cfg.compound_enabled and ps_cfg.compound_reset_on_blowup:
                        if ps_cfg.compound_mode == "step_10pct":
                            net_bankroll = max(
                                base_wallet_unit,
                                reserve_base + vault_swept_total - (total_capital_injected - base_wallet_unit) - wallet_unit,
                            )
                            wallet_unit = max(
                                base_wallet_unit,
                                min(wallet_unit, net_bankroll * max(0.01, float(ps_cfg.compound_wallet_pct))),
                            )
                        elif ps_cfg.compound_mode == "ratchet_10pct":
                            # Half-excess step-down: 2000 -> 1500 -> 1250 -> 1125, never below base_wallet_unit ($1,000)
                            wallet_unit = max(
                                base_wallet_unit,
                                base_wallet_unit + (wallet_unit - base_wallet_unit) * 0.5,
                            )
                        else:
                            wallet_unit = base_wallet_unit
                        current_sweep_target = wallet_unit * sweep_ratio
                    total_capital_injected += max(0.0, wallet_unit - cash)
                    cash = wallet_unit
                    cb_anchor_equity = wallet_unit

        def execute_open(
            sym: str,
            leg: PositionLeg,
            intent: OrderIntent,
            exec_price: float,
            ts: int,
        ) -> None:
            nonlocal cash, total_fees_paid, max_layer_reached
            fee_rate = (
                self.config.exchange.maker_fee_rate
                if intent.is_maker
                else self.config.exchange.taker_fee_rate
            )
            notional = intent.qty * exec_price
            fee = notional * fee_rate
            cash -= fee
            total_fees_paid += fee

            prev_qty = leg.qty
            new_qty = prev_qty + intent.qty
            if new_qty <= 0.0:
                return

            leg.avg_price = (leg.avg_price * prev_qty + exec_price * intent.qty) / new_qty
            leg.qty = new_qty
            leg.layers += 1
            leg.last_entry_price = exec_price
            leg.last_entry_qty = intent.qty
            leg.accumulated_fees += fee
            if leg.first_entry_time_ms is None:
                leg.first_entry_time_ms = ts
            # Reset trailing state whenever a new layer changes avg_price
            leg.trailing_active = False
            leg.trailing_extreme_price = None

            max_layer_reached = max(max_layer_reached, leg.layers)
            layer_distribution[leg.layers] = layer_distribution.get(leg.layers, 0) + 1

            trades.append(
                TradeRecord(
                    timestamp_ms=ts,
                    symbol=sym,
                    side=leg.side,
                    action=OrderAction.OPEN_LAYER,
                    layer=leg.layers,
                    price=exec_price,
                    qty=intent.qty,
                    fee=fee,
                    realized_pnl=0.0,
                    funding_pnl=0.0,
                    reason=intent.reason,
                )
            )

        def execute_close(
            sym: str,
            leg: PositionLeg,
            close_qty: float,
            exec_price: float,
            action: OrderAction,
            is_maker: bool,
            ts: int,
            reason: str,
        ) -> float:
            nonlocal cash, total_fees_paid
            if not leg.is_open or close_qty <= 0.0:
                return 0.0

            actual_qty = min(close_qty, leg.qty)
            layer_before = leg.layers
            if leg.side == Side.LONG:
                realized_pnl = (exec_price - leg.avg_price) * actual_qty
            else:
                realized_pnl = (leg.avg_price - exec_price) * actual_qty

            fee_rate = (
                self.config.exchange.maker_fee_rate
                if is_maker
                else self.config.exchange.taker_fee_rate
            )
            fee = actual_qty * exec_price * fee_rate
            cash += realized_pnl - fee
            total_fees_paid += fee

            frac = actual_qty / leg.qty if leg.qty > 0.0 else 1.0
            closed_funding = leg.accumulated_funding * frac

            trades.append(
                TradeRecord(
                    timestamp_ms=ts,
                    symbol=sym,
                    side=leg.side,
                    action=action,
                    layer=layer_before,
                    price=exec_price,
                    qty=actual_qty,
                    fee=fee,
                    realized_pnl=realized_pnl,
                    funding_pnl=closed_funding,
                    reason=reason,
                )
            )

            if actual_qty >= leg.qty - 1e-12:
                _reset_leg(leg)
            else:
                leg.qty -= actual_qty
                leg.accumulated_funding *= max(0.0, 1.0 - frac)
                leg.accumulated_fees *= max(0.0, 1.0 - frac)

            return realized_pnl

        def build_context(
            sym: str,
            ts: int,
            regime_1h: MarketRegime,
            latest_funding: float,
            intent: OrderIntent | None = None,
        ) -> MarketContext:
            summary: dict[str, dict[str, Any]] = {}
            for name, tf_map, ptr_map in (
                ("5m", tf_5m, idx_5m),
                ("15m", tf_15m, idx_15m),
                ("1h", tf_1h, idx_1h),
                ("4h", tf_4h, idx_4h),
            ):
                entry = _tf_summary_entry(tf_map[sym], ptr_map[sym])
                if entry is not None:
                    summary[name] = entry
            if structure_cache[sym] is not None:
                summary["structure"] = structure_cache[sym].as_dict()

            pos = positions[sym]
            px = mark_prices[sym]
            equity_now = max(cash + total_unrealized_pnl(), 1e-9)
            long_notional = pos.long_leg.notional(px)
            short_notional = pos.short_leg.notional(px)
            sym_margin = (long_notional + short_notional) / max(self.config.exchange.leverage, 1)

            def _u_pct(leg: PositionLeg) -> float:
                if not leg.is_open or leg.avg_price <= 0.0:
                    return 0.0
                return (leg.unrealized_pnl(px) / (leg.avg_price * leg.qty)) * 100.0

            pos_state = {
                "long_layers": pos.long_leg.layers,
                "long_qty": pos.long_leg.qty,
                "long_avg_price": pos.long_leg.avg_price,
                "long_unrealized_pnl_pct": round(_u_pct(pos.long_leg), 4),
                "short_layers": pos.short_leg.layers,
                "short_qty": pos.short_leg.qty,
                "short_avg_price": pos.short_leg.avg_price,
                "short_unrealized_pnl_pct": round(_u_pct(pos.short_leg), 4),
                "account_margin_usage_pct": round((sym_margin / equity_now) * 100.0, 4),
            }

            c5_idx = idx_5m[sym]
            snap5 = tf_5m[sym].snapshots[c5_idx] if c5_idx >= 0 else None
            vol_spike = False
            if c5_idx >= 0 and snap5 is not None and snap5.atr > 0:
                c5 = tf_5m[sym].candles[c5_idx]
                vol_spike = (c5.high - c5.low) > (3.5 * snap5.atr)

            return MarketContext(
                symbol=sym,
                timestamp_ms=ts,
                current_price=px,
                regime_1h=regime_1h,
                timeframe_summary=summary,
                position_state=pos_state,
                derivatives_data={
                    "funding_rate": latest_funding,
                    "volatility_spike": vol_spike,
                },
                news_headlines=[],
                proposed_order=intent.model_dump(mode="json") if intent is not None else {},
            )

        # Chronological 1m simulation loop
        for ts in all_timestamps:
            closed_5m_symbols: list[str] = []

            # Advance closed timeframe indices & update current mark prices
            for sym in symbols:
                c1m = candles_1m_map[sym].get(ts)
                if c1m is not None:
                    mark_prices[sym] = c1m.close

                structure_dirty = False
                for tf_key, tf_map, ptr_map in (
                    ("5m", tf_5m, idx_5m),
                    ("15m", tf_15m, idx_15m),
                    ("1h", tf_1h, idx_1h),
                    ("4h", tf_4h, idx_4h),
                ):
                    tf_obj = tf_map[sym]
                    advanced = False
                    while (
                        ptr_map[sym] + 1 < len(tf_obj.close_times)
                        and tf_obj.close_times[ptr_map[sym] + 1] <= ts
                    ):
                        ptr_map[sym] += 1
                        advanced = True
                    if tf_key == "5m" and advanced:
                        closed_5m_symbols.append(sym)
                    elif tf_key in ("1h", "4h") and advanced:
                        structure_dirty = True

                if structure_dirty and idx_1h[sym] >= 0:
                    end_1h = idx_1h[sym] + 1
                    end_4h = idx_4h[sym] + 1 if idx_4h[sym] >= 0 else 0
                    c1h_slice = tf_1h[sym].candles[max(0, end_1h - 180) : end_1h]
                    c4h_slice = (
                        tf_4h[sym].candles[max(0, end_4h - 120) : end_4h]
                        if end_4h > 0
                        else []
                    )
                    structure_cache[sym] = analyze_market_structure(
                        c1h_slice, c4h_slice, self.config.strategy
                    )

            # 1. 8h Funding settlement
            for sym in symbols:
                q = funding_queues[sym]
                ptr = funding_ptr[sym]
                while ptr < len(q) and q[ptr][0] <= ts:
                    _, rate = q[ptr]
                    ptr += 1
                    pos = positions[sym]
                    px = mark_prices[sym]
                    for leg in (pos.long_leg, pos.short_leg):
                        if not leg.is_open:
                            continue
                        notional = leg.notional(px)
                        if leg.side == Side.LONG:
                            funding_pnl = -notional * rate
                        else:
                            funding_pnl = notional * rate
                        cash += funding_pnl
                        leg.accumulated_funding += funding_pnl
                        total_funding_paid -= funding_pnl
                funding_ptr[sym] = ptr

            # 2. MMR-based forced liquidation check (cross vs isolated)
            lev = float(max(self.config.exchange.leverage, 1))
            mmr = float(self.config.exchange.maintenance_margin_rate)
            if self.config.exchange.margin_mode == "cross":
                worst_upnl = 0.0
                total_maint_margin = 0.0
                has_open = False
                for sym in symbols:
                    c1m = candles_1m_map[sym].get(ts)
                    pos = positions[sym]
                    for leg in (pos.long_leg, pos.short_leg):
                        if not leg.is_open or leg.avg_price <= 0.0:
                            continue
                        has_open = True
                        if c1m is not None:
                            worst_px = c1m.low if leg.side == Side.LONG else c1m.high
                        else:
                            worst_px = mark_prices[sym]
                        worst_upnl += leg.unrealized_pnl(worst_px)
                        total_maint_margin += leg.qty * worst_px * mmr
                if has_open and (cash + worst_upnl) <= total_maint_margin:
                    for sym in symbols:
                        c1m = candles_1m_map[sym].get(ts)
                        pos = positions[sym]
                        for leg in (pos.long_leg, pos.short_leg):
                            if not leg.is_open:
                                continue
                            exec_px = (
                                (c1m.low if leg.side == Side.LONG else c1m.high)
                                if c1m is not None
                                else mark_prices[sym]
                            )
                            exec_px = max(exec_px, 1e-6)
                            liquidations += 1
                            execute_close(
                                sym,
                                leg,
                                leg.qty,
                                exec_px,
                                OrderAction.CIRCUIT_BREAKER,
                                False,
                                ts,
                                f"Cross MMR Liquidation {leg.side.value} L{leg.layers}: eq={cash + worst_upnl:.2f} <= mm={total_maint_margin:.2f}",
                            )
                    if ps_enabled:
                        blowup_count += 1
                        if ps_cfg.auto_refill_on_blowup:
                            cash = max(cash, 0.0)
                            total_capital_injected += max(0.0, wallet_unit - cash)
                            cash = wallet_unit
                            cb_anchor_equity = wallet_unit
            else:
                for sym in symbols:
                    c1m = candles_1m_map[sym].get(ts)
                    if c1m is None:
                        continue
                    pos = positions[sym]
                    for leg in (pos.long_leg, pos.short_leg):
                        if not leg.is_open or leg.avg_price <= 0.0:
                            continue
                        if leg.side == Side.LONG:
                            liq_price = leg.avg_price * (1.0 - 1.0 / lev) / max(1.0 - mmr, 1e-6)
                            if c1m.low <= liq_price:
                                exec_px = min(c1m.open, liq_price) if c1m.open < liq_price else liq_price
                                exec_px = max(exec_px, 1e-6)
                                liquidations += 1
                                execute_close(
                                    sym,
                                    leg,
                                    leg.qty,
                                    exec_px,
                                    OrderAction.CIRCUIT_BREAKER,
                                    False,
                                    ts,
                                    f"MMR Liquidation LONG L{leg.layers}: low={c1m.low:.4f} <= liq={liq_price:.4f}",
                                )
                        else:
                            liq_price = leg.avg_price * (1.0 + 1.0 / lev) / (1.0 + mmr)
                            if c1m.high >= liq_price:
                                exec_px = max(c1m.open, liq_price) if c1m.open > liq_price else liq_price
                                liquidations += 1
                                execute_close(
                                    sym,
                                    leg,
                                    leg.qty,
                                    exec_px,
                                    OrderAction.CIRCUIT_BREAKER,
                                    False,
                                    ts,
                                    f"MMR Liquidation SHORT L{leg.layers}: high={c1m.high:.4f} >= liq={liq_price:.4f}",
                                )

            # 3. Account-level Circuit Breaker check
            was_in_cooldown = self.risk_manager.is_in_cooldown(ts)
            had_cooldown = self.risk_manager.has_pending_cooldown()
            u_pnl = total_unrealized_pnl()
            total_equity = cash + u_pnl
            if self.risk_manager.check_circuit_breaker(total_equity, cb_anchor_equity, u_pnl, ts):
                if not was_in_cooldown:
                    circuit_breakers += 1
                pending_entries.clear()
                for sym in symbols:
                    pos = positions[sym]
                    px = mark_prices[sym]
                    for leg in (pos.long_leg, pos.short_leg):
                        if leg.is_open:
                            execute_close(
                                sym,
                                leg,
                                leg.qty,
                                px,
                                OrderAction.CIRCUIT_BREAKER,
                                False,
                                ts,
                                f"Account circuit breaker triggered at equity={total_equity:.2f}",
                            )
            elif had_cooldown:
                # Cooldown just expired; reset CB drawdown anchor to post-cooldown equity
                cb_anchor_equity = max(total_equity, 1e-9)
            else:
                cb_anchor_equity = max(cb_anchor_equity, total_equity)

            # 4. Time exit (max_hold_hours)
            for sym in symbols:
                pos = positions[sym]
                px = mark_prices[sym]
                for leg in (pos.long_leg, pos.short_leg):
                    if leg.is_open and self.risk_manager.check_time_exit(leg, ts):
                        execute_close(
                            sym,
                            leg,
                            leg.qty,
                            px,
                            OrderAction.TIME_EXIT,
                            False,
                            ts,
                            f"Time exit exceeded {self.config.risk.max_hold_hours}h",
                        )

            # 5. Intra-bar 1m Take Profit & Partial Unwind
            for sym in symbols:
                c1m = candles_1m_map[sym].get(ts)
                if c1m is None:
                    continue
                c5_idx = idx_5m[sym]
                snap_5m = tf_5m[sym].snapshots[c5_idx] if c5_idx >= 0 else None
                if snap_5m is None:
                    continue

                pos = positions[sym]
                for leg in (pos.long_leg, pos.short_leg):
                    if not leg.is_open:
                        continue
                    exit_intent = self.strategy.evaluate_exit(
                        sym, leg, c1m, snap_5m, self.config.exchange
                    )
                    if exit_intent is None:
                        continue
                    if (
                        conservative
                        and exit_intent.is_maker
                        and exit_intent.limit_price is not None
                        and exit_intent.limit_price > 0.0
                    ):
                        # A resting maker TP fills only if price trades THROUGH it;
                        # a bare touch leaves it unfilled (queue priority).
                        tp_px = exit_intent.limit_price
                        through = c1m.high > tp_px if leg.side == Side.LONG else c1m.low < tp_px
                        if not through:
                            tp_touch_no_fill += 1
                            continue

                    exec_px = (
                        exit_intent.limit_price
                        if exit_intent.limit_price is not None and exit_intent.limit_price > 0.0
                        else c1m.close
                    )
                    realized = execute_close(
                        sym,
                        leg,
                        exit_intent.qty,
                        exec_px,
                        exit_intent.action,
                        exit_intent.is_maker,
                        ts,
                        exit_intent.reason,
                    )
                    if realized > 0.0:
                        opp_leg = pos.opposite_leg(leg.side)
                        unwind_intent = self.risk_manager.compute_partial_unwind(
                            realized, opp_leg, exec_px, sym
                        )
                        if unwind_intent is not None:
                            unwind_px = (
                                unwind_intent.limit_price
                                if unwind_intent.limit_price is not None
                                and unwind_intent.limit_price > 0.0
                                else exec_px
                            )
                            execute_close(
                                sym,
                                opp_leg,
                                unwind_intent.qty,
                                unwind_px,
                                unwind_intent.action,
                                unwind_intent.is_maker,
                                ts,
                                unwind_intent.reason,
                            )
                            partial_unwind_count += 1

            # 5b. Resting maker entry orders (conservative fill model)
            if pending_entries:
                for key in list(pending_entries.keys()):
                    sym, side = key
                    order = pending_entries[key]
                    pos = positions[sym]
                    leg = pos.long_leg if side == Side.LONG else pos.short_leg
                    if leg.layers != order["prev_layers"]:
                        pending_entries.pop(key, None)
                        entry_orders_expired += 1
                        continue
                    if ts <= order["placed_ts"]:
                        continue
                    c1m = candles_1m_map[sym].get(ts)
                    intent_p: OrderIntent = order["intent"]
                    limit_px = float(intent_p.limit_price or 0.0)
                    filled = False
                    if c1m is not None and limit_px > 0.0:
                        filled = c1m.low < limit_px if side == Side.LONG else c1m.high > limit_px
                    if filled:
                        pending_entries.pop(key, None)
                        execute_open(sym, leg, intent_p, limit_px, ts)
                    elif ts - order["placed_ts"] >= entry_timeout_ms:
                        pending_entries.pop(key, None)
                        entry_orders_expired += 1

            check_profit_sweep_when_flat()

            # 6. Closed 5m bar boundaries -> Entry & DCA evaluation
            trading_live = trade_start_ms is None or ts >= trade_start_ms
            if trading_live and closed_5m_symbols and not self.risk_manager.is_in_cooldown(ts):
                for sym in closed_5m_symbols:
                    c5_idx = idx_5m[sym]
                    if c5_idx < 0:
                        continue
                    snap_5m = tf_5m[sym].snapshots[c5_idx]
                    if snap_5m is None:
                        continue
                    prev_snap_5m = tf_5m[sym].snapshots[c5_idx - 1] if c5_idx > 0 else None
                    regime_1h = _regime_at_1h_index(tf_1h[sym], idx_1h[sym], self.config.strategy)

                    latest_funding = 0.0
                    if funding_ptr[sym] > 0:
                        latest_funding = funding_queues[sym][funding_ptr[sym] - 1][1]

                    if active_gate is not None:
                        regime_ctx = build_context(sym, ts, regime_1h, latest_funding)
                        active_regime = _run_async(
                            active_gate.refresh_regime_if_needed(sym, regime_ctx)
                        )
                    else:
                        active_regime = regime_1h

                    pos = positions[sym]
                    recent_5m = tf_5m[sym].candles[c5_idx : c5_idx + 1]
                    macro_bull_4h = _is_macro_bull_4h_index(
                        tf_4h[sym], idx_4h[sym], self.config.strategy
                    )
                    for leg in (pos.long_leg, pos.short_leg):
                        if (sym, leg.side) in pending_entries:
                            continue
                        u_pnl_now = total_unrealized_pnl()
                        equity_now = cash + u_pnl_now
                        allocated_eq = equity_now * self.config.symbols[sym].allocation

                        intent = self.strategy.evaluate_entry_and_dca(
                            symbol=sym,
                            leg=leg,
                            regime=active_regime,
                            candles_5m=recent_5m,
                            snap_5m=snap_5m,
                            prev_snap_5m=prev_snap_5m,
                            allocated_equity=allocated_eq,
                            macro_bull_4h=macro_bull_4h,
                            structure=structure_cache[sym],
                        )
                        if intent is None:
                            continue

                        allowed, _ = self.risk_manager.check_entry_limits(
                            sym, intent, positions, mark_prices, equity_now
                        )
                        if not allowed:
                            continue

                        if active_gate is not None:
                            entry_ctx = build_context(sym, ts, regime_1h, latest_funding, intent)
                            gated_intent, _ = _run_async(
                                active_gate.evaluate_order(intent, entry_ctx)
                            )
                            if gated_intent is None:
                                continue
                            if gated_intent.qty != intent.qty:
                                rounded = self.strategy.round_qty(sym, gated_intent.qty)
                                if rounded <= 0.0:
                                    continue
                                intent = gated_intent.model_copy(update={"qty": rounded})
                            else:
                                intent = gated_intent

                        fill_px = (
                            intent.limit_price
                            if intent.limit_price is not None and intent.limit_price > 0.0
                            else mark_prices[sym]
                        )
                        entry_orders_placed += 1
                        if conservative and intent.is_maker:
                            pending_entries[(sym, leg.side)] = {
                                "intent": intent.model_copy(update={"limit_price": fill_px}),
                                "placed_ts": ts,
                                "prev_layers": leg.layers,
                            }
                        else:
                            execute_open(sym, leg, intent, fill_px, ts)

            # 7. Equity curve & drawdown update
            check_profit_sweep_when_flat()
            u_pnl_end = total_unrealized_pnl()
            if ps_enabled:
                equity_end = reserve_base + vault_swept_total + cash + u_pnl_end - total_capital_injected
            else:
                equity_end = cash + u_pnl_end
            if not trading_live:
                continue
            peak_equity = max(peak_equity, equity_end)
            if peak_equity > 0.0:
                dd_pct = ((peak_equity - equity_end) / peak_equity) * 100.0
                max_drawdown_pct = max(max_drawdown_pct, dd_pct)
            equity_curve.append((ts, equity_end))

        base_cap = reserve_base if ps_enabled else initial_capital
        final_equity = equity_curve[-1][1] if equity_curve else base_cap
        total_return_pct = (
            ((final_equity - base_cap) / base_cap) * 100.0
            if base_cap > 0.0
            else 0.0
        )

        # Partial unwinds realize losses on the opposite leg: they count as closes
        # (losing ones), otherwise the win rate hides every hedge-unwind loss.
        closing_actions = {
            OrderAction.CLOSE_TP,
            OrderAction.TIME_EXIT,
            OrderAction.CIRCUIT_BREAKER,
            OrderAction.PARTIAL_UNWIND,
        }
        closing_trade_list = [t for t in trades if t.action in closing_actions]
        winning_closes = sum(1 for t in closing_trade_list if t.realized_pnl > 0.0)
        win_rate_pct = (
            (winning_closes / len(closing_trade_list)) * 100.0
            if closing_trade_list
            else 0.0
        )

        return BacktestResult(
            initial_capital=base_cap,
            final_equity=final_equity,
            total_return_pct=total_return_pct,
            max_drawdown_pct=max_drawdown_pct,
            win_rate_pct=win_rate_pct,
            total_trades=len(trades),
            closing_trades=len(closing_trade_list),
            liquidations=liquidations,
            circuit_breakers=circuit_breakers,
            max_layer_reached=max_layer_reached,
            total_fees_paid=total_fees_paid,
            total_funding_paid=total_funding_paid,
            partial_unwind_count=partial_unwind_count,
            trades=trades,
            equity_curve=equity_curve,
            layer_distribution=dict(sorted(layer_distribution.items())),
            sweep_count=sweep_count,
            vault_swept_total=vault_swept_total,
            blowup_count=blowup_count,
            total_capital_injected=total_capital_injected,
            fill_model=self.config.backtest.fill_model,
            entry_orders_placed=entry_orders_placed,
            entry_orders_expired=entry_orders_expired,
            tp_touch_no_fill=tp_touch_no_fill,
        )
