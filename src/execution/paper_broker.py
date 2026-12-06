"""Virtual Hedge-Mode paper trading broker with AI Review Gate and Bybit WS stream."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

import websockets

from src.ai.gate import AIReviewGate
from src.core.indicators import classify_regime_1h, compute_snapshot, is_macro_bull_4h
from src.core.risk import RiskManager
from src.core.strategy import AdaptiveHedgeMartingaleStrategy
from src.core.structure import analyze_market_structure
from src.data.bybit_fetcher import BybitDataFetcher
from src.data.news_fetcher import NewsFetcher
from src.data.synthetic import resample_candles
from src.models import (
    AppConfig,
    Candle,
    MarketContext,
    MarketRegime,
    OrderAction,
    OrderIntent,
    PositionLeg,
    Side,
    StructureSnapshot,
    SymbolPositions,
    TradeRecord,
    utc_now_ms,
)

logger = logging.getLogger(__name__)

BYBIT_PUBLIC_LINEAR_WS = "wss://stream.bybit.com/v5/public/linear"
EIGHT_HOURS_MS = 8 * 3_600_000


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


class PaperBroker:
    """Async Hedge-Mode paper trading engine with AI Review Gate and WebSocket support."""

    def __init__(
        self,
        config: AppConfig,
        ai_gate: AIReviewGate | None = None,
        news_fetcher: NewsFetcher | None = None,
        state_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.ai_gate = ai_gate
        self.news_fetcher = news_fetcher
        self.state_path = Path(state_path) if state_path is not None else None

        self.strategy = AdaptiveHedgeMartingaleStrategy(config)
        self.risk_manager = RiskManager(config)

        ps_cfg = config.risk.profit_sweep
        self.profit_sweep_enabled: bool = bool(ps_cfg.enabled)
        self.wallet_unit: float = (
            float(ps_cfg.wallet_unit) if self.profit_sweep_enabled else float(config.risk.initial_capital)
        )
        self.cash: float = self.wallet_unit
        self.peak_equity: float = self.cash
        self.vault_swept_total: float = 0.0
        self.sweep_count: int = 0
        self.blowup_count: int = 0
        self.total_capital_injected: float = self.wallet_unit if self.profit_sweep_enabled else 0.0
        self.positions: dict[str, SymbolPositions] = {
            sym: SymbolPositions.empty(sym) for sym in config.symbols
        }
        self.mark_prices: dict[str, float] = {}
        self.trades: list[TradeRecord] = []

        self.candles_1m: dict[str, list[Candle]] = {sym: [] for sym in config.symbols}
        self.candles_5m: dict[str, list[Candle]] = {sym: [] for sym in config.symbols}
        self.candles_15m: dict[str, list[Candle]] = {sym: [] for sym in config.symbols}
        self.candles_1h: dict[str, list[Candle]] = {sym: [] for sym in config.symbols}
        self.candles_4h: dict[str, list[Candle]] = {sym: [] for sym in config.symbols}
        self._structure_cache: dict[str, tuple[tuple[int, int, int, int], StructureSnapshot | None]] = {}

        self.funding_rates: dict[str, float] = {sym: 0.0 for sym in config.symbols}
        self._last_funding_bucket: dict[str, int] = {}
        self._open_interest_history: dict[str, list[tuple[int, float]]] = {
            sym: [] for sym in config.symbols
        }

        self.liquidations: int = 0
        self.circuit_breakers: int = 0
        self.partial_unwind_count: int = 0
        self.total_fees_paid: float = 0.0
        self.total_funding_paid: float = 0.0

        self._stop_event = asyncio.Event()

        if self.state_path is not None and self.state_path.exists():
            self.load_state(self.state_path)

    def stop(self) -> None:
        """Signal any running WebSocket loop to stop cleanly."""
        self._stop_event.set()

    def unrealized_pnl_total(self) -> float:
        total = 0.0
        for sym, pos in self.positions.items():
            px = self.mark_prices.get(sym, 0.0)
            if px <= 0.0:
                continue
            total += pos.long_leg.unrealized_pnl(px)
            total += pos.short_leg.unrealized_pnl(px)
        return total

    def total_equity(self) -> float:
        return self.cash + self.unrealized_pnl_total()

    def _any_leg_open(self) -> bool:
        return any(
            pos.long_leg.is_open or pos.short_leg.is_open
            for pos in self.positions.values()
        )

    def _check_profit_sweep_when_flat(self) -> None:
        if not self.profit_sweep_enabled or self._any_leg_open():
            return
        ps_cfg = self.config.risk.profit_sweep
        if self.cash >= ps_cfg.sweep_target:
            swept = self.cash - self.wallet_unit
            self.vault_swept_total += swept
            self.cash = self.wallet_unit
            self.sweep_count += 1
            self._cb_anchor_equity = self.wallet_unit
            logger.info(
                "[PROFIT SWEEP #%d] Swept $%.2f to Safe Vault (Vault Total: $%.2f, Wallet reset to $%.2f)",
                self.sweep_count,
                swept,
                self.vault_swept_total,
                self.wallet_unit,
            )
        elif self.cash <= self.wallet_unit * ps_cfg.blowup_floor_pct:
            self.blowup_count += 1
            if ps_cfg.auto_refill_on_blowup:
                refill = max(0.0, self.wallet_unit - max(self.cash, 0.0))
                self.total_capital_injected += refill
                self.cash = self.wallet_unit
                self._cb_anchor_equity = self.wallet_unit
                logger.warning(
                    "[BLOWUP REFILL #%d] Sub-account refilled by $%.2f (Total Injected: $%.2f)",
                    self.blowup_count,
                    refill,
                    self.total_capital_injected,
                )

    def net_profit(self) -> float:
        if not self.profit_sweep_enabled:
            return self.total_equity() - float(self.config.risk.initial_capital)
        return self.vault_swept_total + self.total_equity() - self.total_capital_injected

    def update_funding_rate(self, symbol: str, rate: float) -> None:
        self.funding_rates[symbol] = float(rate)

    def update_open_interest(self, symbol: str, timestamp_ms: int, open_interest: float) -> None:
        hist = self._open_interest_history.setdefault(symbol, [])
        hist.append((timestamp_ms, float(open_interest)))
        if len(hist) > 500:
            del hist[:-500]

    def _ensure_symbol(self, symbol: str) -> None:
        if symbol not in self.config.symbols:
            raise KeyError(f"Unknown symbol '{symbol}' in AppConfig.symbols")
        if symbol not in self.positions:
            self.positions[symbol] = SymbolPositions.empty(symbol)
            self.candles_1m[symbol] = []
            self.candles_5m[symbol] = []
            self.candles_15m[symbol] = []
            self.candles_1h[symbol] = []
            self.candles_4h[symbol] = []
            self.funding_rates[symbol] = 0.0
            self._open_interest_history[symbol] = []

    def _append_candle(self, buf: list[Candle], candle: Candle, max_len: int = 2000) -> None:
        if buf and buf[-1].timestamp == candle.timestamp:
            buf[-1] = candle
        elif not buf or candle.timestamp > buf[-1].timestamp:
            buf.append(candle)
        else:
            by_ts = {c.timestamp: c for c in buf}
            by_ts[candle.timestamp] = candle
            buf[:] = [by_ts[ts] for ts in sorted(by_ts)]
        if len(buf) > max_len:
            del buf[:-max_len]

    def apply_funding(
        self,
        symbol: str,
        rate: float,
        timestamp_ms: int,
    ) -> float:
        """Apply a funding rate settlement to open legs for ``symbol``."""
        self._ensure_symbol(symbol)
        pos = self.positions[symbol]
        px = self.mark_prices.get(symbol, 0.0)
        if px <= 0.0:
            return 0.0

        net_pnl = 0.0
        for leg in (pos.long_leg, pos.short_leg):
            if not leg.is_open:
                continue
            notional = leg.notional(px)
            pnl = -notional * rate if leg.side == Side.LONG else notional * rate
            self.cash += pnl
            leg.accumulated_funding += pnl
            self.total_funding_paid -= pnl
            net_pnl += pnl

        self._last_funding_bucket[symbol] = timestamp_ms // EIGHT_HOURS_MS
        return net_pnl

    def _check_funding_boundary(self, symbol: str, timestamp_ms: int) -> None:
        bucket = timestamp_ms // EIGHT_HOURS_MS
        prev_bucket = self._last_funding_bucket.get(symbol)
        if prev_bucket is None:
            self._last_funding_bucket[symbol] = bucket
            return
        if bucket > prev_bucket:
            rate = self.funding_rates.get(symbol, 0.0)
            self.apply_funding(symbol, rate, timestamp_ms)

    def _execute_open(
        self,
        symbol: str,
        leg: PositionLeg,
        intent: OrderIntent,
        exec_price: float,
        ts: int,
    ) -> TradeRecord | None:
        fee_rate = (
            self.config.exchange.maker_fee_rate
            if intent.is_maker
            else self.config.exchange.taker_fee_rate
        )
        notional = intent.qty * exec_price
        fee = notional * fee_rate
        self.cash -= fee
        self.total_fees_paid += fee

        prev_qty = leg.qty
        new_qty = prev_qty + intent.qty
        if new_qty <= 0.0:
            return None

        leg.avg_price = (leg.avg_price * prev_qty + exec_price * intent.qty) / new_qty
        leg.qty = new_qty
        leg.layers += 1
        leg.last_entry_price = exec_price
        leg.last_entry_qty = intent.qty
        leg.accumulated_fees += fee
        if leg.first_entry_time_ms is None:
            leg.first_entry_time_ms = ts
        leg.trailing_active = False
        leg.trailing_extreme_price = None

        record = TradeRecord(
            timestamp_ms=ts,
            symbol=symbol,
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
        self.trades.append(record)
        return record

    def _execute_close(
        self,
        symbol: str,
        leg: PositionLeg,
        close_qty: float,
        exec_price: float,
        action: OrderAction,
        is_maker: bool,
        ts: int,
        reason: str,
    ) -> tuple[float, TradeRecord | None]:
        if not leg.is_open or close_qty <= 0.0:
            return 0.0, None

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
        self.cash += realized_pnl - fee
        self.total_fees_paid += fee

        frac = actual_qty / leg.qty if leg.qty > 0.0 else 1.0
        closed_funding = leg.accumulated_funding * frac

        record = TradeRecord(
            timestamp_ms=ts,
            symbol=symbol,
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
        self.trades.append(record)

        if actual_qty >= leg.qty - 1e-12:
            _reset_leg(leg)
        else:
            leg.qty -= actual_qty
            leg.accumulated_funding *= max(0.0, 1.0 - frac)
            leg.accumulated_fees *= max(0.0, 1.0 - frac)

        return realized_pnl, record

    def _compute_oi_change_pct(self, symbol: str, now_ms: int, lookback_ms: int) -> float | None:
        hist = self._open_interest_history.get(symbol, [])
        if len(hist) < 2:
            return None
        latest_ts, latest_oi = hist[-1]
        if latest_oi <= 0.0:
            return None
        target_ts = now_ms - lookback_ms
        ref_oi: float | None = None
        for ts, oi in hist:
            if ts <= target_ts:
                ref_oi = oi
        if ref_oi is None:
            ref_oi = hist[0][1]
        if ref_oi <= 0.0:
            return None
        return round(((latest_oi - ref_oi) / ref_oi) * 100.0, 4)

    def _get_structure(self, symbol: str) -> StructureSnapshot | None:
        c1h = self.candles_1h[symbol]
        c4h = self.candles_4h[symbol]
        key = (
            len(c1h),
            c1h[-1].timestamp if c1h else 0,
            len(c4h),
            c4h[-1].timestamp if c4h else 0,
        )
        cached = self._structure_cache.get(symbol)
        if cached is not None and cached[0] == key:
            return cached[1]
        snap = analyze_market_structure(
            c1h[-180:] if len(c1h) > 180 else c1h,
            c4h[-120:] if len(c4h) > 120 else c4h,
            self.config.strategy,
        )
        self._structure_cache[symbol] = (key, snap)
        return snap

    def build_market_context(
        self,
        symbol: str,
        timestamp_ms: int,
        regime_1h: MarketRegime,
        intent: OrderIntent | None = None,
        derivatives_data: dict[str, Any] | None = None,
        news_headlines: list[str] | None = None,
    ) -> MarketContext:
        """Build a full 4-source MarketContext for the AI Review Gate."""
        self._ensure_symbol(symbol)
        params = self.config.strategy

        timeframe_summary: dict[str, dict[str, Any]] = {}
        for tf_name, candles in (
            ("5m", self.candles_5m[symbol]),
            ("15m", self.candles_15m[symbol]),
            ("1h", self.candles_1h[symbol]),
            ("4h", self.candles_4h[symbol]),
        ):
            snap = compute_snapshot(candles, params)
            if snap is not None and candles:
                last_c = candles[-1]
                vol_ratio = (
                    last_c.volume / snap.volume_sma
                    if snap.volume_sma is not None and snap.volume_sma > 0.0
                    else 1.0
                )
                timeframe_summary[tf_name] = {
                    "close": last_c.close,
                    "ema_fast": snap.ema_fast,
                    "ema_slow": snap.ema_slow,
                    "ema_macro": snap.ema_macro,
                    "atr": snap.atr,
                    "rsi": snap.rsi,
                    "adx": snap.adx,
                    "volume_ratio": round(vol_ratio, 3),
                }

        structure = self._get_structure(symbol)
        if structure is not None:
            timeframe_summary["structure"] = structure.as_dict()

        px = self.mark_prices.get(symbol, 0.0)
        if px <= 0.0 and self.candles_5m[symbol]:
            px = self.candles_5m[symbol][-1].close

        pos = self.positions[symbol]
        equity = max(self.total_equity(), 1e-9)
        long_notional = pos.long_leg.notional(px) if px > 0 else 0.0
        short_notional = pos.short_leg.notional(px) if px > 0 else 0.0
        sym_margin = (long_notional + short_notional) / max(self.config.exchange.leverage, 1)

        def _u_pct(leg: PositionLeg) -> float:
            if not leg.is_open or leg.avg_price <= 0.0 or px <= 0.0:
                return 0.0
            return round((leg.unrealized_pnl(px) / (leg.avg_price * leg.qty)) * 100.0, 4)

        hedge_ratio = 0.0
        if max(long_notional, short_notional) > 0.0:
            hedge_ratio = round(min(long_notional, short_notional) / max(long_notional, short_notional), 4)

        position_state = {
            "long_layers": pos.long_leg.layers,
            "long_qty": pos.long_leg.qty,
            "long_avg_price": pos.long_leg.avg_price,
            "long_unrealized_pnl_pct": _u_pct(pos.long_leg),
            "short_layers": pos.short_leg.layers,
            "short_qty": pos.short_leg.qty,
            "short_avg_price": pos.short_leg.avg_price,
            "short_unrealized_pnl_pct": _u_pct(pos.short_leg),
            "hedge_ratio": hedge_ratio,
            "account_margin_usage_pct": round((sym_margin / equity) * 100.0, 4),
        }

        c5 = self.candles_5m[symbol]
        snap5 = compute_snapshot(c5, params)
        vol_spike = False
        if c5 and snap5 is not None and snap5.atr > 0.0:
            vol_spike = (c5[-1].high - c5[-1].low) > (3.5 * snap5.atr)

        deriv: dict[str, Any] = {
            "funding_rate": self.funding_rates.get(symbol, 0.0),
            "oi_change_1h_pct": self._compute_oi_change_pct(symbol, timestamp_ms, 3_600_000),
            "oi_change_4h_pct": self._compute_oi_change_pct(symbol, timestamp_ms, 14_400_000),
            "volatility_spike": vol_spike,
        }
        if derivatives_data:
            deriv.update(derivatives_data)

        headlines: list[str]
        if news_headlines is not None:
            headlines = list(news_headlines)
        elif self.news_fetcher is not None:
            try:
                base_coin = symbol.replace("USDT", "").replace("USDC", "")
                headlines = self.news_fetcher.fetch_headlines(limit=6, currencies=[base_coin])
            except Exception as exc:
                logger.warning("News fetch error in PaperBroker: %s", exc)
                headlines = []
        else:
            headlines = []

        return MarketContext(
            symbol=symbol,
            timestamp_ms=timestamp_ms,
            current_price=px,
            regime_1h=regime_1h,
            timeframe_summary=timeframe_summary,
            position_state=position_state,
            derivatives_data=deriv,
            news_headlines=headlines,
            proposed_order=intent.model_dump(mode="json") if intent is not None else {},
        )

    def _evaluate_shadow_counterfactuals(self, symbol: str, price: float, ts: int) -> None:
        if self.ai_gate is not None and self.ai_gate.shadow_logger is not None:
            self.ai_gate.shadow_logger.evaluate_counterfactuals(
                symbol=symbol,
                current_price=price,
                timestamp_ms=ts,
            )

    def _check_account_risk(self, ts: int) -> list[TradeRecord]:
        executed: list[TradeRecord] = []
        was_in_cooldown = self.risk_manager.is_in_cooldown(ts)
        had_cooldown = self.risk_manager.has_pending_cooldown()
        u_pnl = self.unrealized_pnl_total()
        equity = self.cash + u_pnl
        self.peak_equity = max(self.peak_equity, equity)
        cb_anchor = getattr(self, "_cb_anchor_equity", self.peak_equity)

        if self.risk_manager.check_circuit_breaker(equity, cb_anchor, u_pnl, ts):
            if not was_in_cooldown:
                self.circuit_breakers += 1
            for sym, pos in self.positions.items():
                px = self.mark_prices.get(sym, 0.0)
                if px <= 0.0:
                    continue
                for leg in (pos.long_leg, pos.short_leg):
                    if leg.is_open:
                        _, rec = self._execute_close(
                            sym,
                            leg,
                            leg.qty,
                            px,
                            OrderAction.CIRCUIT_BREAKER,
                            False,
                            ts,
                            f"Paper circuit breaker at equity={equity:.2f}",
                        )
                        if rec is not None:
                            executed.append(rec)
        elif had_cooldown:
            self._cb_anchor_equity = max(equity, 1e-9)
        else:
            self._cb_anchor_equity = max(cb_anchor, equity)

        for sym, pos in self.positions.items():
            px = self.mark_prices.get(sym, 0.0)
            if px <= 0.0:
                continue
            for leg in (pos.long_leg, pos.short_leg):
                if leg.is_open and self.risk_manager.check_time_exit(leg, ts):
                    _, rec = self._execute_close(
                        sym,
                        leg,
                        leg.qty,
                        px,
                        OrderAction.TIME_EXIT,
                        False,
                        ts,
                        f"Paper time exit exceeded {self.config.risk.max_hold_hours}h",
                    )
                    if rec is not None:
                        executed.append(rec)

        return executed

    async def on_1m_tick(self, symbol: str, candle_1m: Candle) -> list[TradeRecord]:
        """Process a 1m tick/bar: funding, liquidation, risk exits, and intra-bar TP + unwind."""
        self._ensure_symbol(symbol)
        self._append_candle(self.candles_1m[symbol], candle_1m)
        self.mark_prices[symbol] = candle_1m.close
        ts = candle_1m.timestamp

        executed: list[TradeRecord] = []
        self._evaluate_shadow_counterfactuals(symbol, candle_1m.close, ts)
        self._check_funding_boundary(symbol, ts)

        # MMR liquidation check (cross vs isolated)
        lev = float(max(self.config.exchange.leverage, 1))
        mmr = float(self.config.exchange.maintenance_margin_rate)
        pos = self.positions[symbol]
        if self.config.exchange.margin_mode == "cross":
            worst_upnl = 0.0
            total_maint = 0.0
            has_open = False
            for sym_k, sym_pos in self.positions.items():
                for leg in (sym_pos.long_leg, sym_pos.short_leg):
                    if not leg.is_open or leg.avg_price <= 0.0:
                        continue
                    has_open = True
                    if sym_k == symbol:
                        px_k = candle_1m.low if leg.side == Side.LONG else candle_1m.high
                    else:
                        px_k = self.mark_prices.get(sym_k, leg.avg_price)
                    worst_upnl += leg.unrealized_pnl(px_k)
                    total_maint += leg.qty * px_k * mmr
            if has_open and (self.cash + worst_upnl) <= total_maint:
                for sym_k, sym_pos in self.positions.items():
                    for leg in (sym_pos.long_leg, sym_pos.short_leg):
                        if not leg.is_open:
                            continue
                        px_k = (
                            (candle_1m.low if leg.side == Side.LONG else candle_1m.high)
                            if sym_k == symbol
                            else self.mark_prices.get(sym_k, leg.avg_price)
                        )
                        self.liquidations += 1
                        _, rec = self._execute_close(
                            sym_k,
                            leg,
                            leg.qty,
                            max(px_k, 1e-6),
                            OrderAction.CIRCUIT_BREAKER,
                            False,
                            ts,
                            f"Paper Cross MMR Liquidation {leg.side.value} L{leg.layers}",
                        )
                        if rec is not None:
                            executed.append(rec)
                if self.profit_sweep_enabled:
                    self.blowup_count += 1
                    if self.config.risk.profit_sweep.auto_refill_on_blowup:
                        self.cash = max(self.cash, 0.0)
                        refill = max(0.0, self.wallet_unit - self.cash)
                        self.total_capital_injected += refill
                        self.cash = self.wallet_unit
                        self._cb_anchor_equity = self.wallet_unit
                        logger.warning(
                            "[BLOWUP REFILL #%d] Liquidated; refilled $%.2f (Total Injected: $%.2f)",
                            self.blowup_count,
                            refill,
                            self.total_capital_injected,
                        )
        else:
            for leg in (pos.long_leg, pos.short_leg):
                if not leg.is_open or leg.avg_price <= 0.0:
                    continue
                if leg.side == Side.LONG:
                    liq_price = leg.avg_price * (1.0 - 1.0 / lev) / max(1.0 - mmr, 1e-6)
                    if candle_1m.low <= liq_price:
                        self.liquidations += 1
                        _, rec = self._execute_close(
                            symbol,
                            leg,
                            leg.qty,
                            max(liq_price, 1e-6),
                            OrderAction.CIRCUIT_BREAKER,
                            False,
                            ts,
                            f"Paper MMR Liquidation LONG L{leg.layers}",
                        )
                        if rec is not None:
                            executed.append(rec)
                else:
                    liq_price = leg.avg_price * (1.0 + 1.0 / lev) / (1.0 + mmr)
                    if candle_1m.high >= liq_price:
                        self.liquidations += 1
                        _, rec = self._execute_close(
                            symbol,
                            leg,
                            leg.qty,
                            liq_price,
                            OrderAction.CIRCUIT_BREAKER,
                            False,
                            ts,
                            f"Paper MMR Liquidation SHORT L{leg.layers}",
                        )
                        if rec is not None:
                            executed.append(rec)

        executed.extend(self._check_account_risk(ts))

        # Keep 5m buffer synced if no external 5m feed was supplied
        if not self.candles_5m[symbol] and len(self.candles_1m[symbol]) >= 5:
            self.candles_5m[symbol] = resample_candles(self.candles_1m[symbol], 5, drop_incomplete=True)

        snap_5m = compute_snapshot(self.candles_5m[symbol], self.config.strategy)
        if snap_5m is not None:
            for leg in (pos.long_leg, pos.short_leg):
                if not leg.is_open:
                    continue
                exit_intent = self.strategy.evaluate_exit(
                    symbol, leg, candle_1m, snap_5m, self.config.exchange
                )
                if exit_intent is None:
                    continue

                exec_px = (
                    exit_intent.limit_price
                    if exit_intent.limit_price is not None and exit_intent.limit_price > 0.0
                    else candle_1m.close
                )
                realized, close_rec = self._execute_close(
                    symbol,
                    leg,
                    exit_intent.qty,
                    exec_px,
                    exit_intent.action,
                    exit_intent.is_maker,
                    ts,
                    exit_intent.reason,
                )
                if close_rec is not None:
                    executed.append(close_rec)

                if realized > 0.0:
                    opp_leg = pos.opposite_leg(leg.side)
                    unwind_intent = self.risk_manager.compute_partial_unwind(
                        realized, opp_leg, exec_px, symbol
                    )
                    if unwind_intent is not None:
                        unwind_px = (
                            unwind_intent.limit_price
                            if unwind_intent.limit_price is not None
                            and unwind_intent.limit_price > 0.0
                            else exec_px
                        )
                        _, unwind_rec = self._execute_close(
                            symbol,
                            opp_leg,
                            unwind_intent.qty,
                            unwind_px,
                            unwind_intent.action,
                            unwind_intent.is_maker,
                            ts,
                            unwind_intent.reason,
                        )
                        if unwind_rec is not None:
                            executed.append(unwind_rec)
                            self.partial_unwind_count += 1

        self._check_profit_sweep_when_flat()
        self.peak_equity = max(self.peak_equity, self.total_equity())
        if self.state_path is not None:
            self.save_state(self.state_path)
        return executed

    async def on_5m_close(
        self,
        symbol: str,
        candles_5m: list[Candle] | None = None,
        candles_15m: list[Candle] | None = None,
        candles_1h: list[Candle] | None = None,
        candles_4h: list[Candle] | None = None,
        derivatives_data: dict[str, Any] | None = None,
        news_headlines: list[str] | None = None,
    ) -> list[TradeRecord]:
        """Evaluate 5m close entry & DCA rules, risk limits, and AI Review Gate."""
        self._ensure_symbol(symbol)

        if candles_5m is not None:
            self.candles_5m[symbol] = list(candles_5m)
        elif self.candles_1m[symbol]:
            self.candles_5m[symbol] = resample_candles(self.candles_1m[symbol], 5)

        if candles_15m is not None:
            self.candles_15m[symbol] = list(candles_15m)
        elif self.candles_1m[symbol]:
            self.candles_15m[symbol] = resample_candles(self.candles_1m[symbol], 15)

        if candles_1h is not None:
            self.candles_1h[symbol] = list(candles_1h)
        elif self.candles_1m[symbol]:
            self.candles_1h[symbol] = resample_candles(self.candles_1m[symbol], 60)

        if candles_4h is not None:
            self.candles_4h[symbol] = list(candles_4h)
        elif self.candles_1m[symbol]:
            self.candles_4h[symbol] = resample_candles(self.candles_1m[symbol], 240)

        c5 = self.candles_5m[symbol]
        if not c5:
            return []

        last_5m = c5[-1]
        ts = last_5m.timestamp
        self.mark_prices[symbol] = last_5m.close
        self._evaluate_shadow_counterfactuals(symbol, last_5m.close, ts)
        self._check_funding_boundary(symbol, ts)

        executed = self._check_account_risk(ts)
        if self.risk_manager.is_in_cooldown(ts):
            if self.state_path is not None:
                self.save_state(self.state_path)
            return executed

        snap_5m = compute_snapshot(c5, self.config.strategy)
        if snap_5m is None:
            return executed
        prev_snap_5m = (
            compute_snapshot(c5[:-1], self.config.strategy) if len(c5) >= 2 else None
        )
        regime_1h = classify_regime_1h(self.candles_1h[symbol], self.config.strategy)

        if self.ai_gate is not None:
            regime_ctx = self.build_market_context(
                symbol=symbol,
                timestamp_ms=ts,
                regime_1h=regime_1h,
                derivatives_data=derivatives_data,
                news_headlines=news_headlines,
            )
            active_regime = await self.ai_gate.refresh_regime_if_needed(symbol, regime_ctx)
        else:
            active_regime = regime_1h

        pos = self.positions[symbol]
        macro_bull_4h = is_macro_bull_4h(self.candles_4h[symbol], self.config.strategy)
        structure = self._get_structure(symbol)
        for leg in (pos.long_leg, pos.short_leg):
            equity_now = self.total_equity()
            allocated_eq = equity_now * self.config.symbols[symbol].allocation

            intent = self.strategy.evaluate_entry_and_dca(
                symbol=symbol,
                leg=leg,
                regime=active_regime,
                candles_5m=c5,
                snap_5m=snap_5m,
                prev_snap_5m=prev_snap_5m,
                allocated_equity=allocated_eq,
                macro_bull_4h=macro_bull_4h,
                structure=structure,
            )
            if intent is None:
                continue

            allowed, reject_reason = self.risk_manager.check_entry_limits(
                symbol, intent, self.positions, self.mark_prices, equity_now
            )
            if not allowed:
                logger.debug("Entry blocked by risk limits for %s: %s", symbol, reject_reason)
                continue

            if self.ai_gate is not None:
                entry_ctx = self.build_market_context(
                    symbol=symbol,
                    timestamp_ms=ts,
                    regime_1h=regime_1h,
                    intent=intent,
                    derivatives_data=derivatives_data,
                    news_headlines=news_headlines,
                )
                gated_intent, decision = await self.ai_gate.evaluate_order(intent, entry_ctx)
                if gated_intent is None:
                    logger.info(
                        "AI Gate vetoed %s %s L%d: %s",
                        symbol,
                        intent.side.value,
                        intent.target_layer,
                        decision.reason if decision else "rejected",
                    )
                    continue
                if gated_intent.qty != intent.qty:
                    rounded_qty = self.strategy.round_qty(symbol, gated_intent.qty)
                    if rounded_qty <= 0.0:
                        continue
                    intent = gated_intent.model_copy(update={"qty": rounded_qty})
                else:
                    intent = gated_intent

            fill_px = (
                intent.limit_price
                if intent.limit_price is not None and intent.limit_price > 0.0
                else last_5m.close
            )
            rec = self._execute_open(symbol, leg, intent, fill_px, ts)
            if rec is not None:
                executed.append(rec)

        self.peak_equity = max(self.peak_equity, self.total_equity())
        if self.state_path is not None:
            self.save_state(self.state_path)
        return executed

    def warmup_from_bybit(self, lookback_hours: int = 48) -> None:
        """Fetch recent historical candles via BybitDataFetcher to prime indicator buffers."""
        now_ms = utc_now_ms()
        start_ms = now_ms - lookback_hours * 3_600_000
        with BybitDataFetcher(testnet=self.config.exchange.testnet, graceful_fallback=True) as fetcher:
            for sym in self.config.symbols:
                for tf, target_map in (
                    ("1m", self.candles_1m),
                    ("5m", self.candles_5m),
                    ("15m", self.candles_15m),
                    ("1h", self.candles_1h),
                    ("4h", self.candles_4h),
                ):
                    tf_start = start_ms if tf in ("1m", "5m") else now_ms - max(lookback_hours, 240) * 3_600_000
                    candles = fetcher.fetch_klines(sym, tf, tf_start, now_ms)
                    if candles:
                        target_map[sym] = candles[-1000:]
                        self.mark_prices[sym] = candles[-1].close

    async def _handle_ws_message(self, raw_msg: str) -> None:
        data = json.loads(raw_msg)
        topic = data.get("topic")
        if not isinstance(topic, str):
            return

        if topic.startswith("tickers."):
            sym = topic.split(".", 1)[1]
            if sym in self.config.symbols and isinstance(data.get("data"), dict):
                tdata = data["data"]
                if "markPrice" in tdata:
                    self.mark_prices[sym] = float(tdata["markPrice"])
                elif "lastPrice" in tdata:
                    self.mark_prices[sym] = float(tdata["lastPrice"])
                if "fundingRate" in tdata:
                    self.update_funding_rate(sym, float(tdata["fundingRate"]))
                if "openInterest" in tdata:
                    self.update_open_interest(sym, utc_now_ms(), float(tdata["openInterest"]))
            return

        if topic.startswith("kline."):
            parts = topic.split(".")
            if len(parts) != 3:
                return
            _, interval_code, sym = parts
            if sym not in self.config.symbols:
                return
            items = data.get("data") or []
            for item in items:
                candle = Candle(
                    timestamp=int(item["start"]),
                    open=float(item["open"]),
                    high=float(item["high"]),
                    low=float(item["low"]),
                    close=float(item["close"]),
                    volume=float(item["volume"]),
                )
                is_confirm = bool(item.get("confirm", False))
                if interval_code == "1":
                    self.mark_prices[sym] = candle.close
                    if is_confirm:
                        await self.on_1m_tick(sym, candle)
                elif interval_code == "5":
                    self._append_candle(self.candles_5m[sym], candle)
                    if is_confirm:
                        await self.on_5m_close(sym, candles_5m=self.candles_5m[sym])
                elif interval_code == "15":
                    self._append_candle(self.candles_15m[sym], candle)
                elif interval_code == "60":
                    self._append_candle(self.candles_1h[sym], candle)
                elif interval_code == "240":
                    self._append_candle(self.candles_4h[sym], candle)

    async def run_bybit_ws(
        self,
        ws_url: str = BYBIT_PUBLIC_LINEAR_WS,
        duration_seconds: float | None = None,
        warmup: bool = True,
    ) -> None:
        """Run live paper trading loop connected to Bybit V5 public WebSocket."""
        self._stop_event.clear()
        if warmup:
            await asyncio.to_thread(self.warmup_from_bybit)

        topics: list[str] = []
        for sym in self.config.symbols:
            topics.extend(
                [
                    f"kline.1.{sym}",
                    f"kline.5.{sym}",
                    f"kline.15.{sym}",
                    f"kline.60.{sym}",
                    f"kline.240.{sym}",
                    f"tickers.{sym}",
                ]
            )

        deadline = (
            asyncio.get_running_loop().time() + duration_seconds
            if duration_seconds is not None
            else None
        )
        backoff = 1.0

        while not self._stop_event.is_set():
            if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                break
            try:
                async with websockets.connect(ws_url, ping_interval=20, ping_timeout=10) as ws:
                    await ws.send(json.dumps({"op": "subscribe", "args": topics}))
                    logger.info("Connected to Bybit public WS (%d topics)", len(topics))
                    backoff = 1.0

                    while not self._stop_event.is_set():
                        timeout = 1.0
                        if deadline is not None:
                            remaining = deadline - asyncio.get_running_loop().time()
                            if remaining <= 0:
                                self._stop_event.set()
                                break
                            timeout = min(timeout, remaining)
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                            if isinstance(raw, bytes):
                                raw = raw.decode("utf-8")
                            await self._handle_ws_message(raw)
                        except asyncio.TimeoutError:
                            continue
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                logger.warning("Bybit WS disconnected (%s); reconnecting in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)

    def save_state(self, path: str | Path) -> Path:
        """Persist current paper portfolio state to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cash": self.cash,
            "peak_equity": self.peak_equity,
            "vault_swept_total": self.vault_swept_total,
            "sweep_count": self.sweep_count,
            "blowup_count": self.blowup_count,
            "total_capital_injected": self.total_capital_injected,
            "mark_prices": self.mark_prices,
            "liquidations": self.liquidations,
            "circuit_breakers": self.circuit_breakers,
            "partial_unwind_count": self.partial_unwind_count,
            "total_fees_paid": self.total_fees_paid,
            "total_funding_paid": self.total_funding_paid,
            "positions": {sym: pos.model_dump(mode="json") for sym, pos in self.positions.items()},
            "trades": [t.model_dump(mode="json") for t in self.trades],
        }
        tmp_target = target.with_suffix(target.suffix + ".tmp")
        tmp_target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_target, target)
        return target

    def load_state(self, path: str | Path) -> None:
        """Restore paper portfolio state from a JSON snapshot."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.cash = float(raw.get("cash", self.cash))
        self.peak_equity = float(raw.get("peak_equity", self.cash))
        self.vault_swept_total = float(raw.get("vault_swept_total", self.vault_swept_total))
        self.sweep_count = int(raw.get("sweep_count", self.sweep_count))
        self.blowup_count = int(raw.get("blowup_count", self.blowup_count))
        self.total_capital_injected = float(raw.get("total_capital_injected", self.total_capital_injected))
        self.mark_prices = {k: float(v) for k, v in raw.get("mark_prices", {}).items()}
        self.liquidations = int(raw.get("liquidations", 0))
        self.circuit_breakers = int(raw.get("circuit_breakers", 0))
        self.partial_unwind_count = int(raw.get("partial_unwind_count", 0))
        self.total_fees_paid = float(raw.get("total_fees_paid", 0.0))
        self.total_funding_paid = float(raw.get("total_funding_paid", 0.0))
        for sym, pos_raw in raw.get("positions", {}).items():
            self.positions[sym] = SymbolPositions.model_validate(pos_raw)
        self.trades = [TradeRecord.model_validate(t) for t in raw.get("trades", [])]
