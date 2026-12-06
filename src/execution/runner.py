"""Unified CLI runner for backtest, live paper trading, and live Bybit execution."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

from src.ai.gate import AIReviewGate
from src.ai.providers import MockAIReviewer, create_ai_reviewer
from src.backtest.engine import HedgeBacktestEngine
from src.backtest.live_report import append_live_trade, load_live_trades
from src.backtest.report import format_backtest_report, save_backtest_report
from src.core.indicators import classify_regime_1h, compute_snapshot, is_macro_bull_4h
from src.core.risk import RiskManager
from src.core.strategy import AdaptiveHedgeMartingaleStrategy
from src.core.structure import analyze_market_structure
from src.data.bybit_fetcher import BybitDataFetcher
from src.data.news_fetcher import NewsFetcher
from src.data.synthetic import (
    generate_synthetic_1m_candles,
    generate_synthetic_funding,
)
from src.execution.bybit_broker import BybitBrokerError, BybitLiveBroker
from src.execution.paper_broker import BYBIT_PUBLIC_LINEAR_WS, PaperBroker
from src.execution.telegram_notifier import TelegramNotifier
from src.models import (
    AppConfig,
    BacktestResult,
    Candle,
    ExchangeConfig,
    MarketContext,
    MarketRegime,
    OrderAction,
    OrderIntent,
    PositionLeg,
    Side,
    SymbolPositions,
    TradeRecord,
    utc_now_ms,
)

logger = logging.getLogger(__name__)

_DEFAULT_SYNTHETIC_PRICES: dict[str, float] = {
    "BTCUSDT": 42_000.0,
    "ETHUSDT": 2_400.0,
    "SOLUSDT": 100.0,
    "XRPUSDT": 0.60,
}


def _build_ai_gate(config: AppConfig, force_mock: bool = False) -> AIReviewGate | None:
    ai_mode = os.getenv("MONEYMAKER_AI_MODE", "").strip().lower()
    if ai_mode == "off" or not config.ai_gate.enabled:
        return None
    if force_mock or ai_mode == "local":
        return AIReviewGate(MockAIReviewer(), config.ai_gate)
    ai_cfg = config.ai_gate
    env_provider = os.getenv("AI_PROVIDER", "").strip().lower()
    if env_provider in {"gemini", "openai", "claude"} and env_provider != ai_cfg.provider:
        ai_cfg = ai_cfg.model_copy(update={"provider": env_provider})
    try:
        reviewer = create_ai_reviewer(ai_cfg)
        # Validate API key presence early for live/paper; fallback to Mock if unset/placeholder
        env_var = getattr(reviewer, "env_var_name", "")
        raw_key = os.getenv(env_var, "").strip() if env_var else ""
        if env_var and (not raw_key or "your_" in raw_key.lower() or "placeholder" in raw_key.lower()):
            logger.warning(
                "%s not set; using MockAIReviewer for AI Review Gate", env_var
            )
            reviewer = MockAIReviewer()
        return AIReviewGate(reviewer, ai_cfg)
    except Exception as exc:
        logger.warning("Failed to initialize %s reviewer (%s); using MockAIReviewer", ai_cfg.provider, exc)
        return AIReviewGate(MockAIReviewer(), ai_cfg)


def _apply_compound_env_override(config: AppConfig) -> None:
    """Apply optional MONEYMAKER_COMPOUND_MODE env override (ratchet | step10 | fixed)."""
    mode = os.getenv("MONEYMAKER_COMPOUND_MODE", "").strip().lower()
    if not mode:
        return
    ps = config.risk.profit_sweep
    if mode == "fixed":
        ps.compound_enabled = False
    elif mode in ("ratchet", "ratchet_10pct", "method3"):
        ps.compound_enabled = True
        ps.compound_mode = "ratchet_10pct"
        ps.compound_reinvest_pct = 0.10
        ps.compound_max_mult = 10.0
        ps.compound_reset_on_blowup = True
    elif mode in ("step10", "step_10pct", "method1"):
        ps.compound_enabled = True
        ps.compound_mode = "step_10pct"
        ps.compound_wallet_pct = 0.10
        ps.compound_max_mult = 5.0
        ps.compound_reset_on_blowup = True


def run_backtest_command(args: argparse.Namespace) -> BacktestResult:
    """Execute backtest subcommand with synthetic or fetched Bybit data."""
    config = AppConfig.from_yaml(args.config)
    _apply_compound_env_override(config)
    days = max(0.05, float(args.days))
    num_candles = max(120, int(round(days * 1440)))
    end_ms = utc_now_ms()
    # Align start_ms to 8h boundary for clean synthetic resampling
    start_ms = ((end_ms - num_candles * 60_000) // 28_800_000) * 28_800_000

    candles_by_symbol: dict[str, list[Candle]] = {}
    funding_by_symbol: dict[str, list[dict]] = {}

    if args.fetch and not args.synthetic:
        with BybitDataFetcher(
            testnet=config.exchange.testnet,
            graceful_fallback=True,
        ) as fetcher:
            for sym in config.symbols:
                candles = fetcher.fetch_klines(sym, "1m", start_ms, end_ms, use_cache=True)
                funding = fetcher.fetch_funding_history(sym, start_ms, end_ms)
                if candles:
                    candles_by_symbol[sym] = candles
                    funding_by_symbol[sym] = funding
    else:
        for idx, sym in enumerate(config.symbols):
            start_price = _DEFAULT_SYNTHETIC_PRICES.get(sym, 100.0)
            candles = generate_synthetic_1m_candles(
                num_candles=num_candles,
                start_ms=start_ms,
                start_price=start_price,
                regime=args.regime,
                seed=42 + idx,
            )
            candles_by_symbol[sym] = candles
            funding_by_symbol[sym] = generate_synthetic_funding(
                start_ms=candles[0].timestamp,
                end_ms=candles[-1].timestamp,
                symbol=sym,
                seed=42 + idx,
                candles_1m=candles,
            )

    ai_gate = _build_ai_gate(config, force_mock=True) if args.use_ai_gate else None
    engine = HedgeBacktestEngine(config)
    result = engine.run(
        candles_by_symbol,
        funding_by_symbol=funding_by_symbol,
        use_ai_gate=bool(args.use_ai_gate),
        ai_gate=ai_gate,
    )

    print(format_backtest_report(result))
    if args.output:
        json_path, txt_path = save_backtest_report(result, args.output)
        print(f"\nSaved backtest report: {json_path} and {txt_path}")
    return result


async def run_paper_command(args: argparse.Namespace) -> None:
    """Run live Bybit WebSocket paper trading loop."""
    config = AppConfig.from_yaml(args.config)
    _apply_compound_env_override(config)
    ai_gate = None if args.no_ai else _build_ai_gate(config, force_mock=False)
    news_fetcher = NewsFetcher()
    broker = PaperBroker(
        config=config,
        ai_gate=ai_gate,
        news_fetcher=news_fetcher,
        state_path=args.state,
    )
    try:
        await broker.run_bybit_ws(
            ws_url=BYBIT_PUBLIC_LINEAR_WS,
            duration_seconds=args.duration,
            warmup=not args.no_warmup,
        )
    finally:
        news_fetcher.close()
        if ai_gate is not None:
            await ai_gate.reviewer.close()


async def sync_preplaced_tp(
    broker: BybitLiveBroker,
    strategy: AdaptiveHedgeMartingaleStrategy,
    exchange_cfg: ExchangeConfig,
    symbol: str,
    leg: PositionLeg,
    active_tp_orders: dict[tuple[str, str], tuple[float, float, str]],
    now_ms: int,
) -> None:
    """Keep a single Reduce-Only Maker Limit TP order synced with an open position leg."""
    if not exchange_cfg.preplace_tp_orders:
        return
    key = (symbol, leg.side.value)
    tp_price = strategy.get_maker_tp_price(symbol, leg, exchange_cfg)
    if not leg.is_open or tp_price is None:
        if key in active_tp_orders:
            _, _, prev_link_id = active_tp_orders.pop(key)
            try:
                await broker.cancel_order(symbol, order_link_id=prev_link_id)
            except Exception as exc:
                logger.warning("Failed to cancel stale TP order %s: %s", prev_link_id, exc)
        return

    prev = active_tp_orders.get(key)
    if prev is not None and abs(prev[0] - leg.qty) <= 1e-9 and abs(prev[1] - tp_price) <= 1e-9:
        return

    if prev is not None:
        active_tp_orders.pop(key, None)
        try:
            await broker.cancel_order(symbol, order_link_id=prev[2])
        except Exception as exc:
            logger.warning("Failed to cancel previous TP order %s: %s", prev[2], exc)

    tp_intent = OrderIntent(
        symbol=symbol,
        side=leg.side,
        action=OrderAction.CLOSE_TP,
        qty=leg.qty,
        limit_price=tp_price,
        is_maker=True,
        target_layer=leg.layers,
        reason=f"Pre-placed Maker TP L{leg.layers} {leg.side.value} @ {tp_price:.4f}",
    )
    link_id = f"tp-{symbol}-{leg.side.value}-{now_ms}"
    try:
        await broker.place_order(tp_intent, reduce_only=True, order_link_id=link_id)
        active_tp_orders[key] = (leg.qty, tp_price, link_id)
    except Exception as exc:
        if "110017" in str(exc):
            active_tp_orders[key] = (leg.qty, tp_price, link_id)
            logger.info("Pre-placed TP skipped for %s %s (position already covered by resting reduceOnly order)", symbol, leg.side.value)
        else:
            logger.warning("Failed to pre-place TP order for %s %s: %s", symbol, leg.side.value, exc)


def _extract_wallet_balances(wallet: dict, default_equity: float) -> tuple[float, float]:
    """Return (total_equity, available_balance) from Bybit V5 wallet response."""
    total_equity = default_equity
    available_balance = default_equity
    for coin_list in wallet.get("list", []):
        eq_val = coin_list.get("totalEquity")
        if eq_val not in (None, ""):
            total_equity = float(eq_val)
        avail_val = coin_list.get("totalAvailableBalance")
        if avail_val not in (None, ""):
            available_balance = float(avail_val)
        else:
            # Fallback: look up USDT coin entry or subtract initial margin
            usdt_avail = None
            for c in coin_list.get("coin", []):
                if str(c.get("coin", "")).upper() == "USDT":
                    w_bal = float(c.get("walletBalance") or 0.0)
                    im = float(c.get("totalPositionIM") or 0.0) + float(c.get("totalOrderIM") or 0.0)
                    usdt_avail = max(0.0, w_bal - im)
                    break
            if usdt_avail is not None:
                available_balance = usdt_avail
            else:
                im_total = float(coin_list.get("totalInitialMargin") or 0.0)
                available_balance = max(0.0, total_equity - im_total)
        break
    return total_equity, available_balance


def sync_bybit_closed_pnl_records(
    raw_closed_rows: list[dict],
    live_trades: list[TradeRecord],
    history_path: Path,
) -> int:
    """Merge Bybit `/v5/position/closed-pnl` rows into `live_trades` and JSONL history."""
    reset_at_ms = 0
    reset_marker = history_path.parent / "logs" / "history_reset.json"
    if reset_marker.exists():
        try:
            reset_at_ms = int(json.loads(reset_marker.read_text(encoding="utf-8")).get("reset_at_ms") or 0)
        except Exception:
            reset_at_ms = 0

    existing_ids: set[str] = set()
    existing_closes: list[tuple[str, str, float, int]] = []
    for t in live_trades:
        if t.reason and "bybit_closed_pnl:" in t.reason:
            oid = t.reason.split("bybit_closed_pnl:", 1)[1].split()[0].strip()
            if oid:
                existing_ids.add(oid)
        if t.action in (OrderAction.CLOSE_TP, OrderAction.TIME_EXIT, OrderAction.CIRCUIT_BREAKER):
            existing_closes.append((t.symbol, t.side.value, round(float(t.qty), 6), int(t.timestamp_ms)))

    # Sort oldest first so JSONL history stays chronological
    ordered = sorted(
        raw_closed_rows,
        key=lambda r: int(r.get("updatedTime") or r.get("createdTime") or 0),
    )
    added = 0
    for row in ordered:
        oid = str(row.get("orderId") or "").strip()
        if oid and oid in existing_ids:
            continue
        sym = str(row.get("symbol") or "").strip()
        qty = float(row.get("closedSize") or row.get("qty") or 0.0)
        exit_px = float(row.get("avgExitPrice") or row.get("orderPrice") or 0.0)
        closed_pnl = float(row.get("closedPnl") or 0.0)
        ts_ms = int(row.get("updatedTime") or row.get("createdTime") or 0)
        if not sym or qty <= 0.0 or exit_px <= 0.0 or ts_ms <= 0:
            continue
        if reset_at_ms > 0 and ts_ms < reset_at_ms:
            continue

        # In Bybit V5 /v5/position/closed-pnl, `side` is the CLOSING order side:
        # "Sell" closes a LONG position; "Buy" closes a SHORT position.
        raw_side = str(row.get("side") or "").strip().lower()
        pos_side = Side.LONG if raw_side == "sell" else Side.SHORT

        # Avoid duplicating a close that the bot already logged locally within +/-120s
        dup_local = any(
            (s == sym and sd == pos_side.value and abs(q - round(qty, 6)) < 1e-6 and abs(t_ms - ts_ms) <= 120_000)
            for s, sd, q, t_ms in existing_closes
        )
        if dup_local:
            if oid:
                existing_ids.add(oid)
            continue

        # Estimate fee if not directly provided (Bybit closedPnl is already net of fees)
        est_fee = float(row.get("openFee") or 0.0) + float(row.get("closeFee") or 0.0)
        entry_px = float(row.get("avgEntryPrice") or 0.0)
        reason = (
            f"bybit_closed_pnl:{oid} (entry {entry_px:.4f} -> exit {exit_px:.4f})"
            if oid
            else f"bybit_closed_pnl (entry {entry_px:.4f} -> exit {exit_px:.4f})"
        )
        rec = TradeRecord(
            timestamp_ms=ts_ms,
            symbol=sym,
            side=pos_side,
            action=OrderAction.CLOSE_TP,
            layer=1,
            price=exit_px,
            qty=qty,
            fee=est_fee,
            realized_pnl=closed_pnl,
            reason=reason,
        )
        live_trades.append(rec)
        append_live_trade(rec, history_path)
        if oid:
            existing_ids.add(oid)
        existing_closes.append((sym, pos_side.value, round(qty, 6), ts_ms))
        added += 1
    return added


async def run_live_command(args: argparse.Namespace) -> int:
    """Run live Bybit V5 trading loop (requires explicit --confirm-live)."""
    if not args.confirm_live:
        print(
            "ERROR: Refusing to start live execution without explicit --confirm-live flag.",
            file=sys.stderr,
        )
        return 2

    api_key = os.getenv("BYBIT_API_KEY", "").strip()
    api_secret = os.getenv("BYBIT_API_SECRET", "").strip()
    if not api_key or not api_secret:
        print(
            "ERROR: BYBIT_API_KEY and BYBIT_API_SECRET must be set in environment.",
            file=sys.stderr,
        )
        return 1

    config = AppConfig.from_yaml(args.config)
    _apply_compound_env_override(config)
    testnet = False if args.mainnet else config.exchange.testnet
    ai_gate = _build_ai_gate(config, force_mock=False)
    news_fetcher = NewsFetcher()
    strategy = AdaptiveHedgeMartingaleStrategy(config)
    risk_manager = RiskManager(config)

    base_url = os.getenv("BYBIT_BASE_URL", "").strip() or None
    state_path = Path(getattr(args, "state", "live_state.json") or "live_state.json")
    live_mode_label = (
        "live_mainnet"
        if not testnet
        else ("live_demo" if base_url and "api-demo" in base_url.lower() else "live_testnet")
    )
    history_path = state_path.parent / "live_trades_history.jsonl"
    live_trades: list[TradeRecord] = load_live_trades(history_path)
    notifier = TelegramNotifier()

    def _save_live_state(
        eq: float,
        pos_map_cur: dict[str, SymbolPositions],
        prices_cur: dict[str, float],
        ts_ms: int,
        open_orders_cur: list[dict] | None = None,
    ) -> None:
        u_pnl = 0.0
        for s, p in pos_map_cur.items():
            px = prices_cur.get(s, 0.0)
            if px > 0.0:
                u_pnl += p.long_leg.unrealized_pnl(px) + p.short_leg.unrealized_pnl(px)
        payload = {
            "mode": live_mode_label,
            "updated_at_ms": ts_ms,
            "cash": eq - u_pnl,
            "total_equity": eq,
            "unrealized_pnl": u_pnl,
            "vault_swept_total": 0.0,
            "sweep_count": 0,
            "blowup_count": 0,
            "mark_prices": prices_cur,
            "positions": {s: p.model_dump(mode="json") for s, p in pos_map_cur.items()},
            "open_orders": list(open_orders_cur or []),
            "trades": [t.model_dump(mode="json") for t in live_trades[-100:]],
            "tp_config": {
                "tp_light_mode": config.strategy.tp_light_mode,
                "tp_light_maker_pct": config.strategy.tp_light_maker_pct,
                "tp_mid_layer": config.strategy.tp_mid_layer,
                "tp_mid_pct": config.strategy.tp_mid_pct,
                "tp_heavy_extra_pct": config.strategy.tp_heavy_extra_pct,
                "leverage": config.exchange.leverage,
            },
            "ai_desk": ai_gate.desk.snapshot() if ai_gate is not None else None,
        }
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    kline_cache: dict[tuple[str, str], tuple[int, list[Candle]]] = {}

    def _get_cached_klines(
        sym: str, interval: str, lookback_ms: int, ttl_ms: int, now_ms: int
    ) -> list[Candle]:
        key = (sym, interval)
        cached = kline_cache.get(key)
        if cached is not None and (now_ms - cached[0]) < ttl_ms and cached[1]:
            return cached[1]
        data = fetcher.fetch_klines(sym, interval, now_ms - lookback_ms, now_ms)
        time.sleep(0.15)
        if data:
            kline_cache[key] = (now_ms, data)
            return data
        return cached[1] if cached is not None else []

    async with BybitLiveBroker(
        config=config,
        api_key=api_key,
        api_secret=api_secret,
        testnet=testnet,
        base_url=base_url,
    ) as broker:
        await broker.set_hedge_mode(coin="USDT")
        for sym in config.symbols:
            await broker.set_leverage(sym, config.exchange.leverage)

        wallet = await broker.get_wallet_balance()
        logger.info("Connected to Bybit live broker (testnet=%s, base_url=%s, wallet keys=%s)", testnet, broker.base_url, list(wallet.keys()))
        init_eq, init_avail = _extract_wallet_balances(wallet, config.risk.initial_capital)
        logger.info("Initial Bybit wallet: totalEquity=%.2f, availableBalance=%.2f", init_eq, init_avail)
        await notifier.notify_start(list(config.symbols.keys()), testnet, init_eq)

        # Perform initial poll-and-evaluate cycle; loop until duration or interrupt
        start_time = asyncio.get_running_loop().time()
        fetcher_testnet = False if (base_url and "api-demo" in base_url.lower()) else testnet
        fetcher = BybitDataFetcher(testnet=fetcher_testnet, graceful_fallback=True)
        active_tp_orders: dict[tuple[str, str], tuple[float, float, str]] = {}
        last_closed_pnl_sync_ms = 0
        prev_pos_sizes: dict[tuple[str, str], float] = {}
        live_leg_meta: dict[tuple[str, str], tuple[int, float]] = {}

        # Hydrate persisted layers & last_entry_price from live_state.json on restart
        if state_path.exists():
            try:
                prev_state = json.loads(state_path.read_text(encoding="utf-8"))
                for s_name, p_dict in (prev_state.get("positions") or {}).items():
                    for lk, sd_name in (("long_leg", "LONG"), ("short_leg", "SHORT")):
                        ld = p_dict.get(lk) or {}
                        if float(ld.get("qty") or 0.0) > 0.0:
                            l_cnt = max(1, int(ld.get("layers") or 1))
                            l_px = float(ld.get("last_entry_price") or ld.get("avg_price") or 0.0)
                            if l_px > 0.0:
                                live_leg_meta[(s_name, sd_name)] = (l_cnt, l_px)
            except Exception:
                pass

        async def _sync_closed_pnl_from_bybit(now_ms_val: int, force: bool = False) -> None:
            nonlocal last_closed_pnl_sync_ms
            if not force and (now_ms_val - last_closed_pnl_sync_ms) < 45_000:
                return
            last_closed_pnl_sync_ms = now_ms_val
            try:
                rows = await broker.get_closed_pnl(limit=50)
            except Exception as exc:
                logger.warning("Failed to sync Bybit closed PnL: %s", exc)
                return
            added = sync_bybit_closed_pnl_records(rows, live_trades, history_path)
            if added:
                logger.info("Synced %d closed trade(s) from Bybit closed-pnl history", added)

        try:
            while True:
                now_ms = utc_now_ms()
                # Respect UI Reset Trade History marker immediately in RAM
                reset_marker = history_path.parent / "logs" / "history_reset.json"
                if reset_marker.exists():
                    try:
                        reset_ts = int(
                            json.loads(reset_marker.read_text(encoding="utf-8")).get("reset_at_ms") or 0
                        )
                        if reset_ts > 0 and any(int(t.timestamp_ms) < reset_ts for t in live_trades):
                            live_trades[:] = [t for t in live_trades if int(t.timestamp_ms) >= reset_ts]
                    except Exception:
                        pass
                raw_positions = await broker.get_positions()
                pos_map: dict[str, SymbolPositions] = {
                    sym: SymbolPositions.empty(sym) for sym in config.symbols
                }
                mark_prices: dict[str, float] = {}
                cur_pos_sizes: dict[tuple[str, str], float] = {}
                for row in raw_positions:
                    sym = str(row.get("symbol", ""))
                    if sym not in pos_map:
                        continue
                    size = float(row.get("size", 0) or 0)
                    pos_idx = int(row.get("positionIdx", 0) or 0)
                    avg_px = float(row.get("avgPrice", 0) or 0)
                    mark_px = float(row.get("markPrice", 0) or 0)
                    if mark_px > 0:
                        mark_prices[sym] = mark_px
                    if size > 0:
                        is_long = pos_idx == 1 or (
                            pos_idx == 0 and str(row.get("side", "")).lower() == "buy"
                        )
                        leg = pos_map[sym].long_leg if is_long else pos_map[sym].short_leg
                        leg_key = (sym, leg.side.value)
                        prev_layers, prev_last_px = live_leg_meta.get(leg_key, (1, avg_px))
                        leg.qty = size
                        leg.avg_price = avg_px
                        leg.layers = max(1, prev_layers)
                        leg.last_entry_price = prev_last_px if prev_last_px > 0.0 else avg_px
                        live_leg_meta[leg_key] = (leg.layers, leg.last_entry_price)
                        cur_pos_sizes[leg_key] = size

                # Clear meta for positions that are now flat
                for stale_key in [k for k in live_leg_meta if k not in cur_pos_sizes]:
                    live_leg_meta.pop(stale_key, None)

                # Detect if any open position closed or shrank since last poll (e.g., pre-placed Maker TP filled!)
                position_closed = any(
                    prev_qty > cur_pos_sizes.get(k, 0.0) + 1e-9
                    for k, prev_qty in prev_pos_sizes.items()
                )
                prev_pos_sizes = cur_pos_sizes

                # Fetch currently resting open orders from Bybit & adopt existing reduceOnly TP orders
                normalized_open_orders: list[dict] = []
                try:
                    raw_open_orders = await broker.get_open_orders(limit=50)
                    for o in raw_open_orders:
                        o_sym = str(o.get("symbol", ""))
                        o_qty = float(o.get("qty", 0) or 0)
                        o_px = float(o.get("price", 0) or 0)
                        o_side = str(o.get("side", ""))
                        o_pos_idx = int(o.get("positionIdx", 0) or 0)
                        o_reduce = bool(o.get("reduceOnly", False))
                        o_link = str(o.get("orderLinkId") or o.get("orderId") or "")
                        normalized_open_orders.append(
                            {
                                "symbol": o_sym,
                                "side": o_side,
                                "positionIdx": o_pos_idx,
                                "orderType": str(o.get("orderType", "")),
                                "price": o_px,
                                "qty": o_qty,
                                "reduceOnly": o_reduce,
                                "orderLinkId": o_link,
                                "createdTime": int(o.get("createdTime") or 0),
                            }
                        )
                        if o_reduce and o_sym in pos_map and o_qty > 0 and o_px > 0:
                            leg_side_str = (
                                "LONG"
                                if (o_pos_idx == 1 or (o_pos_idx == 0 and o_side.lower() == "sell"))
                                else "SHORT"
                            )
                            tp_key = (o_sym, leg_side_str)
                            if tp_key not in active_tp_orders:
                                active_tp_orders[tp_key] = (o_qty, o_px, o_link)
                except Exception as exc:
                    logger.warning("Failed to fetch Bybit open orders: %s", exc)

                await _sync_closed_pnl_from_bybit(
                    now_ms, force=(last_closed_pnl_sync_ms == 0 or position_closed)
                )

                wallet = await broker.get_wallet_balance()
                total_equity, available_balance = _extract_wallet_balances(
                    wallet, config.risk.initial_capital
                )

                _save_live_state(
                    total_equity,
                    pos_map,
                    mark_prices,
                    now_ms,
                    open_orders_cur=normalized_open_orders,
                )

                if not risk_manager.is_in_cooldown(now_ms):
                    for sym in config.symbols:
                        c5 = _get_cached_klines(sym, "5m", 12 * 3_600_000, 60_000, now_ms)
                        c1h = _get_cached_klines(sym, "1h", 180 * 3_600_000, 300_000, now_ms)
                        c4h = _get_cached_klines(sym, "4h", 480 * 3_600_000, 900_000, now_ms)
                        if not c5:
                            continue
                        mark_prices.setdefault(sym, c5[-1].close)
                        snap_5m = compute_snapshot(c5, config.strategy)
                        if snap_5m is None:
                            continue
                        prev_snap = compute_snapshot(c5[:-1], config.strategy) if len(c5) >= 2 else None
                        regime_1h = classify_regime_1h(c1h, config.strategy)
                        macro_bull_4h = is_macro_bull_4h(c4h, config.strategy)
                        structure = analyze_market_structure(c1h, c4h, config.strategy)
                        for leg in (pos_map[sym].long_leg, pos_map[sym].short_leg):
                            if leg.is_open:
                                exit_intent = strategy.evaluate_exit(
                                    sym, leg, c5[-1], snap_5m, config.exchange
                                )
                                if exit_intent is not None:
                                    tp_key = (sym, leg.side.value)
                                    # If a resting Maker TP order already covers this exact position, let it fill without duplicating (avoids Bybit 110017)
                                    if (
                                        exit_intent.action == OrderAction.CLOSE_TP
                                        and exit_intent.is_maker
                                        and tp_key in active_tp_orders
                                        and abs(active_tp_orders[tp_key][0] - exit_intent.qty) <= 1e-9
                                    ):
                                        continue
                                    if tp_key in active_tp_orders:
                                        _, _, prev_link_id = active_tp_orders.pop(tp_key)
                                        try:
                                            await broker.cancel_order(sym, order_link_id=prev_link_id)
                                        except Exception as exc:
                                            logger.warning("Failed to cancel TP order %s: %s", prev_link_id, exc)
                                    exit_link_id = f"exit-{sym}-{leg.side.value}-{now_ms}"
                                    try:
                                        await broker.place_order(exit_intent, order_link_id=exit_link_id)
                                    except (BybitBrokerError, Exception) as exc:
                                        if "110017" in str(exc):
                                            active_tp_orders[tp_key] = (
                                                exit_intent.qty,
                                                exit_intent.limit_price or mark_prices[sym],
                                                exit_link_id,
                                            )
                                            logger.info(
                                                "Exit order skipped for %s %s (already covered by resting reduceOnly order)",
                                                sym,
                                                exit_intent.side.value,
                                            )
                                        else:
                                            logger.warning(
                                                "Exit order failed for %s %s (continuing loop): %s",
                                                sym,
                                                exit_intent.side.value,
                                                exc,
                                            )
                                        continue
                                    exit_px = exit_intent.limit_price or mark_prices[sym]
                                    if exit_intent.is_maker and exit_intent.limit_price is not None:
                                        active_tp_orders[tp_key] = (exit_intent.qty, exit_px, exit_link_id)
                                    fee_rate = (
                                        config.exchange.maker_fee_rate
                                        if exit_intent.is_maker
                                        else config.exchange.taker_fee_rate
                                    )
                                    est_fee = exit_intent.qty * exit_px * fee_rate
                                    est_pnl = (
                                        (exit_px - leg.avg_price) * exit_intent.qty
                                        if exit_intent.side.value == "LONG"
                                        else (leg.avg_price - exit_px) * exit_intent.qty
                                    ) - est_fee
                                    exit_rec = TradeRecord(
                                        timestamp_ms=now_ms,
                                        symbol=sym,
                                        side=exit_intent.side,
                                        action=exit_intent.action,
                                        layer=exit_intent.target_layer,
                                        price=exit_px,
                                        qty=exit_intent.qty,
                                        fee=est_fee,
                                        realized_pnl=est_pnl,
                                        reason=exit_intent.reason,
                                    )
                                    live_trades.append(exit_rec)
                                    append_live_trade(exit_rec, history_path)
                                    await notifier.notify_trade(
                                        exit_rec,
                                        total_equity,
                                        sweep_target=(
                                            config.risk.profit_sweep.sweep_target
                                            if config.risk.profit_sweep.enabled
                                            else None
                                        ),
                                    )
                                    continue
                                await sync_preplaced_tp(
                                    broker,
                                    strategy,
                                    config.exchange,
                                    sym,
                                    leg,
                                    active_tp_orders,
                                    now_ms,
                                )
                            else:
                                await sync_preplaced_tp(
                                    broker,
                                    strategy,
                                    config.exchange,
                                    sym,
                                    leg,
                                    active_tp_orders,
                                    now_ms,
                                )

                            intent = strategy.evaluate_entry_and_dca(
                                sym,
                                leg,
                                regime_1h,
                                c5,
                                snap_5m,
                                prev_snap,
                                total_equity * config.symbols[sym].allocation,
                                macro_bull_4h=macro_bull_4h,
                                structure=structure,
                            )
                            if intent is None:
                                continue
                            ok, risk_reason = risk_manager.check_entry_limits(
                                sym, intent, pos_map, mark_prices, total_equity
                            )
                            if not ok:
                                logger.info(
                                    "Entry blocked by risk_manager (%s %s L%d): %s",
                                    sym,
                                    intent.side.value,
                                    intent.target_layer,
                                    risk_reason,
                                )
                                continue
                            if ai_gate is not None:
                                tf_summary = (
                                    {"structure": structure.as_dict()}
                                    if structure is not None
                                    else {}
                                )
                                ctx = MarketContext(
                                    symbol=sym,
                                    timestamp_ms=now_ms,
                                    current_price=mark_prices[sym],
                                    regime_1h=regime_1h,
                                    timeframe_summary=tf_summary,
                                    news_headlines=news_fetcher.fetch_headlines(limit=5),
                                    proposed_order=intent.model_dump(mode="json"),
                                )
                                gated, ai_dec = await ai_gate.evaluate_order(intent, ctx)
                                if gated is None:
                                    logger.info(
                                        "Entry blocked by AI Gate (%s %s L%d): %s",
                                        sym,
                                        intent.side.value,
                                        intent.target_layer,
                                        ai_dec.reason if ai_dec else "rejected",
                                    )
                                    continue
                                intent = gated
                            entry_px = intent.limit_price or mark_prices[sym]
                            est_margin = (intent.qty * entry_px) / max(config.exchange.leverage, 1)
                            if est_margin > available_balance * 0.95:
                                logger.warning(
                                    "Skipping %s %s L%d order: est_margin=%.2f > availableBalance=%.2f (avoids Bybit 110007)",
                                    sym,
                                    intent.side.value,
                                    intent.target_layer,
                                    est_margin,
                                    available_balance,
                                )
                                continue
                            try:
                                await broker.place_order(intent)
                            except (BybitBrokerError, Exception) as exc:
                                logger.warning(
                                    "Entry order failed for %s %s L%d (continuing loop): %s",
                                    sym,
                                    intent.side.value,
                                    intent.target_layer,
                                    exc,
                                )
                                continue
                            available_balance = max(0.0, available_balance - est_margin)
                            new_qty = leg.qty + intent.qty
                            if new_qty > 0.0:
                                leg.avg_price = (
                                    (leg.avg_price * leg.qty) + (entry_px * intent.qty)
                                ) / new_qty
                                leg.qty = new_qty
                                leg.layers = intent.target_layer
                                leg.last_entry_price = entry_px
                                live_leg_meta[(sym, leg.side.value)] = (leg.layers, entry_px)
                                await sync_preplaced_tp(
                                    broker,
                                    strategy,
                                    config.exchange,
                                    sym,
                                    leg,
                                    active_tp_orders,
                                    now_ms,
                                )
                            entry_fee_rate = (
                                config.exchange.maker_fee_rate
                                if intent.is_maker
                                else config.exchange.taker_fee_rate
                            )
                            entry_rec = TradeRecord(
                                timestamp_ms=now_ms,
                                symbol=sym,
                                side=intent.side,
                                action=intent.action,
                                layer=intent.target_layer,
                                price=entry_px,
                                qty=intent.qty,
                                fee=intent.qty * entry_px * entry_fee_rate,
                                reason=intent.reason,
                            )
                            live_trades.append(entry_rec)
                            append_live_trade(entry_rec, history_path)
                            await notifier.notify_trade(entry_rec, total_equity)

                _save_live_state(total_equity, pos_map, mark_prices, now_ms)

                if args.duration is not None and (asyncio.get_running_loop().time() - start_time) >= args.duration:
                    break
                await asyncio.sleep(max(1.0, float(config.exchange.poll_interval_seconds)))
        finally:
            fetcher.close()
            news_fetcher.close()
            if ai_gate is not None:
                await ai_gate.reviewer.close()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.execution.runner",
        description="Moneymaker Adaptive Hedge-Martingale + AI Review Gate Runner",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # backtest subcommand
    bt = sub.add_parser("backtest", help="Run 1-minute Hedge-Mode backtest")
    source_group = bt.add_mutually_exclusive_group()
    source_group.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic 1m data")
    source_group.add_argument("--fetch", action="store_true", help="Fetch historical data from Bybit public API")
    bt.add_argument("--days", type=float, default=30.0, help="Number of days to backtest (default: 30)")
    bt.add_argument(
        "--regime",
        type=str,
        default="mixed",
        choices=["mixed", "range", "uptrend", "downtrend", "flash_crash"],
        help="Synthetic market regime (default: mixed)",
    )
    bt.add_argument("--use-ai-gate", action="store_true", help="Enable AIReviewGate during backtest")
    bt.add_argument("--config", type=str, default="config/settings.yaml", help="Path to settings YAML")
    bt.add_argument("--output", type=str, default=None, help="Output path for JSON/text report")

    # paper subcommand
    pp = sub.add_parser("paper", help="Run live Bybit WebSocket paper trading loop")
    pp.add_argument("--config", type=str, default="config/settings.yaml", help="Path to settings YAML")
    pp.add_argument("--state", type=str, default=None, help="Optional state persistence JSON path")
    pp.add_argument("--no-ai", action="store_true", help="Disable AI Review Gate")
    pp.add_argument("--no-warmup", action="store_true", help="Skip REST historical candle warmup")
    pp.add_argument("--duration", type=float, default=None, help="Optional run duration in seconds")

    # live subcommand
    lv = sub.add_parser("live", help="Run live Bybit V5 order execution (requires --confirm-live)")
    lv.add_argument("--config", type=str, default="config/settings.yaml", help="Path to settings YAML")
    lv.add_argument("--state", type=str, default="live_state.json", help="Path to live state JSON snapshot")
    lv.add_argument("--confirm-live", action="store_true", help="Explicit confirmation required for live trading")
    lv.add_argument("--mainnet", action="store_true", help="Force Bybit mainnet (overrides testnet config)")
    lv.add_argument("--duration", type=float, default=None, help="Optional run duration in seconds")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "backtest":
        run_backtest_command(args)
        return 0
    if args.command == "paper":
        asyncio.run(run_paper_command(args))
        return 0
    if args.command == "live":
        return asyncio.run(run_live_command(args))

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
