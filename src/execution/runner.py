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
from typing import Any, Sequence

from dotenv import load_dotenv

from src.ai.gate import AIReviewGate
from src.ai.providers import MockAIReviewer, create_ai_reviewer
from src.backtest.engine import HedgeBacktestEngine
from src.backtest.live_report import append_live_trade, load_live_trades
from src.backtest.report import format_backtest_report, save_backtest_report
from src.core.fills import apply_gate_result, limit_or
from src.core.indicators import classify_regime_1h, compute_snapshot, is_macro_bull_4h
from src.core.ledger import SweepWallet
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
from src.execution.live_context import build_live_market_context
from src.execution.paper_broker import BYBIT_PUBLIC_LINEAR_WS, PaperBroker
from src.execution.telegram_notifier import TelegramNotifier
from src.models import (
    AppConfig,
    BacktestResult,
    Candle,
    ExchangeConfig,
    OrderAction,
    OrderIntent,
    PositionLeg,
    ProfitSweepConfig,
    Side,
    SymbolPositions,
    TradeRecord,
    utc_now_ms,
)

logger = logging.getLogger(__name__)

# Single default preset for launcher, .bat scripts, CLI and chart optimizer
DEFAULT_CONFIG_PATH = "config/settings_sweep_aggressive.yaml"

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
    """Apply optional MONEYMAKER_COMPOUND_MODE and MONEYMAKER_CB_* env overrides."""
    mode = os.getenv("MONEYMAKER_COMPOUND_MODE", "").strip().lower()
    ps = config.risk.profit_sweep
    if mode == "fixed":
        ps.compound_enabled = False
    elif mode in ("ratchet", "ratchet_10pct", "method3"):
        ps.compound_enabled = True
        ps.compound_mode = "ratchet_10pct"
        ps.compound_wallet_pct = 0.10
        ps.compound_reinvest_pct = 0.10
        ps.compound_max_mult = 0.0
        ps.compound_reset_on_blowup = True
    elif mode in ("step10", "step_10pct", "method1"):
        ps.compound_enabled = True
        ps.compound_mode = "step_10pct"
        ps.compound_wallet_pct = 0.10
        ps.compound_max_mult = 5.0
        ps.compound_reset_on_blowup = True

    if os.getenv("MONEYMAKER_CB_ENABLED", "false").strip().lower() in ("1", "true", "yes"):
        try:
            dd_pct = float(os.getenv("MONEYMAKER_CB_DD_PCT", "0") or 0)
            if 1.0 <= dd_pct <= 95.0:
                config.risk.circuit_breaker_dd_pct = dd_pct / 100.0
        except ValueError:
            pass
        try:
            max_usd = float(os.getenv("MONEYMAKER_CB_MAX_LOSS_USD", "0") or 0)
            if max_usd > 0.0:
                config.risk.circuit_breaker_max_loss_usd = max_usd
        except ValueError:
            pass


def run_backtest_command(args: argparse.Namespace) -> BacktestResult:
    """Execute backtest subcommand with synthetic or fetched Bybit data."""
    config = AppConfig.from_yaml(args.config)
    _apply_compound_env_override(config)
    if getattr(args, "fill_model", None):
        config.backtest.fill_model = args.fill_model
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


def _is_mainnet_url(base_url: str | None) -> bool:
    if not base_url:
        return False
    low = base_url.lower()
    # Treat every endpoint that is not explicitly demo/testnet as real money
    # (covers api.bybit.com, api.bytick.com and regional mainnet hosts).
    return "testnet" not in low and "demo" not in low


def resolve_live_network(
    mainnet_flag: bool,
    base_url: str | None,
    env_testnet_raw: str,
    config_testnet: bool,
) -> tuple[bool, str | None]:
    """Resolve (testnet, error) for the live runner.

    Any path that ends on Bybit MAINNET (explicit mainnet URL, BYBIT_TESTNET=false
    without a base URL, or ``exchange.testnet: false`` in YAML) requires the
    explicit ``--mainnet`` flag. Without it the runner refuses to start.
    """
    url_is_mainnet = _is_mainnet_url(base_url)
    env_val = (env_testnet_raw or "").strip().lower()
    if mainnet_flag or url_is_mainnet:
        testnet = False
    elif base_url:
        # Non-mainnet base URL (demo/testnet/custom): never mainnet
        testnet = True
    elif env_val in ("true", "1", "yes"):
        testnet = True
    elif env_val in ("false", "0", "no"):
        testnet = False
    else:
        testnet = bool(config_testnet)

    if not testnet and not mainnet_flag:
        return testnet, (
            "Resolved network is Bybit MAINNET (real money) but --mainnet flag was not given. "
            "Refusing to place real-money orders accidentally."
        )
    if mainnet_flag and base_url and not url_is_mainnet:
        return testnet, (
            f"--mainnet given but BYBIT_BASE_URL={base_url} is not the mainnet endpoint. "
            "Fix BYBIT_BASE_URL or drop --mainnet."
        )
    return testnet, None


def closed_bars(candles: list[Candle], tf_ms: int, now_ms: int) -> list[Candle]:
    """Drop the still-forming last bar (open_time + tf > now)."""
    if candles and candles[-1].timestamp + tf_ms > now_ms:
        return candles[:-1]
    return candles


def hydrate_live_risk_state(
    prev_state: dict[str, Any],
    risk_manager: RiskManager,
    now_ms: int,
) -> tuple[bool, float | None]:
    """Restore circuit-breaker cooldown & peak equity from a saved live_state.json.

    Returns ``(cooldown_restored, peak_equity_or_None)``.
    """
    risk_state = prev_state.get("risk_state") or {}
    if not isinstance(risk_state, dict):
        return False, None
    restored = risk_manager.restore_cooldown(risk_state.get("cooldown_until_ms"), now_ms)
    peak: float | None = None
    try:
        raw_peak = risk_state.get("peak_equity")
        if raw_peak is not None and float(raw_peak) > 0.0:
            peak = float(raw_peak)
    except (TypeError, ValueError):
        peak = None
    return restored, peak


def select_unwind_sources(
    records: list[TradeRecord],
    session_start_ms: int,
) -> list[TradeRecord]:
    """Closed trades allowed to fund a hedge partial unwind.

    Only profitable closes realized during this session qualify; historical
    closed-pnl rows imported at startup must not fire real orders.
    """
    return [
        r
        for r in records
        if r.realized_pnl > 0.0 and int(r.timestamp_ms) >= int(session_start_ms)
    ]


def update_live_sweep_state(
    live_sweep: SweepWallet,
    ps: ProfitSweepConfig,
    total_equity: float,
    cycle_anchor_equity: float,
    all_flat: bool,
) -> tuple[float, str | None, float]:
    """Advance live Profit-Sweep compounding state when all positions are flat.

    Tracks realized cycle progress relative to ``cycle_anchor_equity`` so an
    account holding extra funds above ``wallet_unit`` never triggers a false
    sweep on startup, and a manual withdrawal of swept profits to Funding is
    distinguished cleanly from a blowup.

    Returns ``(new_cycle_anchor_equity, event, vault_delta)``.
    """
    if not live_sweep.enabled or not all_flat:
        return cycle_anchor_equity, None, 0.0

    target_gain = max(1.0, live_sweep.current_sweep_target - live_sweep.wallet_unit)
    blowup_floor_cash = live_sweep.wallet_unit * ps.blowup_floor_pct
    blowup_drop = live_sweep.wallet_unit * max(0.0, 1.0 - ps.blowup_floor_pct)

    # 1. Sweep target reached (real gain >= target_gain since cycle_anchor_equity)
    if total_equity >= cycle_anchor_equity + target_gain:
        profit = total_equity - cycle_anchor_equity
        prev_vault = live_sweep.vault_swept_total
        live_sweep._sweep(live_sweep.wallet_unit + profit, ps)
        live_sweep.sweep_count += 1
        vault_delta = max(0.0, live_sweep.vault_swept_total - prev_vault)
        return total_equity, "sweep", vault_delta

    # 2. Blowup / near-liquidation: equity collapsed below blowup floor or lost
    #    at least (1 - blowup_floor_pct) of wallet_unit from cycle_anchor_equity.
    was_active = cycle_anchor_equity > blowup_floor_cash
    hit_blowup = was_active and (
        total_equity <= blowup_floor_cash
        or (blowup_drop > 0.0 and total_equity <= cycle_anchor_equity - blowup_drop)
    )
    if hit_blowup:
        live_sweep.blowup_count += 1
        if ps.compound_enabled and ps.compound_reset_on_blowup:
            remaining_eq = live_sweep.vault_swept_total + max(0.0, total_equity)
            max_wallet = live_sweep._max_wallet(ps)
            if ps.compound_mode == "ratchet_10pct":
                target = remaining_eq * max(0.01, float(ps.compound_wallet_pct))
                live_sweep.wallet_unit = min(max_wallet, max(live_sweep.base_wallet_unit, target))
            elif ps.compound_mode == "step_10pct":
                target = remaining_eq * max(0.01, float(ps.compound_wallet_pct))
                live_sweep.wallet_unit = min(
                    max_wallet,
                    max(live_sweep.base_wallet_unit, min(live_sweep.wallet_unit, target)),
                )
            else:
                live_sweep.wallet_unit = live_sweep.base_wallet_unit
            live_sweep.current_sweep_target = live_sweep.wallet_unit * live_sweep.sweep_ratio
        return total_equity, "blowup", 0.0

    # 3. Manual vault withdrawal re-anchor: user moved swept profit to Funding,
    #    leaving at least 90% of active wallet_unit in Unified.
    if total_equity < cycle_anchor_equity and total_equity >= live_sweep.wallet_unit * 0.90:
        return total_equity, None, 0.0

    # 4. Manual refill after a blowup: user topped the sub-account back up.
    if not was_active and total_equity >= live_sweep.wallet_unit * 0.50:
        return total_equity, None, 0.0

    return cycle_anchor_equity, None, 0.0


async def execute_auto_sweep_transfer(
    *,
    broker: BybitLiveBroker,
    config: AppConfig,
    vault_delta: float,
    total_equity: float,
    available_balance: float,
    next_wallet_unit: float,
    testnet: bool,
    base_url: str | None,
    master_broker_factory: Any | None = None,
) -> tuple[float, str]:
    """Execute optional automated Bybit V5 Profit-Sweep transfer when a sweep completes.

    Controlled by ``BYBIT_AUTO_SWEEP_TRANSFER``:
    - ``false`` / empty (default): disabled (manual transfer only)
    - ``internal``: transfer within same UID from ``UNIFIED`` -> ``BYBIT_SWEEP_TO_ACCOUNT`` (default ``FUND``)
    - ``universal``: transfer from Sub-account ``UNIFIED`` -> Main-account ``BYBIT_SWEEP_TO_ACCOUNT``
      using ``BYBIT_MASTER_API_KEY`` / ``BYBIT_MASTER_API_SECRET`` + ``BYBIT_SUB_UID`` / ``BYBIT_MAIN_UID``

    Always clamps the transfer amount so ``next_wallet_unit`` remains intact in ``UNIFIED``.
    Returns ``(transferred_usdt, detail_message)``.
    """
    mode = os.getenv("BYBIT_AUTO_SWEEP_TRANSFER", "").strip().lower()
    if mode in ("", "false", "0", "no", "off"):
        return 0.0, "disabled"

    if base_url and "api-demo" in base_url.lower():
        return 0.0, "skipped on Bybit Demo Trading (api-demo does not support real asset transfers)"

    # Clamp transfer so active next_wallet_unit and a small $1 fee buffer stay untouched in UNIFIED
    max_excess = max(0.0, total_equity - next_wallet_unit)
    max_avail = max(0.0, available_balance - 1.0)
    raw_amt = min(float(vault_delta), max_excess, max_avail)
    transfer_amt = float(int(raw_amt * 100.0)) / 100.0  # floor to 2 decimals
    if transfer_amt < 1.0:
        return 0.0, f"skipped (safe transferable amount ${transfer_amt:.2f} < $1.00)"

    to_acct = (os.getenv("BYBIT_SWEEP_TO_ACCOUNT", "").strip() or "FUND").upper()

    if mode in ("internal", "inter", "same_uid"):
        try:
            resp = await broker.create_internal_transfer(
                amount=transfer_amt,
                coin="USDT",
                from_account_type="UNIFIED",
                to_account_type=to_acct,
            )
            status = str((resp.get("result") or {}).get("status") or "OK")
            return transfer_amt, f"internal UNIFIED->{to_acct} ${transfer_amt:.2f} ({status})"
        except Exception as exc:
            return 0.0, f"internal transfer failed: {exc}"

    if mode in ("universal", "sub_to_main", "main", "true", "1", "yes"):
        m_key = os.getenv("BYBIT_MASTER_API_KEY", "").strip()
        m_sec = os.getenv("BYBIT_MASTER_API_SECRET", "").strip()
        sub_uid_raw = os.getenv("BYBIT_SUB_UID", "").strip()
        main_uid_raw = os.getenv("BYBIT_MAIN_UID", "").strip()
        if not (m_key and m_sec and sub_uid_raw and main_uid_raw):
            return (
                0.0,
                "universal transfer skipped: set BYBIT_MASTER_API_KEY, BYBIT_MASTER_API_SECRET, "
                "BYBIT_SUB_UID, and BYBIT_MAIN_UID in .env",
            )
        try:
            sub_uid = int(sub_uid_raw)
            main_uid = int(main_uid_raw)
        except ValueError:
            return 0.0, "universal transfer skipped: BYBIT_SUB_UID and BYBIT_MAIN_UID must be numeric UIDs"

        try:
            if master_broker_factory is not None:
                master_broker = master_broker_factory(m_key, m_sec)
            else:
                master_broker = BybitLiveBroker(
                    config=config,
                    api_key=m_key,
                    api_secret=m_sec,
                    testnet=testnet,
                    base_url=base_url,
                )
            async with master_broker as mb:
                resp = await mb.create_universal_transfer(
                    amount=transfer_amt,
                    from_member_id=sub_uid,
                    to_member_id=main_uid,
                    coin="USDT",
                    from_account_type="UNIFIED",
                    to_account_type=to_acct,
                )
            status = str((resp.get("result") or {}).get("status") or "OK")
            return (
                transfer_amt,
                f"universal Sub({sub_uid}) UNIFIED->Main({main_uid}) {to_acct} ${transfer_amt:.2f} ({status})",
            )
        except Exception as exc:
            return 0.0, f"universal transfer failed: {exc}"

    return 0.0, f"unknown BYBIT_AUTO_SWEEP_TRANSFER mode: {mode}"


def adjust_live_entry_price(
    intent: OrderIntent,
    mark_price: float,
    round_price_fn: Any,
    offset_pct: float = 0.0003,
    max_chase_pct: float = 0.006,
) -> OrderIntent:
    """Adjust a live OPEN_LAYER limit price around current ``mark_price`` for fast fills.

    The strategy computes ``intent.limit_price`` from the last CLOSED 5m candle's close.
    In live trading, 5–15 seconds can pass before the order reaches Bybit, during which
    price often pulls away from a wick extreme and leaves a passive limit unfilled.

    - LONG : if ``mark_price`` is at/below signal or within ``max_chase_pct`` above signal,
      place a marketable limit at ``mark_price * (1 + offset_pct)`` for immediate fill.
    - SHORT: if ``mark_price`` is at/above signal or within ``max_chase_pct`` below signal,
      place a marketable limit at ``mark_price * (1 - offset_pct)`` for immediate fill.
    - If price already ran further than ``max_chase_pct`` away from the signal, keep the
      original ``intent.limit_price`` as a passive limit (auto-cancelled in 3 min) rather
      than chasing a poor fill.
    """
    if intent.action != OrderAction.OPEN_LAYER or mark_price <= 0.0:
        return intent

    signal_px = limit_or(intent.limit_price, mark_price)
    if signal_px <= 0.0:
        return intent

    if intent.side == Side.LONG:
        chase = (mark_price - signal_px) / signal_px
        if chase > max_chase_pct:
            return intent
        raw_px = mark_price * (1.0 + max(0.0, offset_pct))
    else:
        chase = (signal_px - mark_price) / signal_px
        if chase > max_chase_pct:
            return intent
        raw_px = mark_price * (1.0 - max(0.0, offset_pct))

    adj_px = float(round_price_fn(intent.symbol, raw_px))
    if adj_px <= 0.0:
        return intent
    return intent.model_copy(update={"limit_price": adj_px})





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
    base_url = os.getenv("BYBIT_BASE_URL", "").strip() or None
    testnet, net_error = resolve_live_network(
        mainnet_flag=bool(args.mainnet),
        base_url=base_url,
        env_testnet_raw=os.getenv("BYBIT_TESTNET", ""),
        config_testnet=config.exchange.testnet,
    )
    if net_error:
        print(f"ERROR: {net_error}", file=sys.stderr)
        return 2

    ai_gate = _build_ai_gate(config, force_mock=False)
    news_fetcher = NewsFetcher()
    strategy = AdaptiveHedgeMartingaleStrategy(config)
    risk_manager = RiskManager(config)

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
        risk_state: dict[str, Any] | None = None,
        sweep_state: dict[str, Any] | None = None,
    ) -> None:
        u_pnl = 0.0
        for s, p in pos_map_cur.items():
            px = prices_cur.get(s, 0.0)
            if px > 0.0:
                u_pnl += p.long_leg.unrealized_pnl(px) + p.short_leg.unrealized_pnl(px)
        sw = dict(sweep_state or {})
        payload = {
            "mode": live_mode_label,
            "updated_at_ms": ts_ms,
            "cash": eq - u_pnl,
            "total_equity": eq,
            "unrealized_pnl": u_pnl,
            "vault_swept_total": float(sw.get("vault_swept_total", 0.0)),
            "sweep_count": int(sw.get("sweep_count", 0)),
            "blowup_count": int(sw.get("blowup_count", 0)),
            "active_wallet_unit": float(sw.get("wallet_unit", 0.0)),
            "sweep_state": sw,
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
            # Circuit-breaker anchor & cooldown survive restarts (see hydrate block)
            "risk_state": dict(risk_state or {}),
        }
        state_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, indent=2)
        tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
        for attempt in range(5):
            try:
                tmp_path.write_text(encoded, encoding="utf-8")
                os.replace(tmp_path, state_path)
                return
            except PermissionError:
                if attempt < 4:
                    time.sleep(0.05 * (attempt + 1))
                else:
                    try:
                        state_path.write_text(encoded, encoding="utf-8")
                    except OSError as exc:
                        logger.warning("Skipping live_state.json write (file locked/disk error): %s", exc)
                    finally:
                        try:
                            if tmp_path.exists():
                                tmp_path.unlink()
                        except OSError:
                            pass
            except OSError as exc:
                logger.error("Skipping live_state.json write (disk full or I/O error): %s", exc)
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                return

    kline_cache: dict[tuple[str, str], tuple[int, list[Candle]]] = {}

    async def _get_cached_klines(
        sym: str, interval: str, lookback_ms: int, ttl_ms: int, now_ms: int
    ) -> list[Candle]:
        key = (sym, interval)
        cached = kline_cache.get(key)
        if cached is not None and (now_ms - cached[0]) < ttl_ms and cached[1]:
            return cached[1]
        # Blocking HTTP runs in a worker thread so the event loop (AI timeouts,
        # order calls) is never frozen by a slow public endpoint.
        data = await asyncio.to_thread(
            fetcher.fetch_klines, sym, interval, now_ms - lookback_ms, now_ms
        )
        await asyncio.sleep(0.15)
        if data:
            kline_cache[key] = (now_ms, data)
            return data
        return cached[1] if cached is not None else []

    funding_cache: dict[str, tuple[int, float | None]] = {}

    async def _get_latest_funding_rate(sym: str, now_ms: int) -> float | None:
        cached_f = funding_cache.get(sym)
        if cached_f is not None and (now_ms - cached_f[0]) < 600_000:
            return cached_f[1]
        rate: float | None = None
        try:
            rows = await asyncio.to_thread(
                fetcher.fetch_funding_history, sym, now_ms - 24 * 3_600_000, now_ms
            )
            if rows:
                rate = float(rows[-1]["funding_rate"])
        except Exception as exc:
            logger.warning("Funding rate fetch failed for %s: %s", sym, exc)
        funding_cache[sym] = (now_ms, rate)
        return rate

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
        # Persisted per-leg metadata across polls & restarts:
        # key=(sym, side) -> {layers, last_entry_price, first_entry_time_ms, trailing_active, trailing_extreme_price}
        live_leg_meta: dict[tuple[str, str], dict[str, Any]] = {}
        # Pending non-reduceOnly limit entry orders awaiting actual exchange fill:
        # key=(sym, side) -> {target_layer, price, placed_ms, prev_qty}
        pending_entry_orders: dict[tuple[str, str], dict[str, Any]] = {}
        # Track last closed 5m candle timestamp evaluated per (sym, side) for backtest parity
        last_eval_bar_ts: dict[tuple[str, str], int] = {}

        ps_cfg = config.risk.profit_sweep
        live_sweep = SweepWallet.from_config(ps_cfg, init_eq)
        cycle_anchor_equity = init_eq
        active_wallet_unit = live_sweep.wallet_unit if ps_cfg.enabled else init_eq
        peak_equity = max(init_eq, 1.0)
        last_sizing_equity = (
            min(init_eq, active_wallet_unit) if ps_cfg.enabled else init_eq
        )
        stale_entry_ms = 180_000  # Auto-cancel unfilled limit entry orders after 3 minutes

        # Only closes realized after this process started may fund a partial unwind.
        # Older Bybit closed-pnl rows (imported on first sync) must never trigger orders.
        session_start_ms = utc_now_ms()

        # Hydrate persisted layers, trailing state, first_entry_time_ms,
        # circuit-breaker state (peak equity anchor + cooldown), and Profit-Sweep compounding state
        if state_path.exists():
            try:
                prev_state = json.loads(state_path.read_text(encoding="utf-8"))
                saved_risk, restored_peak = hydrate_live_risk_state(
                    prev_state, risk_manager, utc_now_ms()
                )
                if restored_peak is not None:
                    peak_equity = max(peak_equity, restored_peak)
                if saved_risk:
                    logger.warning(
                        "Restored circuit-breaker cooldown from %s: trading paused until %s ms",
                        state_path,
                        risk_manager.cooldown_until_ms,
                    )
                saved_sweep = prev_state.get("sweep_state")
                if ps_cfg.enabled and isinstance(saved_sweep, dict) and saved_sweep:
                    live_sweep.restore(saved_sweep)
                    active_wallet_unit = live_sweep.wallet_unit
                    last_sizing_equity = min(init_eq, active_wallet_unit)
                    if saved_sweep.get("cycle_anchor_equity") is not None:
                        try:
                            anc = float(saved_sweep["cycle_anchor_equity"])
                            if anc > 0.0:
                                cycle_anchor_equity = anc
                        except (TypeError, ValueError):
                            pass
                    logger.info(
                        "Restored Profit-Sweep state: wallet_unit=$%.2f vault=$%.2f sweeps=%d blowups=%d",
                        live_sweep.wallet_unit,
                        live_sweep.vault_swept_total,
                        live_sweep.sweep_count,
                        live_sweep.blowup_count,
                    )
                    # If the previous session suffered a blowup and saved a stale pre-blowup
                    # peak_equity while no cooldown is active, re-anchor peak_equity to init_eq
                    # so the new Profit-Sweep cycle does not instantly lock into CB cooldown.
                    has_saved_open = any(
                        float(((p_d or {}).get("long_leg") or {}).get("qty") or 0.0) > 0.0
                        or float(((p_d or {}).get("short_leg") or {}).get("qty") or 0.0) > 0.0
                        for p_d in (prev_state.get("positions") or {}).values()
                    )
                    cb_denom = min(peak_equity, active_wallet_unit) if active_wallet_unit > 0 else peak_equity
                    cb_thresh = config.risk.circuit_breaker_dd_pct * cb_denom
                    if (
                        not saved_risk
                        and not has_saved_open
                        and live_sweep.blowup_count > 0
                        and (peak_equity - init_eq) >= cb_thresh
                    ):
                        logger.warning(
                            "Resetting stale pre-blowup peak_equity ($%.2f -> $%.2f) for clean new Profit-Sweep cycle",
                            peak_equity,
                            init_eq,
                        )
                        peak_equity = max(init_eq, 1.0)
                for s_name, p_dict in (prev_state.get("positions") or {}).items():
                    for lk, sd_name in (("long_leg", "LONG"), ("short_leg", "SHORT")):
                        ld = p_dict.get(lk) or {}
                        if float(ld.get("qty") or 0.0) > 0.0:
                            l_cnt = max(1, int(ld.get("layers") or 1))
                            l_px = float(ld.get("last_entry_price") or ld.get("avg_price") or 0.0)
                            if l_px > 0.0:
                                live_leg_meta[(s_name, sd_name)] = {
                                    "layers": l_cnt,
                                    "last_entry_price": l_px,
                                    "first_entry_time_ms": ld.get("first_entry_time_ms"),
                                    "trailing_active": bool(ld.get("trailing_active", False)),
                                    "trailing_extreme_price": ld.get("trailing_extreme_price"),
                                }
            except Exception:
                pass

        async def _sync_closed_pnl_from_bybit(now_ms_val: int, force: bool = False) -> list[TradeRecord]:
            nonlocal last_closed_pnl_sync_ms
            if not force and (now_ms_val - last_closed_pnl_sync_ms) < 45_000:
                return []
            last_closed_pnl_sync_ms = now_ms_val
            try:
                rows = await broker.get_closed_pnl(limit=50)
            except Exception as exc:
                logger.warning("Failed to sync Bybit closed PnL: %s", exc)
                return []
            added = sync_bybit_closed_pnl_records(rows, live_trades, history_path)
            if added:
                logger.info("Synced %d closed trade(s) from Bybit closed-pnl history", added)
                return list(live_trades[-added:])
            return []

        try:
            while True:
                now_ms = utc_now_ms()
                poll_sleep = max(1.0, float(config.exchange.poll_interval_seconds))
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

                # 1. Fetch positions & wallet safely (never crash loop on transient network glitch)
                try:
                    raw_positions = await broker.get_positions()
                    wallet = await broker.get_wallet_balance()
                except Exception as exc:
                    logger.warning("Transient Bybit API error fetching positions/wallet (retrying in %.0fs): %s", poll_sleep, exc)
                    await asyncio.sleep(poll_sleep)
                    continue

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
                        meta = live_leg_meta.get(leg_key) or {}
                        prev_qty_seen = prev_pos_sizes.get(leg_key, 0.0)
                        pend = pending_entry_orders.get(leg_key)

                        # Confirm actual exchange fill when position size grows!
                        if pend is not None and size > prev_qty_seen + 1e-9:
                            meta["layers"] = max(1, int(pend["target_layer"]))
                            meta["last_entry_price"] = float(pend["price"])
                            if not meta.get("first_entry_time_ms"):
                                meta["first_entry_time_ms"] = now_ms
                            meta["trailing_active"] = False
                            meta["trailing_extreme_price"] = None
                            pending_entry_orders.pop(leg_key, None)
                            logger.info(
                                "Confirmed Bybit fill: %s %s L%d qty=%.6f avg=%.4f",
                                sym,
                                leg.side.value,
                                meta["layers"],
                                size,
                                avg_px,
                            )

                        leg.qty = size
                        leg.avg_price = avg_px
                        if meta.get("layers"):
                            leg.layers = max(1, int(meta["layers"]))
                        else:
                            # No persisted state for an existing position (fresh install,
                            # lost live_state.json): infer depth from size instead of L1.
                            est_px = avg_px if avg_px > 0 else mark_px
                            est_alloc = last_sizing_equity * config.symbols[sym].allocation
                            leg.layers = strategy.estimate_layers_from_qty(sym, size, est_px, est_alloc)
                            logger.warning(
                                "No saved layer state for %s %s (qty=%.6f); estimated L%d from size",
                                sym,
                                leg.side.value,
                                size,
                                leg.layers,
                            )
                        leg.last_entry_price = float(meta.get("last_entry_price") or avg_px)
                        leg.first_entry_time_ms = meta.get("first_entry_time_ms") or now_ms
                        leg.trailing_active = bool(meta.get("trailing_active", False))
                        leg.trailing_extreme_price = meta.get("trailing_extreme_price")
                        # Sync cumulative funding/realised fee drag from Bybit V5 curRealisedPnl for L4+ breakeven TP
                        cur_realised = float(row.get("curRealisedPnl") or 0.0)
                        leg.accumulated_funding = cur_realised if cur_realised < 0.0 else 0.0
                        live_leg_meta[leg_key] = {
                            "layers": leg.layers,
                            "last_entry_price": leg.last_entry_price,
                            "first_entry_time_ms": leg.first_entry_time_ms,
                            "trailing_active": leg.trailing_active,
                            "trailing_extreme_price": leg.trailing_extreme_price,
                        }
                        cur_pos_sizes[leg_key] = size

                # Clear meta for positions that are now flat
                for stale_key in [k for k in live_leg_meta if k not in cur_pos_sizes]:
                    live_leg_meta.pop(stale_key, None)
                    active_tp_orders.pop(stale_key, None)

                # Detect if any open position closed or shrank since last poll
                position_closed = any(
                    prev_qty > cur_pos_sizes.get(k, 0.0) + 1e-9
                    for k, prev_qty in prev_pos_sizes.items()
                )
                prev_pos_sizes = cur_pos_sizes

                # 2. Fetch resting open orders, reconcile bot TP orders, guard & auto-cancel stale entry orders
                normalized_open_orders: list[dict] = []
                resting_entry_keys: set[tuple[str, str]] = set()
                resting_entry_notional: float = 0.0
                exchange_bot_tps: dict[tuple[str, str], tuple[float, float, str]] = {}
                open_orders_ok = False
                try:
                    raw_open_orders = await broker.get_open_orders(limit=50)
                    open_orders_ok = True
                    for o in raw_open_orders:
                        o_sym = str(o.get("symbol", ""))
                        o_qty = float(o.get("qty", 0) or 0)
                        o_px = float(o.get("price", 0) or 0)
                        o_side = str(o.get("side", ""))
                        o_pos_idx = int(o.get("positionIdx", 0) or 0)
                        o_reduce = bool(o.get("reduceOnly", False))
                        o_id = str(o.get("orderId") or "")
                        o_link = str(o.get("orderLinkId") or o_id)
                        o_created = int(o.get("createdTime") or 0)

                        if not o_reduce and o_sym in pos_map and o_qty > 0:
                            entry_side_str = (
                                "LONG"
                                if (o_pos_idx == 1 or (o_pos_idx == 0 and o_side.lower() == "buy"))
                                else "SHORT"
                            )
                            ekey = (o_sym, entry_side_str)
                            # Auto-cancel stale unfilled limit entry orders (>3 min) to prevent late double fills
                            if o_created > 0 and (now_ms - o_created) >= stale_entry_ms and o_id:
                                try:
                                    await broker.cancel_order(o_sym, order_id=o_id)
                                    pending_entry_orders.pop(ekey, None)
                                    logger.info(
                                        "Cancelled stale unfilled entry order %s (%s %s qty=%s age=%.0fs)",
                                        o_id,
                                        o_sym,
                                        entry_side_str,
                                        o_qty,
                                        (now_ms - o_created) / 1000.0,
                                    )
                                    continue
                                except Exception as exc:
                                    logger.warning("Failed to cancel stale entry order %s: %s", o_id, exc)
                            resting_entry_keys.add(ekey)
                            resting_entry_notional += o_qty * (o_px if o_px > 0 else mark_prices.get(o_sym, 0.0))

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
                                "createdTime": o_created,
                            }
                        )
                        # Only recognize bot-managed TP orders (tp-/exit- prefix) so manual user orders aren't misclassified
                        if (
                            o_reduce
                            and o_sym in pos_map
                            and o_qty > 0
                            and o_px > 0
                            and o_link.startswith(("tp-", "exit-"))
                        ):
                            leg_side_str = (
                                "LONG"
                                if (o_pos_idx == 1 or (o_pos_idx == 0 and o_side.lower() == "sell"))
                                else "SHORT"
                            )
                            exchange_bot_tps[(o_sym, leg_side_str)] = (o_qty, o_px, o_link)
                except Exception as exc:
                    logger.warning("Failed to fetch Bybit open orders: %s", exc)

                if open_orders_ok:
                    # Drop any stale TP entries (e.g., manually cancelled on Bybit) so sync_preplaced_tp re-places them
                    active_tp_orders.clear()
                    active_tp_orders.update(exchange_bot_tps)

                # Drop pending markers that no longer have a resting order on exchange (cancelled/expired)
                for pkey in list(pending_entry_orders.keys()):
                    if pkey not in resting_entry_keys and (now_ms - int(pending_entry_orders[pkey].get("placed_ms", 0))) > 30_000:
                        pending_entry_orders.pop(pkey, None)

                # 3. Sync closed PnL from Bybit & run Hedge Partial Unwind on profitable closes
                newly_closed = await _sync_closed_pnl_from_bybit(
                    now_ms, force=(last_closed_pnl_sync_ms == 0 or position_closed)
                )
                for closed_rec in select_unwind_sources(newly_closed, session_start_ms):
                    if closed_rec.symbol in pos_map:
                        opp_leg = (
                            pos_map[closed_rec.symbol].short_leg
                            if closed_rec.side == Side.LONG
                            else pos_map[closed_rec.symbol].long_leg
                        )
                        mpx = mark_prices.get(closed_rec.symbol, 0.0)
                        unwind_intent = risk_manager.compute_partial_unwind(
                            closed_rec.realized_pnl, opp_leg, mpx, closed_rec.symbol
                        )
                        if unwind_intent is not None:
                            try:
                                await broker.place_order(unwind_intent, reduce_only=True)
                                logger.info(
                                    "Executed live partial unwind: %s %s qty=%.6f (from +$%.2f profit)",
                                    unwind_intent.symbol,
                                    unwind_intent.side.value,
                                    unwind_intent.qty,
                                    closed_rec.realized_pnl,
                                )
                            except Exception as exc:
                                logger.warning("Live partial unwind failed: %s", exc)

                total_equity, available_balance = _extract_wallet_balances(
                    wallet, config.risk.initial_capital
                )
                peak_equity = max(peak_equity, total_equity)

                # Profit-Sweep wallet cap & live compounding (10% step-up on sweep, 10%-of-remaining on blowup)
                all_legs_flat = all(
                    (not p.long_leg.is_open and not p.short_leg.is_open)
                    for p in pos_map.values()
                )
                if ps_cfg.enabled:
                    prev_anchor = cycle_anchor_equity
                    cycle_anchor_equity, sw_event, sw_vault_delta = update_live_sweep_state(
                        live_sweep,
                        ps_cfg,
                        total_equity,
                        cycle_anchor_equity,
                        all_flat=all_legs_flat,
                    )
                    active_wallet_unit = live_sweep.wallet_unit
                    if sw_event == "sweep":
                        transferred_amt, xfer_msg = await execute_auto_sweep_transfer(
                            broker=broker,
                            config=config,
                            vault_delta=sw_vault_delta,
                            total_equity=total_equity,
                            available_balance=available_balance,
                            next_wallet_unit=live_sweep.wallet_unit,
                            testnet=testnet,
                            base_url=base_url,
                        )
                        if transferred_amt > 0.0:
                            # Account balance immediately drops by transferred_amt; adjust both
                            # cycle anchor and CB peak_equity so the transfer is never misread as a loss.
                            total_equity = max(0.0, total_equity - transferred_amt)
                            available_balance = max(0.0, available_balance - transferred_amt)
                            cycle_anchor_equity = max(0.0, cycle_anchor_equity - transferred_amt)
                            peak_equity = max(total_equity, peak_equity - transferred_amt, 1.0)
                            logger.info(
                                "[PROFIT-SWEEP #%d AUTO-TRANSFER OK] %s | next wallet_unit=$%.2f (vault total=$%.2f)",
                                live_sweep.sweep_count,
                                xfer_msg,
                                live_sweep.wallet_unit,
                                live_sweep.vault_swept_total,
                            )
                        else:
                            logger.info(
                                "[PROFIT-SWEEP #%d] Equity $%.2f reached target! "
                                "Transfer ~$%.2f to Funding/Main vault (%s) -> next active wallet_unit=$%.2f (vault total=$%.2f)",
                                live_sweep.sweep_count,
                                total_equity,
                                sw_vault_delta,
                                xfer_msg,
                                live_sweep.wallet_unit,
                                live_sweep.vault_swept_total,
                            )
                    elif sw_event == "blowup":
                        # Start the resized next Profit-Sweep cycle from a clean peak_equity anchor
                        peak_equity = max(total_equity, 1.0)
                        logger.warning(
                            "[PROFIT-SWEEP BLOWUP #%d] Equity dropped to $%.2f -> "
                            "resized next active wallet_unit=$%.2f (remaining vault=$%.2f)",
                            live_sweep.blowup_count,
                            total_equity,
                            live_sweep.wallet_unit,
                            live_sweep.vault_swept_total,
                        )
                    elif cycle_anchor_equity < prev_anchor and all_legs_flat:
                        # User manually withdrew swept profits to Funding/Main while flat:
                        # lower peak_equity so the withdrawal is not counted as drawdown.
                        withdrawn = prev_anchor - cycle_anchor_equity
                        peak_equity = max(total_equity, peak_equity - withdrawn, 1.0)
                    sizing_equity = min(total_equity, active_wallet_unit)
                else:
                    sizing_equity = total_equity
                last_sizing_equity = sizing_equity

                def _current_sweep_dict() -> dict[str, Any]:
                    d = live_sweep.to_dict()
                    d["cycle_anchor_equity"] = cycle_anchor_equity
                    return d

                # 4. Real-money Circuit Breaker check (closes all positions & enters cooldown on severe DD)
                u_pnl_total = sum(
                    (p.long_leg.unrealized_pnl(mark_prices.get(s, 0.0)) + p.short_leg.unrealized_pnl(mark_prices.get(s, 0.0)))
                    for s, p in pos_map.items()
                    if mark_prices.get(s, 0.0) > 0.0
                )
                # With Profit-Sweep the bot only risks active_wallet_unit, so both realized
                # drawdown from peak_equity and unrealized loss are scaled against active_wallet_unit.
                cb_risk_unit = active_wallet_unit if ps_cfg.enabled else None
                was_in_cooldown = risk_manager.is_in_cooldown(now_ms)
                if risk_manager.check_circuit_breaker(
                    total_equity,
                    peak_equity,
                    u_pnl_total,
                    now_ms,
                    risk_unit_equity=cb_risk_unit,
                ):
                    has_any_open = any(p.long_leg.is_open or p.short_leg.is_open for p in pos_map.values())
                    if not was_in_cooldown:
                        logger.critical(
                            "CIRCUIT BREAKER TRIGGERED! equity=%.2f peak=%.2f uPnL=%.2f open=%s -> pausing %.1fh",
                            total_equity,
                            peak_equity,
                            u_pnl_total,
                            has_any_open,
                            config.risk.circuit_breaker_cooldown_hours,
                        )
                        # Always reset peak_equity on a new CB trigger (even if flat) so
                        # cooldown expiration does not immediately re-trigger CB forever.
                        peak_equity = max(total_equity, 1.0)
                    if has_any_open:
                        for o in normalized_open_orders:
                            o_sym = str(o.get("symbol", ""))
                            o_link = str(o.get("orderLinkId", ""))
                            if o_sym and o_link:
                                try:
                                    await broker.cancel_order(o_sym, order_link_id=o_link)
                                except Exception:
                                    pass
                        for s_cb, p_cb in pos_map.items():
                            for leg_cb in (p_cb.long_leg, p_cb.short_leg):
                                if not leg_cb.is_open:
                                    continue
                                cb_intent = OrderIntent(
                                    symbol=s_cb,
                                    side=leg_cb.side,
                                    action=OrderAction.CIRCUIT_BREAKER,
                                    qty=leg_cb.qty,
                                    limit_price=None,
                                    is_maker=False,
                                    target_layer=leg_cb.layers,
                                    reason="Live circuit breaker emergency flatten",
                                )
                                try:
                                    await broker.place_order(cb_intent, reduce_only=True)
                                except Exception as exc:
                                    logger.error("Circuit breaker close failed for %s %s: %s", s_cb, leg_cb.side.value, exc)
                        peak_equity = max(total_equity, 1.0)

                _save_live_state(
                    total_equity,
                    pos_map,
                    mark_prices,
                    now_ms,
                    open_orders_cur=normalized_open_orders,
                    risk_state={
                        "peak_equity": peak_equity,
                        "cooldown_until_ms": risk_manager.cooldown_until_ms,
                    },
                    sweep_state=_current_sweep_dict(),
                )

                if risk_manager.is_in_cooldown(now_ms):
                    rem_min = max(0.0, ((risk_manager.cooldown_until_ms or now_ms) - now_ms) / 60_000.0)
                    if (now_ms // 300_000) != ((now_ms - int(poll_sleep * 1000)) // 300_000):
                        logger.info(
                            "Circuit-breaker cooldown active (%.1f min remaining) — entries paused",
                            rem_min,
                        )
                else:
                    for sym in config.symbols:
                        c5 = await _get_cached_klines(sym, "5m", 12 * 3_600_000, 15_000, now_ms)
                        c1h_raw = await _get_cached_klines(sym, "1h", 180 * 3_600_000, 300_000, now_ms)
                        c4h_raw = await _get_cached_klines(sym, "4h", 480 * 3_600_000, 900_000, now_ms)
                        if not c5:
                            continue
                        mark_prices.setdefault(sym, c5[-1].close)

                        # Use CLOSED candles only for every signal timeframe (backtest parity:
                        # the engine only reads a 1h/4h bar once it has fully closed)
                        closed_c5 = closed_bars(c5, 300_000, now_ms)
                        c1h = closed_bars(c1h_raw, 3_600_000, now_ms)
                        c4h = closed_bars(c4h_raw, 14_400_000, now_ms)
                        snap_5m = compute_snapshot(closed_c5, config.strategy)
                        if snap_5m is None:
                            continue
                        prev_snap = compute_snapshot(closed_c5[:-1], config.strategy) if len(closed_c5) >= 2 else None
                        closed_bar_ts = closed_c5[-1].timestamp
                        regime_1h = classify_regime_1h(c1h, config.strategy)
                        macro_bull_4h = is_macro_bull_4h(c4h, config.strategy)
                        structure = analyze_market_structure(c1h, c4h, config.strategy)

                        for leg in (pos_map[sym].long_leg, pos_map[sym].short_leg):
                            leg_key = (sym, leg.side.value)
                            if leg.is_open:
                                # Time-exit safety check (if max_hold_hours > 0)
                                if risk_manager.check_time_exit(leg, now_ms):
                                    te_intent = OrderIntent(
                                        symbol=sym,
                                        side=leg.side,
                                        action=OrderAction.TIME_EXIT,
                                        qty=leg.qty,
                                        limit_price=None,
                                        is_maker=False,
                                        target_layer=leg.layers,
                                        reason=f"Live time exit exceeded {config.risk.max_hold_hours}h",
                                    )
                                    try:
                                        await broker.place_order(te_intent, reduce_only=True)
                                        logger.info("Executed time exit for %s %s qty=%.6f", sym, leg.side.value, leg.qty)
                                    except Exception as exc:
                                        logger.warning("Time exit failed for %s %s: %s", sym, leg.side.value, exc)
                                    continue

                                exit_intent = strategy.evaluate_exit(
                                    sym, leg, c5[-1], snap_5m, config.exchange
                                )
                                # Persist updated trailing stop state across polls
                                if leg_key in live_leg_meta:
                                    live_leg_meta[leg_key]["trailing_active"] = leg.trailing_active
                                    live_leg_meta[leg_key]["trailing_extreme_price"] = leg.trailing_extreme_price

                                if exit_intent is not None:
                                    tp_key = (sym, leg.side.value)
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

                            # Prevent duplicate entry stacking while a limit entry order is already resting/pending
                            if leg_key in resting_entry_keys or leg_key in pending_entry_orders:
                                continue

                            # Evaluate entry/DCA once per newly closed 5m candle (matches backtest engine)
                            if last_eval_bar_ts.get(leg_key) == closed_bar_ts:
                                continue

                            intent = strategy.evaluate_entry_and_dca(
                                sym,
                                leg,
                                regime_1h,
                                closed_c5,
                                snap_5m,
                                prev_snap,
                                sizing_equity * config.symbols[sym].allocation,
                                macro_bull_4h=macro_bull_4h,
                                structure=structure,
                            )
                            last_eval_bar_ts[leg_key] = closed_bar_ts
                            if intent is None:
                                continue

                            ok, risk_reason = risk_manager.check_entry_limits(
                                sym, intent, pos_map, mark_prices, sizing_equity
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
                                c15_raw = await _get_cached_klines(
                                    sym, "15m", 60 * 3_600_000, 180_000, now_ms
                                )
                                funding_rate = await _get_latest_funding_rate(sym, now_ms)
                                try:
                                    headlines = await asyncio.to_thread(
                                        news_fetcher.fetch_headlines,
                                        5,
                                        [sym.replace("USDT", "").replace("USDC", "")],
                                    )
                                except Exception as exc:
                                    logger.warning("News fetch failed: %s", exc)
                                    headlines = []
                                ctx = build_live_market_context(
                                    symbol=sym,
                                    timestamp_ms=now_ms,
                                    mark_price=mark_prices[sym],
                                    regime_1h=regime_1h,
                                    candles_by_tf={
                                        "5m": closed_c5,
                                        "15m": closed_bars(c15_raw, 900_000, now_ms),
                                        "1h": c1h,
                                        "4h": c4h,
                                    },
                                    params=config.strategy,
                                    positions=pos_map[sym],
                                    total_equity=sizing_equity,
                                    leverage=config.exchange.leverage,
                                    funding_rate=funding_rate,
                                    structure=structure,
                                    news_headlines=headlines,
                                    intent=intent,
                                )
                                # Periodic AI regime check (cached regime_refresh_minutes) so an
                                # EXTREME_RISK verdict also blocks L1/L2 entries, as in the backtest.
                                # Only for entries that get no AI review of their own (L3+ reviews
                                # already return a regime). These checks draw on a separate
                                # "background" quota, so they can never use up the L3+ review quota.
                                if not intent.requires_ai_review:
                                    await ai_gate.refresh_regime_if_needed(sym, ctx)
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
                                # Re-round when the gate resized the order, exactly as the
                                # backtest and paper paths do; an unrounded qty is rejected
                                # by Bybit (10001 qty step).
                                final_intent = apply_gate_result(strategy, sym, intent, gated)
                                if final_intent is None:
                                    continue
                                intent = final_intent
                            intent = adjust_live_entry_price(
                                intent,
                                mark_prices[sym],
                                strategy.round_price,
                            )
                            entry_px = limit_or(intent.limit_price, mark_prices[sym])
                            est_margin = (
                                (intent.qty * entry_px + resting_entry_notional)
                                / max(config.exchange.leverage, 1)
                            )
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
                            # Do NOT falsely increment leg.qty/avg_price/layers before Bybit confirms fill!
                            # Track as pending until exchange position size grows on next poll.
                            pending_entry_orders[leg_key] = {
                                "target_layer": intent.target_layer,
                                "price": entry_px,
                                "placed_ms": now_ms,
                                "prev_qty": leg.qty,
                            }
                            resting_entry_keys.add(leg_key)
                            resting_entry_notional += intent.qty * entry_px
                            available_balance = max(
                                0.0,
                                available_balance - (intent.qty * entry_px) / max(config.exchange.leverage, 1),
                            )

                _save_live_state(
                    total_equity,
                    pos_map,
                    mark_prices,
                    now_ms,
                    open_orders_cur=normalized_open_orders,
                    risk_state={
                        "peak_equity": peak_equity,
                        "cooldown_until_ms": risk_manager.cooldown_until_ms,
                    },
                    sweep_state=_current_sweep_dict(),
                )

                if args.duration is not None and (asyncio.get_running_loop().time() - start_time) >= args.duration:
                    break
                await asyncio.sleep(poll_sleep)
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
    bt.add_argument(
        "--fill-model",
        choices=["conservative", "optimistic"],
        default=None,
        help="Override backtest.fill_model (default from YAML: conservative)",
    )
    bt.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Path to settings YAML")
    bt.add_argument("--output", type=str, default=None, help="Output path for JSON/text report")

    # paper subcommand
    pp = sub.add_parser("paper", help="Run live Bybit WebSocket paper trading loop")
    pp.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Path to settings YAML")
    pp.add_argument("--state", type=str, default=None, help="Optional state persistence JSON path")
    pp.add_argument("--no-ai", action="store_true", help="Disable AI Review Gate")
    pp.add_argument("--no-warmup", action="store_true", help="Skip REST historical candle warmup")
    pp.add_argument("--duration", type=float, default=None, help="Optional run duration in seconds")

    # live subcommand
    lv = sub.add_parser("live", help="Run live Bybit V5 order execution (requires --confirm-live)")
    lv.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Path to settings YAML")
    lv.add_argument("--state", type=str, default="live_state.json", help="Path to live state JSON snapshot")
    lv.add_argument("--confirm-live", action="store_true", help="Explicit confirmation required for live trading")
    lv.add_argument("--mainnet", action="store_true", help="Force Bybit mainnet (overrides testnet config)")
    lv.add_argument("--duration", type=float, default=None, help="Optional run duration in seconds")

    # ai-regime subcommand (A+B Hybrid ML + LLM Regime Switching Paper Mode)
    ar = sub.add_parser("ai-regime", help="Run A+B Hybrid AI Regime-Switching paper trading loop")
    ar.add_argument("--state", type=str, default="logs/ai_regime_paper_state.json", help="State JSON path")
    ar.add_argument("--capital", type=float, default=10_000.0, help="Initial virtual capital in USDT")
    ar.add_argument("--poll-seconds", type=int, default=300, help="Polling interval in seconds (default: 300)")
    ar.add_argument("--duration", type=float, default=None, help="Optional run duration in seconds")
    ar.add_argument("--dd-brake", action="store_true", help="Enable VolTarget 60% + Drawdown Brake safety scaling")
    ar.add_argument("--vol-target", type=float, default=0.60, help="Annualized target volatility when --dd-brake is on")
    ar.add_argument("--max-leverage", type=float, default=2.5, help="Max dynamic leverage when --dd-brake is on")

    # ross subcommand (Ross Cameron 1H EMA200 12-coin & 15m In-Play Scanner)
    rc = sub.add_parser("ross", help="Run Ross Cameron auto-trading loop (1h_ema200 | scanner_15m)")
    rc.add_argument("--variant", type=str, choices=["1h_ema200", "scanner_15m"], default="1h_ema200")
    rc.add_argument("--mode", type=str, choices=["paper", "live"], default="paper")
    rc.add_argument("--mainnet", action="store_true", help="Trade on Bybit mainnet when --mode live")
    rc.add_argument("--state", type=str, default=None, help="Optional state JSON path")
    rc.add_argument("--capital", type=float, default=10_000.0, help="Initial capital in paper mode")
    rc.add_argument("--poll-seconds", type=float, default=60.0, help="Scan interval in seconds")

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
    if args.command == "ai-regime":
        from src.strategy.ai_regime_switcher import run_ai_regime_paper_loop

        return asyncio.run(
            run_ai_regime_paper_loop(
                state_path=args.state,
                initial_capital=args.capital,
                poll_seconds=args.poll_seconds,
                duration=args.duration,
                dd_brake=args.dd_brake,
                vol_target=args.vol_target,
                max_leverage=args.max_leverage,
            )
        )
    if args.command == "ross":
        from src.strategy.ross_cameron import run_ross_cameron_loop

        return asyncio.run(
            run_ross_cameron_loop(
                variant=args.variant,
                mode=args.mode,
                state_path=args.state,
                initial_capital=args.capital,
                mainnet=args.mainnet,
                poll_seconds=args.poll_seconds,
            )
        )

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
