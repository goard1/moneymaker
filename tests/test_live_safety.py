"""Regression tests for live-trading safety fixes (mainnet guard, unwind sources,
circuit-breaker persistence, layer recovery, broker retries/idempotency)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from src.core.risk import RiskManager
from src.core.strategy import AdaptiveHedgeMartingaleStrategy
from src.execution.bybit_broker import BybitBrokerError, BybitLiveBroker
from src.execution.runner import (
    closed_bars,
    hydrate_live_risk_state,
    resolve_live_network,
    select_unwind_sources,
)
from src.models import AppConfig, Candle, OrderAction, OrderIntent, Side, TradeRecord


def _cfg() -> AppConfig:
    return AppConfig.from_yaml("config/settings_5m_active.yaml")


# --- 1. Mainnet guard -------------------------------------------------------


@pytest.mark.parametrize(
    "base_url,env_testnet,cfg_testnet",
    [
        (None, "false", True),  # BYBIT_TESTNET=false and no base URL -> mainnet
        (None, "", False),  # YAML exchange.testnet: false -> mainnet
        ("https://api.bybit.com", "true", True),  # explicit mainnet URL
        ("https://api.bytick.com", "true", True),  # alternate mainnet host
    ],
)
def test_mainnet_requires_explicit_flag(base_url, env_testnet, cfg_testnet) -> None:
    testnet, err = resolve_live_network(False, base_url, env_testnet, cfg_testnet)
    assert testnet is False
    assert err is not None and "--mainnet" in err


def test_mainnet_allowed_with_flag() -> None:
    testnet, err = resolve_live_network(True, "https://api.bybit.com", "false", True)
    assert testnet is False and err is None
    testnet, err = resolve_live_network(True, None, "", True)
    assert testnet is False and err is None


def test_mainnet_flag_with_demo_url_is_rejected() -> None:
    _, err = resolve_live_network(True, "https://api-demo.bybit.com", "", True)
    assert err is not None


@pytest.mark.parametrize(
    "base_url,env_testnet",
    [
        ("https://api-demo.bybit.com", "true"),
        ("https://api-testnet.bybit.com", ""),
        ("https://api-demo.bybit.com", "false"),  # demo URL wins over a stray env flag
        (None, "true"),
    ],
)
def test_demo_and_testnet_need_no_flag(base_url, env_testnet) -> None:
    testnet, err = resolve_live_network(False, base_url, env_testnet, True)
    assert testnet is True and err is None


# --- 2. Partial unwind only from this session's profits ---------------------


def _close(ts: int, pnl: float) -> TradeRecord:
    return TradeRecord(
        timestamp_ms=ts,
        symbol="BTCUSDT",
        side=Side.LONG,
        action=OrderAction.CLOSE_TP,
        layer=1,
        price=100.0,
        qty=0.01,
        realized_pnl=pnl,
    )


def test_unwind_sources_ignore_history_and_losses() -> None:
    start = 1_700_000_000_000
    rows = [_close(start - 60_000, 50.0), _close(start + 1, 10.0), _close(start + 2, -5.0)]
    picked = select_unwind_sources(rows, start)
    assert [r.timestamp_ms for r in picked] == [start + 1]


# --- 3. Circuit breaker state survives restart -----------------------------


def test_cooldown_and_peak_restored_from_state() -> None:
    rm = RiskManager(_cfg())
    now = 1_700_000_000_000
    state = {"risk_state": {"peak_equity": 12_345.0, "cooldown_until_ms": now + 3_600_000}}
    restored, peak = hydrate_live_risk_state(state, rm, now)
    assert restored is True
    assert peak == 12_345.0
    assert rm.is_in_cooldown(now + 1)
    assert not rm.is_in_cooldown(now + 3_600_001)


def test_expired_or_missing_cooldown_not_restored() -> None:
    rm = RiskManager(_cfg())
    now = 1_700_000_000_000
    restored, peak = hydrate_live_risk_state({"risk_state": {"cooldown_until_ms": now - 1}}, rm, now)
    assert restored is False and peak is None
    assert not rm.is_in_cooldown(now)
    restored, _ = hydrate_live_risk_state({}, rm, now)
    assert restored is False


# --- 4. Layer recovery without saved state ---------------------------------


def test_estimate_layers_from_qty_matches_martingale_ladder() -> None:
    cfg = _cfg()
    strat = AdaptiveHedgeMartingaleStrategy(cfg)
    price = 50_000.0
    alloc = 10_000.0 * cfg.symbols["BTCUSDT"].allocation
    base = alloc * cfg.strategy.base_notional_pct / price
    mult = cfg.strategy.martingale_mult
    cumulative = 0.0
    for layer in range(1, cfg.strategy.max_layers + 1):
        cumulative += base * mult ** (layer - 1)
        assert strat.estimate_layers_from_qty("BTCUSDT", cumulative, price, alloc) == layer
    assert strat.estimate_layers_from_qty("BTCUSDT", cumulative * 5, price, alloc) == cfg.strategy.max_layers
    assert strat.estimate_layers_from_qty("BTCUSDT", 0.0, price, alloc) == 1


# --- closed bars helper -----------------------------------------------------


def test_closed_bars_drops_forming_bar() -> None:
    bars = [Candle(timestamp=t, open=1, high=1, low=1, close=1, volume=1) for t in (0, 300_000)]
    assert len(closed_bars(bars, 300_000, 400_000)) == 1
    assert len(closed_bars(bars, 300_000, 600_000)) == 2


# --- 15. Broker retries & idempotency ---------------------------------------


def _intent() -> OrderIntent:
    return OrderIntent(
        symbol="BTCUSDT",
        side=Side.LONG,
        action=OrderAction.OPEN_LAYER,
        qty=0.01,
        limit_price=50_000.0,
        is_maker=True,
        target_layer=1,
    )


def _broker(handler) -> BybitLiveBroker:
    return BybitLiveBroker(
        _cfg(),
        api_key="k",
        api_secret="s",
        transport=httpx.MockTransport(handler),
        retry_backoff_seconds=0.0,
        time_provider=lambda: 1_700_000_000_000,
    )


def test_order_create_retries_with_same_link_id_and_accepts_duplicate() -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(200, json={"retCode": 110072, "retMsg": "OrderLinkedID is duplicate"})

    async def run() -> dict:
        async with _broker(handler) as b:
            return await b.place_order(_intent())

    payload = asyncio.run(run())
    assert payload["retCode"] == 110072
    assert len(bodies) == 2
    assert bodies[0]["orderLinkId"] == bodies[1]["orderLinkId"]
    assert bodies[0]["orderLinkId"].startswith("mm-")


def test_duplicate_link_id_on_first_attempt_is_an_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"retCode": 110072, "retMsg": "dup"})

    async def run() -> None:
        async with _broker(handler) as b:
            await b.place_order(_intent(), order_link_id="fixed")

    with pytest.raises(BybitBrokerError):
        asyncio.run(run())


def test_get_retries_on_5xx_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, json={"retCode": 0, "result": {"list": []}})

    async def run() -> list:
        async with _broker(handler) as b:
            return await b.get_positions()

    assert asyncio.run(run()) == []
    assert calls["n"] == 3


def test_get_gives_up_after_max_retries() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    async def run() -> None:
        async with _broker(handler) as b:
            await b.get_positions()

    with pytest.raises(BybitBrokerError):
        asyncio.run(run())


def test_non_retry_safe_post_is_not_retried() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadTimeout("timeout", request=request)

    async def run() -> None:
        async with _broker(handler) as b:
            await b.set_leverage("BTCUSDT", 10)

    with pytest.raises(BybitBrokerError):
        asyncio.run(run())
    assert calls["n"] == 1


def test_state_file_roundtrip_is_json(tmp_path: Path) -> None:
    # risk_state payload must stay JSON-serialisable (None cooldown allowed)
    payload = {"risk_state": {"peak_equity": 1.0, "cooldown_until_ms": None}}
    p = tmp_path / "s.json"
    p.write_text(json.dumps(payload))
    restored, peak = hydrate_live_risk_state(json.loads(p.read_text()), RiskManager(_cfg()), 0)
    assert restored is False and peak == 1.0


def test_profit_sweep_circuit_breaker_catches_realized_dd_above_wallet_unit() -> None:
    cfg = _cfg()
    cfg.risk.circuit_breaker_dd_pct = 0.20
    rm = RiskManager(cfg)

    # Account holds $5,000, active_wallet_unit is $1,000.
    # A -$150 realized loss (-15% of wallet_unit) does not trigger 20% CB.
    assert not rm.check_circuit_breaker(
        total_equity=4_850.0,
        peak_equity_or_initial=5_000.0,
        unrealized_pnl_total=0.0,
        current_time_ms=1_000,
        risk_unit_equity=1_000.0,
    )
    # A -$210 realized loss (-21% of wallet_unit) MUST trigger CB even though total_equity > wallet_unit.
    assert rm.check_circuit_breaker(
        total_equity=4_790.0,
        peak_equity_or_initial=5_000.0,
        unrealized_pnl_total=0.0,
        current_time_ms=2_000,
        risk_unit_equity=1_000.0,
    )


def test_ratchet_10pct_uncapped_and_blowup_resets_to_10pct_of_remaining() -> None:
    from src.core.ledger import SweepWallet

    cfg = AppConfig.from_yaml("config/settings_sweep_aggressive.yaml")
    ps = cfg.risk.profit_sweep
    assert ps.compound_max_mult == 0.0  # Uncapped by default

    cfg.risk.initial_capital = 1000.0
    sw = SweepWallet.from_config(ps, cfg.risk.initial_capital)

    # 1000 -> 1100 -> 1210 -> 1331 on consecutive 2x sweeps
    expected_wallets = [1100.0, 1210.0, 1331.0]
    for exp_w in expected_wallets:
        cash, ev = sw.on_flat(sw.wallet_unit * 2.0, ps)
        assert ev == "sweep"
        assert sw.wallet_unit == pytest.approx(exp_w, rel=1e-6)
        assert cash == pytest.approx(exp_w, rel=1e-6)

    # Push past $10,000 to verify NO $10,000 ceiling exists
    while sw.wallet_unit <= 10_000.0:
        sw.on_flat(sw.wallet_unit * 2.0, ps)
    assert sw.wallet_unit > 10_000.0

    # Blowup with large vault -> resets to 10% of remaining equity (vault + residual cash)
    vault_before = sw.vault_swept_total
    residual_cash = 50.0
    rem_eq = sw.account_equity(residual_cash, 0.0)
    assert rem_eq == pytest.approx(vault_before + residual_cash, rel=1e-6)
    new_cash, ev = sw.on_flat(residual_cash, ps)
    assert ev == "blowup"
    assert sw.wallet_unit == pytest.approx(rem_eq * 0.10, rel=1e-6)
    assert new_cash == pytest.approx(sw.wallet_unit, rel=1e-6)

    # Blowup when remaining equity < $10,000 -> clamps at base_wallet_unit ($1,000 floor)
    sw2 = SweepWallet.from_config(ps, 1000.0)
    sw2.on_flat(2000.0, ps)  # vault = 900, wallet = 1100
    sw2.on_flat(50.0, ps)    # remaining = 950 -> 10% = 95 -> floor $1,000
    assert sw2.wallet_unit == pytest.approx(1000.0)


def test_update_live_sweep_state_handles_3k_deposit_sweep_withdrawal_and_blowup() -> None:
    from src.core.ledger import SweepWallet
    from src.execution.runner import update_live_sweep_state

    cfg = AppConfig.from_yaml("config/settings_sweep_aggressive.yaml")
    ps = cfg.risk.profit_sweep
    sw = SweepWallet.from_config(ps, 3000.0)

    # Account starts with $3,000 while wallet_unit=$1,000: must NOT trigger false sweep on tick 1
    anchor = 3000.0
    anchor, ev, vdelta = update_live_sweep_state(sw, ps, total_equity=3000.0, cycle_anchor_equity=anchor, all_flat=True)
    assert ev is None and vdelta == 0.0 and sw.wallet_unit == pytest.approx(1000.0)

    # Real profit +$1,000 (equity reaches $4,000) -> sweep #1: $900 vault, wallet -> $1,100
    anchor, ev, vdelta = update_live_sweep_state(sw, ps, total_equity=4000.0, cycle_anchor_equity=anchor, all_flat=True)
    assert ev == "sweep"
    assert vdelta == pytest.approx(900.0)
    assert sw.wallet_unit == pytest.approx(1100.0)
    assert anchor == pytest.approx(4000.0)

    # User transfers $900 to Funding (equity drops to $3,100 >= 0.9 * 1100): re-anchors without blowup
    anchor, ev, _ = update_live_sweep_state(sw, ps, total_equity=3100.0, cycle_anchor_equity=anchor, all_flat=True)
    assert ev is None
    assert sw.blowup_count == 0
    assert anchor == pytest.approx(3100.0)

    # Simulate large vault ($25,000) then a real blowup down to $100 -> next wallet = 10% of $25,100 = $2,510
    sw.vault_swept_total = 25_000.0
    sw.wallet_unit = 3_500.0
    sw.current_sweep_target = 7_000.0
    anchor = 3_500.0
    anchor, ev, _ = update_live_sweep_state(sw, ps, total_equity=100.0, cycle_anchor_equity=anchor, all_flat=True)
    assert ev == "blowup"
    assert sw.wallet_unit == pytest.approx(2_510.0)
    # Staying at $100 on next poll must NOT double-count blowup
    anchor, ev2, _ = update_live_sweep_state(sw, ps, total_equity=100.0, cycle_anchor_equity=anchor, all_flat=True)
    assert ev2 is None
    assert sw.blowup_count == 1


def test_bybit_internal_and_universal_transfer_endpoints() -> None:
    calls: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"retCode": 0, "result": {"transferId": "ok", "status": "SUCCESS"}})

    async def run() -> None:
        async with _broker(handler) as b:
            await b.create_internal_transfer(900.0, coin="USDT", from_account_type="UNIFIED", to_account_type="FUND")
            await b.create_universal_transfer(
                900.0, from_member_id=111111, to_member_id=222222, coin="USDT",
                from_account_type="UNIFIED", to_account_type="FUND",
            )

    asyncio.run(run())
    assert calls[0][0] == "/v5/asset/transfer/inter-transfer"
    assert calls[0][1]["coin"] == "USDT"
    assert calls[0][1]["amount"] == "900"
    assert calls[0][1]["fromAccountType"] == "UNIFIED"
    assert calls[0][1]["toAccountType"] == "FUND"
    assert calls[0][1]["transferId"]

    assert calls[1][0] == "/v5/asset/transfer/universal-transfer"
    assert calls[1][1]["fromMemberId"] == 111111
    assert calls[1][1]["toMemberId"] == 222222
    assert calls[1][1]["amount"] == "900"
    assert calls[1][1]["toAccountType"] == "FUND"


def test_execute_auto_sweep_transfer_modes_and_safety_clamps(monkeypatch) -> None:
    from src.execution.runner import execute_auto_sweep_transfer

    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"retCode": 0, "result": {"transferId": "t1", "status": "SUCCESS"}})

    cfg = _cfg()

    async def run_all() -> None:
        async with _broker(handler) as sub_b:
            # 1. Default OFF -> no transfer
            monkeypatch.delenv("BYBIT_AUTO_SWEEP_TRANSFER", raising=False)
            amt, msg = await execute_auto_sweep_transfer(
                broker=sub_b, config=cfg, vault_delta=900.0,
                total_equity=2000.0, available_balance=2000.0, next_wallet_unit=1100.0,
                testnet=False, base_url="https://api.bybit.com",
            )
            assert amt == 0.0 and msg == "disabled" and not seen

            # 2. Demo trading URL -> skipped even when enabled
            monkeypatch.setenv("BYBIT_AUTO_SWEEP_TRANSFER", "internal")
            amt, msg = await execute_auto_sweep_transfer(
                broker=sub_b, config=cfg, vault_delta=900.0,
                total_equity=2000.0, available_balance=2000.0, next_wallet_unit=1100.0,
                testnet=True, base_url="https://api-demo.bybit.com",
            )
            assert amt == 0.0 and "Demo" in msg and not seen

            # 3. Internal mode -> transfers exact clamped $900 leaving $1,100 intact
            amt, msg = await execute_auto_sweep_transfer(
                broker=sub_b, config=cfg, vault_delta=950.0,
                total_equity=2000.0, available_balance=2000.0, next_wallet_unit=1100.0,
                testnet=False, base_url="https://api.bybit.com",
            )
            assert amt == pytest.approx(900.0)
            assert "internal UNIFIED->FUND" in msg
            assert seen[-1][0] == "/v5/asset/transfer/inter-transfer"
            assert seen[-1][1]["amount"] == "900"

            # 4. Universal mode (Sub -> Main FUND) using master broker
            monkeypatch.setenv("BYBIT_AUTO_SWEEP_TRANSFER", "universal")
            monkeypatch.setenv("BYBIT_MASTER_API_KEY", "master_k")
            monkeypatch.setenv("BYBIT_MASTER_API_SECRET", "master_s")
            monkeypatch.setenv("BYBIT_SUB_UID", "555001")
            monkeypatch.setenv("BYBIT_MAIN_UID", "100001")
            monkeypatch.setenv("BYBIT_SWEEP_TO_ACCOUNT", "FUND")

            amt, msg = await execute_auto_sweep_transfer(
                broker=sub_b, config=cfg, vault_delta=990.0,
                total_equity=2200.0, available_balance=2200.0, next_wallet_unit=1210.0,
                testnet=False, base_url="https://api.bybit.com",
                master_broker_factory=lambda k, s: _broker(handler),
            )
            assert amt == pytest.approx(990.0)
            assert "Sub(555001) UNIFIED->Main(100001) FUND" in msg
            assert seen[-1][0] == "/v5/asset/transfer/universal-transfer"
            assert seen[-1][1]["fromMemberId"] == 555001
            assert seen[-1][1]["toMemberId"] == 100001
            assert seen[-1][1]["amount"] == "990"

    asyncio.run(run_all())


def test_adjust_live_entry_price_marketable_and_chase_guard() -> None:
    from src.core.strategy import AdaptiveHedgeMartingaleStrategy
    from src.execution.runner import adjust_live_entry_price

    cfg = _cfg()
    strat = AdaptiveHedgeMartingaleStrategy(cfg)

    # 1. SHORT signal at 48,007.10, mark dropped 0.4% to 47,815.0 -> marketable limit 0.03% below mark
    short_intent = OrderIntent(
        symbol="BTCUSDT", side=Side.SHORT, action=OrderAction.OPEN_LAYER,
        qty=0.015, limit_price=48_007.10, is_maker=True, target_layer=2,
    )
    adj_s = adjust_live_entry_price(short_intent, 47_815.0, strat.round_price)
    assert adj_s.limit_price is not None
    assert adj_s.limit_price < 47_815.0
    assert adj_s.limit_price == pytest.approx(strat.round_price("BTCUSDT", 47_815.0 * 0.9997))

    # 2. SHORT signal at 48,007.10, mark dropped 1.5% to 47,280.0 (> 0.6% chase guard) -> keep passive 48,007.10
    adj_s_far = adjust_live_entry_price(short_intent, 47_280.0, strat.round_price)
    assert adj_s_far.limit_price == pytest.approx(48_007.10)

    # 3. LONG signal at 47,000.0, mark moved favorably DOWN to 46,800.0 -> marketable limit 0.03% above 46,800
    long_intent = OrderIntent(
        symbol="BTCUSDT", side=Side.LONG, action=OrderAction.OPEN_LAYER,
        qty=0.01, limit_price=47_000.0, is_maker=True, target_layer=1,
    )
    adj_l = adjust_live_entry_price(long_intent, 46_800.0, strat.round_price)
    assert adj_l.limit_price is not None
    assert adj_l.limit_price > 46_800.0 and adj_l.limit_price < 47_000.0

    # 4. LONG signal at 47,000.0, mark ran UP 1.0% to 47,470.0 (> 0.6% chase guard) -> keep passive 47,000.0
    adj_l_far = adjust_live_entry_price(long_intent, 47_470.0, strat.round_price)
    assert adj_l_far.limit_price == pytest.approx(47_000.0)




