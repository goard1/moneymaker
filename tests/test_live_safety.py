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

