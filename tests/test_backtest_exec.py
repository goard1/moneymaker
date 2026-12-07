"""Integration and unit tests for backtest engine, reporting, paper broker, live broker, and CLI runner."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.ai.gate import AIReviewGate, ShadowLogger
from src.ai.providers import MockAIReviewer
from src.backtest.engine import HedgeBacktestEngine
from src.backtest.report import format_backtest_report, save_backtest_report
from src.data.synthetic import (
    generate_synthetic_1m_candles,
    generate_synthetic_funding,
)
from src.execution.bybit_broker import BybitLiveBroker
from src.execution.paper_broker import PaperBroker
from src.execution.runner import main as runner_main
from src.models import (
    AIDecision,
    AIDecisionType,
    AppConfig,
    Candle,
    MarketRegime,
    OrderAction,
    OrderIntent,
    Side,
)

BASE_TS = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC (exact 8h boundary)
ONE_MIN_MS = 60_000


def _load_config() -> AppConfig:
    return AppConfig.from_yaml("config/settings.yaml")


def _make_single_symbol_config(
    symbol: str = "BTCUSDT",
    initial_capital: float = 10_000.0,
    leverage: int = 10,
    cb_dd_pct: float = 0.20,
    max_hold_hours: float = 72.0,
) -> AppConfig:
    cfg = _load_config()
    cfg.symbols = {symbol: cfg.symbols[symbol].model_copy(update={"allocation": 1.0})}
    cfg.exchange.leverage = leverage
    cfg.risk.initial_capital = initial_capital
    cfg.risk.circuit_breaker_dd_pct = cb_dd_pct
    cfg.risk.max_hold_hours = max_hold_hours
    return cfg


def _build_5m_oscillation_candles(
    num_5m: int = 60,
    start_price: float = 42_000.0,
    drop_at_end: bool = False,
    pump_at_end: bool = False,
) -> list[Candle]:
    """Generate deterministic 5m candles with enough warmup and optional sharp move at the end."""
    candles: list[Candle] = []
    price = start_price
    for i in range(num_5m):
        ts = BASE_TS + i * 5 * ONE_MIN_MS
        if i < num_5m - 8:
            delta = 30.0 if (i % 2 == 0) else -30.0
        elif drop_at_end:
            delta = -240.0
        elif pump_at_end:
            delta = 240.0
        else:
            delta = 0.0
        open_px = price
        close_px = max(100.0, price + delta)
        high_px = max(open_px, close_px) + 40.0
        low_px = min(open_px, close_px) - 40.0
        candles.append(
            Candle(
                timestamp=ts,
                open=open_px,
                high=high_px,
                low=low_px,
                close=close_px,
                volume=500.0,
            )
        )
        price = close_px
    return candles


class TestHedgeBacktestEngine:
    def test_full_mixed_regime_hedge_backtest_and_report(self, tmp_path: Path) -> None:
        cfg = _load_config()
        cfg.risk.initial_capital = 10_000.0  # Ensure 2% per-symbol L1 notional exceeds Bybit min_qty
        num_candles = 7 * 1440
        candles_by_symbol: dict[str, list[Candle]] = {}
        funding_by_symbol: dict[str, list[dict[str, Any]]] = {}

        start_prices = {"BTCUSDT": 42_000.0, "ETHUSDT": 2_400.0, "SOLUSDT": 100.0}
        for idx, sym in enumerate(cfg.symbols):
            c1m = generate_synthetic_1m_candles(
                num_candles=num_candles,
                start_ms=BASE_TS,
                start_price=start_prices[sym],
                regime="mixed",
                seed=100 + idx,
                volatility_1m=0.0022,
            )
            candles_by_symbol[sym] = c1m
            funding_by_symbol[sym] = generate_synthetic_funding(
                start_ms=c1m[0].timestamp,
                end_ms=c1m[-1].timestamp,
                symbol=sym,
                base_rate=0.00015,
                seed=100 + idx,
                candles_1m=c1m,
            )

        engine = HedgeBacktestEngine(cfg)
        result = engine.run(candles_by_symbol, funding_by_symbol=funding_by_symbol)

        assert result.initial_capital == 10_000.0
        assert len(result.equity_curve) == num_candles
        assert result.total_trades > 0
        assert result.closing_trades > 0
        assert result.total_fees_paid > 0.0
        assert result.total_funding_paid != 0.0
        assert result.max_drawdown_pct >= 0.0
        assert result.max_layer_reached >= 1
        assert sum(result.layer_distribution.values()) > 0

        # Verify Hedge Mode engaged both LONG and SHORT sides across the run
        sides_traded = {t.side for t in result.trades}
        assert Side.LONG in sides_traded
        assert Side.SHORT in sides_traded

        # Verify report formatting and saving
        report_text = format_backtest_report(result)
        assert "BACKTEST PERFORMANCE SUMMARY" in report_text
        assert "Max Drawdown %" in report_text
        assert "Layer Distribution" in report_text

        json_path, txt_path = save_backtest_report(result, tmp_path / "bt_report.json")
        assert json_path.exists()
        assert txt_path.exists()
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["total_trades"] == result.total_trades

    def test_partial_unwind_triggered_when_opposite_leg_layer3_plus(self) -> None:
        """Verify Hedge Mode partial unwind triggers when opposite leg is >= L3 and winning leg closes TP."""
        cfg = _make_single_symbol_config(initial_capital=25_000.0, cb_dd_pct=0.90)
        cfg.strategy.entry_atr_mult = 0.2
        cfg.strategy.rsi_oversold = 48.0
        cfg.strategy.rsi_overbought = 52.0
        cfg.strategy.layer_atr_gaps = [0.2, 0.2, 0.5, 1.0, 2.0]
        cfg.strategy.tp_light_activation_atr = 0.5
        cfg.strategy.tp_light_trail_atr = 0.2
        cfg.strategy.tp_mid_pct = 0.05  # Keep LONG L3 open during moderate bounce so SHORT TP can unwind it

        candles: list[Candle] = []
        price = 40_000.0
        t = BASE_TS

        def add_1m(open_p: float, close_p: float, high_pad: float = 15.0, low_pad: float = 15.0) -> None:
            nonlocal t, price
            candles.append(
                Candle(
                    timestamp=t,
                    open=open_p,
                    high=max(open_p, close_p) + high_pad,
                    low=min(open_p, close_p) - low_pad,
                    close=close_p,
                    volume=200.0,
                )
            )
            price = close_p
            t += ONE_MIN_MS

        # Warmup: 250 minutes (50 5m bars) gentle oscillation
        for i in range(250):
            step = 20.0 if (i % 6 < 3) else -20.0
            add_1m(price, price + step)

        # Drop to trigger LONG L1 -> L2 -> deeper dip -> green 5m reversal bar for LONG L3
        for _ in range(25):
            add_1m(price, price - 100.0)
        # Green 5m reversal bar for LONG L3
        for _ in range(5):
            add_1m(price, price + 10.0)

        # Let 5m EMA(20) settle near the lower range via small sideways oscillation
        for i in range(150):
            step = 15.0 if (i % 4 < 2) else -15.0
            add_1m(price, price + step)

        # Sharp 15m bounce (+450, still well below LONG L3 avg_price) to trigger SHORT L1
        for _ in range(15):
            add_1m(price, price + 30.0)

        # Drop for SHORT L1 trailing TP activation, then slight tick up to hit trailing stop
        for _ in range(15):
            add_1m(price, price - 35.0)
        for _ in range(5):
            add_1m(price, price + 25.0)

        engine = HedgeBacktestEngine(cfg)
        result = engine.run({"BTCUSDT": candles})

        assert result.total_trades >= 4
        assert result.max_layer_reached >= 3
        assert result.partial_unwind_count >= 1
        assert any(tr.action == OrderAction.PARTIAL_UNWIND for tr in result.trades)

    def test_forced_mmr_liquidation_in_backtest(self) -> None:
        """Extreme single-bar crash triggers MMR liquidation when circuit breaker is high."""
        cfg = _make_single_symbol_config(
            initial_capital=10_000.0,
            leverage=10,
            cb_dd_pct=0.95,  # disable CB so isolated leg MMR liquidation fires first
        )
        cfg.exchange.margin_mode = "isolated"
        cfg.backtest.fill_model = "optimistic"  # scenario tests liquidation math, not fills
        cfg.strategy.entry_atr_mult = 0.2
        cfg.strategy.rsi_oversold = 48.0

        candles: list[Candle] = []
        price = 40_000.0
        t = BASE_TS

        for i in range(250):
            step = 15.0 if (i % 4 < 2) else -15.0
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 25.0,
                    low=price - 25.0,
                    close=price + step,
                    volume=100.0,
                )
            )
            price += step
            t += ONE_MIN_MS

        # 5m dip to trigger LONG L1 entry
        for _ in range(5):
            next_px = price - 120.0
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 5.0,
                    low=next_px - 5.0,
                    close=next_px,
                    volume=200.0,
                )
            )
            price = next_px
            t += ONE_MIN_MS

        # Sudden flash wick down -15% (10x leverage liquidates around -9.05%)
        crash_low = price * 0.85
        candles.append(
            Candle(
                timestamp=t,
                open=price,
                high=price,
                low=crash_low,
                close=price * 0.88,
                volume=1000.0,
            )
        )

        engine = HedgeBacktestEngine(cfg)
        result = engine.run({"BTCUSDT": candles})

        assert result.liquidations >= 1
        assert any("MMR Liquidation" in tr.reason for tr in result.trades)

    def test_circuit_breaker_and_cooldown_in_backtest(self) -> None:
        """Account drawdown >= 20% triggers circuit breaker, flattens positions, and enforces cooldown."""
        cfg = _make_single_symbol_config(
            initial_capital=10_000.0,
            leverage=2,
            cb_dd_pct=0.20,
        )
        cfg.strategy.base_notional_pct = 1.5  # 1.5x notional => -15% move causes -22.5% equity DD
        cfg.risk.max_symbol_margin_pct = 0.90
        cfg.risk.max_account_effective_leverage = 9.0
        cfg.exchange.maintenance_margin_rate = 0.001
        cfg.strategy.entry_atr_mult = 0.2
        cfg.strategy.rsi_oversold = 48.0

        candles: list[Candle] = []
        price = 40_000.0
        t = BASE_TS

        for i in range(250):
            step = 15.0 if (i % 4 < 2) else -15.0
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 20.0,
                    low=price - 20.0,
                    close=price + step,
                    volume=100.0,
                )
            )
            price += step
            t += ONE_MIN_MS

        # Trigger LONG L1
        for _ in range(5):
            next_px = price - 100.0
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 5.0,
                    low=next_px - 5.0,
                    close=next_px,
                    volume=200.0,
                )
            )
            price = next_px
            t += ONE_MIN_MS

        # Drop ~16% over 10 minutes -> triggers 20% equity circuit breaker before 2x MMR liq (~50%)
        for _ in range(10):
            next_px = price * 0.983
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price,
                    low=next_px,
                    close=next_px,
                    volume=500.0,
                )
            )
            price = next_px
            t += ONE_MIN_MS

        # Extra 30 minutes of bars during cooldown: verify no new OPEN_LAYER trades happen during cooldown
        for _ in range(30):
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 10.0,
                    low=price - 10.0,
                    close=price - 5.0,
                    volume=100.0,
                )
            )
            price -= 5.0
            t += ONE_MIN_MS

        engine = HedgeBacktestEngine(cfg)
        result = engine.run({"BTCUSDT": candles})

        assert result.circuit_breakers >= 1
        cb_trades = [t_rec for t_rec in result.trades if t_rec.action == OrderAction.CIRCUIT_BREAKER]
        assert len(cb_trades) >= 1
        cb_time = cb_trades[0].timestamp_ms
        opens_after_cb = [
            t_rec
            for t_rec in result.trades
            if t_rec.action == OrderAction.OPEN_LAYER and t_rec.timestamp_ms > cb_time
        ]
        assert opens_after_cb == []

    def test_backtest_with_ai_gate_extreme_risk_blocks_entries(self) -> None:
        cfg = _make_single_symbol_config()
        c1m = generate_synthetic_1m_candles(
            num_candles=1500,
            start_ms=BASE_TS,
            start_price=42_000.0,
            regime="mixed",
            seed=7,
        )
        reviewer = MockAIReviewer(
            regime_decision=AIDecision(
                decision=AIDecisionType.REJECT,
                size_multiplier=0.0,
                regime=MarketRegime.EXTREME_RISK,
                confidence=0.99,
                reason="Test halt",
            )
        )
        gate = AIReviewGate(reviewer, cfg.ai_gate)
        engine = HedgeBacktestEngine(cfg)
        result = engine.run({"BTCUSDT": c1m}, use_ai_gate=True, ai_gate=gate)

        assert result.total_trades == 0
        assert result.final_equity == pytest.approx(cfg.risk.initial_capital)


class TestPaperBroker:
    def test_paper_broker_ai_gate_shadow_and_failsafe(self, tmp_path: Path) -> None:
        async def _run() -> None:
            cfg = _make_single_symbol_config(initial_capital=10_000.0)
            cfg.strategy.entry_atr_mult = 0.2
            cfg.strategy.rsi_oversold = 48.0
            cfg.strategy.layer_atr_gaps = [0.2, 0.2, 0.5, 1.0, 2.0]
            cfg.ai_gate.require_ai_on_countertrend = True
            cfg.ai_gate.shadow_mode = True
            # This test is about the AI gate, so entries fill at once (no resting orders).
            cfg.backtest.fill_model = "optimistic"

            shadow_path = tmp_path / "shadow.jsonl"
            shadow_logger = ShadowLogger(log_path=shadow_path, eval_horizon_ms=60_000)

            reject_reviewer = MockAIReviewer(
                entry_decision=AIDecision(
                    decision=AIDecisionType.REJECT,
                    size_multiplier=0.0,
                    regime=MarketRegime.RANGE,
                    confidence=0.9,
                    reason="Mock veto layer 3 DCA",
                )
            )
            gate = AIReviewGate(reject_reviewer, cfg.ai_gate, shadow_logger=shadow_logger)
            state_path = tmp_path / "paper_state.json"
            broker = PaperBroker(cfg, ai_gate=gate, state_path=state_path)

            c5 = _build_5m_oscillation_candles(num_5m=60, start_price=42_000.0, drop_at_end=True)
            c1h_range = [
                Candle(
                    timestamp=BASE_TS - (35 - i) * 3_600_000,
                    open=42_000.0,
                    high=42_050.0,
                    low=41_950.0,
                    close=42_000.0 + (20.0 if i % 2 == 0 else -20.0),
                    volume=1000.0,
                )
                for i in range(35)
            ]

            # L1 opens (bypasses AI)
            trades_l1 = await broker.on_5m_close(
                "BTCUSDT",
                candles_5m=c5,
                candles_15m=c5[::3],
                candles_1h=c1h_range,
                candles_4h=c1h_range,
                news_headlines=["Bitcoin trading steady"],
            )
            assert len(trades_l1) >= 1
            assert broker.positions["BTCUSDT"].long_leg.layers == 1

            # L2 opens (bypasses AI)
            last_c = c5[-1]
            c5_l2 = c5 + [
                Candle(
                    timestamp=last_c.timestamp + 300_000,
                    open=last_c.close,
                    high=last_c.close + 10.0,
                    low=last_c.close - 500.0,
                    close=last_c.close - 480.0,
                    volume=600.0,
                )
            ]
            trades_l2 = await broker.on_5m_close("BTCUSDT", candles_5m=c5_l2, candles_1h=c1h_range)
            assert len(trades_l2) == 1
            assert broker.positions["BTCUSDT"].long_leg.layers == 2

            # L3 reversal bar -> requires AI -> rejected & logged to shadow
            prev2 = c5_l2[-1]
            c5_l3_drop = c5_l2 + [
                Candle(
                    timestamp=prev2.timestamp + 300_000,
                    open=prev2.close,
                    high=prev2.close + 5.0,
                    low=prev2.close - 600.0,
                    close=prev2.close - 580.0,
                    volume=700.0,
                )
            ]
            prev3 = c5_l3_drop[-1]
            c5_l3_rev = c5_l3_drop + [
                Candle(
                    timestamp=prev3.timestamp + 300_000,
                    open=prev3.close,
                    high=prev3.close + 150.0,
                    low=prev3.close - 10.0,
                    close=prev3.close + 120.0,
                    volume=750.0,
                )
            ]

            trades_l3 = await broker.on_5m_close("BTCUSDT", candles_5m=c5_l3_rev, candles_1h=c1h_range)
            assert trades_l3 == []
            assert broker.positions["BTCUSDT"].long_leg.layers == 2
            assert len(shadow_logger.events) == 1
            assert shadow_logger.events[0].decision == AIDecisionType.REJECT
            assert shadow_path.exists()

            # Advance 1m tick beyond eval_horizon_ms (60s) -> shadow counterfactual evaluated
            await broker.on_1m_tick(
                "BTCUSDT",
                Candle(
                    timestamp=c5_l3_rev[-1].timestamp + 120_000,
                    open=c5_l3_rev[-1].close,
                    high=c5_l3_rev[-1].close + 20.0,
                    low=c5_l3_rev[-1].close - 200.0,
                    close=c5_l3_rev[-1].close - 180.0,
                    volume=100.0,
                ),
            )
            assert shadow_logger.events[0].evaluated is True
            assert state_path.exists()

            # Test funding settlement in PaperBroker
            cash_before_funding = broker.cash
            broker.apply_funding("BTCUSDT", rate=0.001, timestamp_ms=BASE_TS + 8 * 3_600_000)
            assert broker.cash < cash_before_funding
            assert broker.total_funding_paid > 0.0

            # Test fail-safe on reviewer exception
            failing_gate = AIReviewGate(
                MockAIReviewer(raise_error=RuntimeError("API timeout")),
                cfg.ai_gate,
                shadow_logger=shadow_logger,
            )
            broker.ai_gate = failing_gate
            trades_failsafe = await broker.on_5m_close("BTCUSDT", candles_5m=c5_l3_rev, candles_1h=c1h_range)
            assert trades_failsafe == []
            assert broker.positions["BTCUSDT"].long_leg.layers == 2
            assert len(shadow_logger.events) == 2
            assert shadow_logger.events[-1].is_fallback is True

        asyncio.run(_run())


class TestBybitLiveBroker:
    def test_hmac_signing_and_hedge_mode_orders(self, caplog: pytest.LogCaptureFixture) -> None:
        async def _run() -> None:
            cfg = _load_config()
            api_key = "test_bybit_key_123"
            api_secret = "super_secret_hmac_key_xyz"
            fixed_ts = 1_704_067_200_123
            recorded_requests: list[dict[str, Any]] = []

            def handler(request: httpx.Request) -> httpx.Response:
                body_text = request.content.decode("utf-8") if request.content else ""
                recorded_requests.append(
                    {
                        "method": request.method,
                        "url": str(request.url),
                        "path": request.url.path,
                        "query": request.url.query.decode("utf-8"),
                        "headers": dict(request.headers),
                        "body": body_text,
                    }
                )
                if request.url.path == "/v5/position/list":
                    return httpx.Response(
                        200,
                        json={
                            "retCode": 0,
                            "retMsg": "OK",
                            "result": {"list": [{"symbol": "BTCUSDT", "size": "0.01", "positionIdx": 1}]},
                        },
                    )
                if request.url.path == "/v5/account/wallet-balance":
                    return httpx.Response(
                        200,
                        json={"retCode": 0, "retMsg": "OK", "result": {"list": [{"totalEquity": "1000.0"}]}},
                    )
                return httpx.Response(
                    200,
                    json={"retCode": 0, "retMsg": "OK", "result": {"orderId": "ord-1"}},
                )

            transport = httpx.MockTransport(handler)
            caplog.set_level(logging.DEBUG)

            async with BybitLiveBroker(
                config=cfg,
                api_key=api_key,
                api_secret=api_secret,
                testnet=True,
                transport=transport,
                time_provider=lambda: fixed_ts,
            ) as broker:
                await broker.set_hedge_mode(coin="USDT")
                await broker.set_leverage("BTCUSDT", 10)

                long_open = OrderIntent(
                    symbol="BTCUSDT",
                    side=Side.LONG,
                    action=OrderAction.OPEN_LAYER,
                    qty=0.005,
                    limit_price=42000.0,
                    is_maker=True,
                    target_layer=1,
                )
                await broker.place_order(long_open)

                short_open = OrderIntent(
                    symbol="BTCUSDT",
                    side=Side.SHORT,
                    action=OrderAction.OPEN_LAYER,
                    qty=0.005,
                    limit_price=42500.0,
                    is_maker=True,
                    target_layer=1,
                )
                await broker.place_order(short_open)

                long_close = OrderIntent(
                    symbol="BTCUSDT",
                    side=Side.LONG,
                    action=OrderAction.CLOSE_TP,
                    qty=0.005,
                    limit_price=42400.0,
                    is_maker=True,
                    target_layer=1,
                )
                await broker.place_order(long_close)

                short_close = OrderIntent(
                    symbol="BTCUSDT",
                    side=Side.SHORT,
                    action=OrderAction.PARTIAL_UNWIND,
                    qty=0.002,
                    limit_price=None,
                    is_maker=False,
                    target_layer=3,
                )
                await broker.place_order(short_close)

                await broker.cancel_order("BTCUSDT", order_id="ord-1")
                positions = await broker.get_positions("BTCUSDT")
                wallet = await broker.get_wallet_balance()

            assert len(positions) == 1
            assert "list" in wallet
            assert len(recorded_requests) == 9

            # Verify HMAC-SHA256 signatures for every request (POST & GET)
            for req in recorded_requests:
                hdrs = {k.lower(): v for k, v in req["headers"].items()}
                assert hdrs["x-bapi-api-key"] == api_key
                assert hdrs["x-bapi-timestamp"] == str(fixed_ts)
                assert hdrs["x-bapi-recv-window"] == "5000"
                payload_part = req["query"] if req["method"] == "GET" else req["body"]
                expected_msg = f"{fixed_ts}{api_key}5000{payload_part}"
                expected_sig = hmac.new(
                    api_secret.encode("utf-8"),
                    expected_msg.encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()
                assert hdrs["x-bapi-sign"] == expected_sig

            # Verify switch-mode & order payloads
            switch_body = json.loads(recorded_requests[0]["body"])
            assert switch_body["mode"] == 3

            long_open_body = json.loads(recorded_requests[2]["body"])
            assert long_open_body["positionIdx"] == 1
            assert long_open_body["side"] == "Buy"
            assert long_open_body["reduceOnly"] is False
            assert long_open_body["orderType"] == "Limit"

            short_open_body = json.loads(recorded_requests[3]["body"])
            assert short_open_body["positionIdx"] == 2
            assert short_open_body["side"] == "Sell"
            assert short_open_body["reduceOnly"] is False

            long_close_body = json.loads(recorded_requests[4]["body"])
            assert long_close_body["positionIdx"] == 1
            assert long_close_body["side"] == "Sell"
            assert long_close_body["reduceOnly"] is True

            short_close_body = json.loads(recorded_requests[5]["body"])
            assert short_close_body["positionIdx"] == 2
            assert short_close_body["side"] == "Buy"
            assert short_close_body["reduceOnly"] is True
            assert short_close_body["orderType"] == "Market"

            # Ensure secrets never appear in logs
            assert api_secret not in caplog.text

        asyncio.run(_run())


class TestRunnerCLI:
    def test_cli_backtest_synthetic_smoke(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        out_json = tmp_path / "cli_bt.json"
        exit_code = runner_main(
            [
                "backtest",
                "--synthetic",
                "--days",
                "2",
                "--config",
                "config/settings.yaml",
                "--output",
                str(out_json),
            ]
        )
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "BACKTEST PERFORMANCE SUMMARY" in captured.out
        assert out_json.exists()
        assert out_json.with_suffix(".txt").exists()

    def test_cli_live_requires_confirm_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = runner_main(["live", "--config", "config/settings.yaml"])
        assert exit_code != 0
        captured = capsys.readouterr()
        assert "--confirm-live" in captured.err

    def test_cli_module_subprocess_smoke(self, tmp_path: Path) -> None:
        out_json = tmp_path / "sub_bt.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.execution.runner",
                "backtest",
                "--synthetic",
                "--days",
                "1",
                "--output",
                str(out_json),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "BACKTEST PERFORMANCE SUMMARY" in proc.stdout
        assert out_json.exists()


class TestAdditionalEdgeCases:
    def test_time_exit_triggered_in_backtest(self) -> None:
        cfg = _make_single_symbol_config(initial_capital=10_000.0, max_hold_hours=1.0, cb_dd_pct=0.90)
        cfg.strategy.entry_atr_mult = 0.2
        cfg.strategy.rsi_oversold = 48.0
        cfg.strategy.tp_light_activation_atr = 50.0  # prevent TP so time exit triggers

        candles: list[Candle] = []
        price = 40_000.0
        t = BASE_TS

        for i in range(250):
            step = 15.0 if (i % 4 < 2) else -15.0
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 20.0,
                    low=price - 20.0,
                    close=price + step,
                    volume=100.0,
                )
            )
            price += step
            t += ONE_MIN_MS

        # Trigger LONG L1
        for _ in range(5):
            next_px = price - 100.0
            candles.append(
                Candle(timestamp=t, open=price, high=price + 5.0, low=next_px - 5.0, close=next_px, volume=200.0)
            )
            price = next_px
            t += ONE_MIN_MS

        # Hold flat for 75 minutes (> max_hold_hours=1.0)
        for _ in range(75):
            candles.append(
                Candle(timestamp=t, open=price, high=price + 5.0, low=price - 5.0, close=price, volume=100.0)
            )
            t += ONE_MIN_MS

        engine = HedgeBacktestEngine(cfg)
        result = engine.run({"BTCUSDT": candles})
        assert any(tr.action == OrderAction.TIME_EXIT for tr in result.trades)

    def test_backtest_with_ai_gate_inside_running_event_loop(self) -> None:
        async def _run() -> None:
            cfg = _make_single_symbol_config(initial_capital=10_000.0)
            c1m = generate_synthetic_1m_candles(
                num_candles=600,
                start_ms=BASE_TS,
                start_price=42_000.0,
                regime="mixed",
                seed=11,
            )
            gate = AIReviewGate(MockAIReviewer(), cfg.ai_gate)
            engine = HedgeBacktestEngine(cfg)
            result = engine.run({"BTCUSDT": c1m}, use_ai_gate=True, ai_gate=gate)
            assert len(result.equity_curve) == 600

        asyncio.run(_run())

    def test_paper_broker_ws_message_dispatch_and_state_restore(self, tmp_path: Path) -> None:
        async def _run() -> None:
            cfg = _make_single_symbol_config(initial_capital=10_000.0)
            state_path = tmp_path / "ws_state.json"
            broker = PaperBroker(cfg, state_path=state_path)

            await broker._handle_ws_message(
                json.dumps(
                    {
                        "topic": "tickers.BTCUSDT",
                        "data": {"markPrice": "42500.5", "fundingRate": "0.0002", "openInterest": "12345.0"},
                    }
                )
            )
            assert broker.mark_prices["BTCUSDT"] == pytest.approx(42500.5)
            assert broker.funding_rates["BTCUSDT"] == pytest.approx(0.0002)

            await broker._handle_ws_message(
                json.dumps(
                    {
                        "topic": "kline.1.BTCUSDT",
                        "data": [
                            {
                                "start": BASE_TS,
                                "open": "42500",
                                "high": "42550",
                                "low": "42480",
                                "close": "42520",
                                "volume": "10.5",
                                "confirm": True,
                            }
                        ],
                    }
                )
            )
            assert len(broker.candles_1m["BTCUSDT"]) == 1
            assert state_path.exists()

            restored = PaperBroker(cfg, state_path=state_path)
            assert restored.mark_prices["BTCUSDT"] == pytest.approx(42520.0)

        asyncio.run(_run())

    def test_bybit_broker_idempotent_codes_and_error(self) -> None:
        async def _run() -> None:
            cfg = _load_config()

            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v5/position/switch-mode":
                    return httpx.Response(200, json={"retCode": 110025, "retMsg": "Position mode is not modified"})
                return httpx.Response(200, json={"retCode": 10001, "retMsg": "Invalid parameter"})

            async with BybitLiveBroker(
                config=cfg,
                api_key="key",
                api_secret="secret",
                testnet=True,
                transport=httpx.MockTransport(handler),
            ) as broker:
                res = await broker.set_hedge_mode()
                assert res["retCode"] == 110025

                with pytest.raises(Exception, match="retCode=10001"):
                    await broker.get_wallet_balance()

        asyncio.run(_run())

    def test_cross_margin_avoids_isolated_liquidation(self) -> None:
        """Cross margin uses full account equity so a -15% small-leg wick does not liquidate."""
        cfg = _make_single_symbol_config(
            initial_capital=10_000.0,
            leverage=10,
            cb_dd_pct=0.95,
        )
        cfg.exchange.margin_mode = "cross"
        cfg.strategy.entry_atr_mult = 0.2
        cfg.strategy.rsi_oversold = 48.0

        candles: list[Candle] = []
        price = 40_000.0
        t = BASE_TS

        for i in range(250):
            step = 15.0 if (i % 4 < 2) else -15.0
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 25.0,
                    low=price - 25.0,
                    close=price + step,
                    volume=100.0,
                )
            )
            price += step
            t += ONE_MIN_MS

        for _ in range(5):
            next_px = price - 120.0
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 5.0,
                    low=next_px - 5.0,
                    close=next_px,
                    volume=200.0,
                )
            )
            price = next_px
            t += ONE_MIN_MS

        # Same -15% wick that liquidated in isolated mode should survive in cross mode
        candles.append(
            Candle(
                timestamp=t,
                open=price,
                high=price,
                low=price * 0.85,
                close=price * 0.88,
                volume=1000.0,
            )
        )

        result = HedgeBacktestEngine(cfg).run({"BTCUSDT": candles})
        assert result.total_trades >= 1
        assert result.liquidations == 0

    def test_profit_sweep_vault_and_paper_broker_persistence(self, tmp_path: Path) -> None:
        """Profit Sweep sweeps excess equity above sweep_target to vault and persists metrics."""
        cfg = AppConfig.from_yaml("config/settings_sweep_aggressive.yaml")
        cfg.symbols = {"XRPUSDT": cfg.symbols["XRPUSDT"]}
        cfg.symbols["XRPUSDT"].allocation = 1.0
        cfg.backtest.fill_model = "optimistic"  # scenario tests sweep accounting, not fills
        cfg.strategy.entry_atr_mult = 0.2
        cfg.strategy.rsi_oversold = 48.0
        cfg.strategy.base_notional_pct = 1.5
        cfg.strategy.tp_light_maker_pct = 0.05  # +5% maker TP
        cfg.risk.profit_sweep.wallet_unit = 1000.0
        cfg.risk.profit_sweep.sweep_target = 1050.0  # +5% on 1.5x notional (+7.5%) triggers sweep

        candles: list[Candle] = []
        price = 1.0
        t = BASE_TS

        for i in range(250):
            step = 0.004 if (i % 4 < 2) else -0.004
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 0.006,
                    low=price - 0.006,
                    close=price + step,
                    volume=5000.0,
                )
            )
            price += step
            t += ONE_MIN_MS

        # Dip on 5m bar to trigger LONG L1
        for _ in range(5):
            next_px = price - 0.015
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 0.002,
                    low=next_px - 0.002,
                    close=next_px,
                    volume=8000.0,
                )
            )
            price = next_px
            t += ONE_MIN_MS

        # Bounce +6% to hit +5% maker TP and trigger Profit Sweep
        candles.append(
            Candle(
                timestamp=t,
                open=price,
                high=price * 1.06,
                low=price,
                close=price * 1.055,
                volume=10000.0,
            )
        )

        res = HedgeBacktestEngine(cfg).run({"XRPUSDT": candles})
        assert res.sweep_count >= 1
        assert res.vault_swept_total >= 50.0
        assert res.total_capital_injected == pytest.approx(1000.0)
        report_txt = format_backtest_report(res)
        assert "Profit Sweeps" in report_txt
        assert "Vault Swept" in report_txt

        # Verify PaperBroker direct sweep + state persistence
        state_file = tmp_path / "sweep_paper_state.json"
        broker = PaperBroker(cfg, state_path=state_file)
        assert broker.profit_sweep_enabled is True
        assert broker.cash == pytest.approx(1000.0)
        broker.cash = 1120.0
        broker._check_profit_sweep_when_flat()
        # The paper broker now shares the engine's SweepWallet, so it compounds the
        # same way: part of the $120 profit is reinvested into the wallet.
        ps = cfg.risk.profit_sweep
        assert ps.compound_enabled is True
        reinvested = broker.wallet_unit - 1000.0
        assert reinvested > 0.0
        assert broker.sweep_count == 1
        assert broker.vault_swept_total + reinvested == pytest.approx(120.0)
        assert broker.cash == pytest.approx(broker.wallet_unit)
        broker.save_state(state_file)

        restored = PaperBroker(cfg, state_path=state_file)
        assert restored.sweep_count == 1
        assert restored.vault_swept_total == pytest.approx(broker.vault_swept_total)
        assert restored.wallet_unit == pytest.approx(broker.wallet_unit)
        assert restored.wallet.current_sweep_target == pytest.approx(broker.wallet.current_sweep_target)


    def test_profit_sweep_compound_reinvests_and_scales_target(self) -> None:
        cfg = AppConfig.from_yaml("config/settings_sweep_aggressive.yaml")
        cfg.symbols = {"XRPUSDT": cfg.symbols["XRPUSDT"]}
        cfg.symbols["XRPUSDT"].allocation = 1.0
        cfg.backtest.fill_model = "optimistic"  # scenario tests sweep accounting, not fills
        cfg.strategy.entry_atr_mult = 0.2
        cfg.strategy.rsi_oversold = 48.0
        cfg.strategy.base_notional_pct = 1.5
        cfg.strategy.tp_light_maker_pct = 0.05
        cfg.risk.profit_sweep.wallet_unit = 1000.0
        cfg.risk.profit_sweep.sweep_target = 1050.0
        cfg.risk.profit_sweep.compound_enabled = True
        cfg.risk.profit_sweep.compound_reinvest_pct = 0.50
        cfg.risk.profit_sweep.compound_max_mult = 2.0

        candles: list[Candle] = []
        price = 1.0
        t = BASE_TS
        for i in range(250):
            step = 0.004 if (i % 4 < 2) else -0.004
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 0.006,
                    low=price - 0.006,
                    close=price + step,
                    volume=5000.0,
                )
            )
            price += step
            t += ONE_MIN_MS
        for _ in range(5):
            next_px = price - 0.015
            candles.append(
                Candle(
                    timestamp=t,
                    open=price,
                    high=price + 0.002,
                    low=next_px - 0.002,
                    close=next_px,
                    volume=8000.0,
                )
            )
            price = next_px
            t += ONE_MIN_MS
        candles.append(
            Candle(
                timestamp=t,
                open=price,
                high=price * 1.06,
                low=price,
                close=price * 1.055,
                volume=10000.0,
            )
        )

        res = HedgeBacktestEngine(cfg).run({"XRPUSDT": candles})
        assert res.sweep_count >= 1
        assert res.vault_swept_total > 0.0
        assert res.final_equity > 1050.0

    def test_sync_preplaced_tp_places_replaces_and_cancels(self) -> None:
        from src.core.strategy import AdaptiveHedgeMartingaleStrategy
        from src.execution.runner import sync_preplaced_tp
        from src.models import PositionLeg

        class FakeBroker:
            def __init__(self) -> None:
                self.placed: list[tuple[float, float, bool, str | None]] = []
                self.cancelled: list[str | None] = []

            async def place_order(self, intent, reduce_only=None, order_link_id=None):
                self.placed.append((intent.qty, intent.limit_price or 0.0, bool(reduce_only), order_link_id))
                return {"retCode": 0}

            async def cancel_order(self, symbol: str, order_id=None, order_link_id=None):
                self.cancelled.append(order_link_id)
                return {"retCode": 0}

        cfg = _make_single_symbol_config()
        cfg.strategy.tp_light_mode = "maker_fixed"
        cfg.strategy.tp_light_maker_pct = 0.01
        cfg.exchange.preplace_tp_orders = True

        strat = AdaptiveHedgeMartingaleStrategy(cfg)
        broker = FakeBroker()
        active: dict[tuple[str, str], tuple[float, float, str]] = {}

        async def _run() -> None:
            leg = PositionLeg(symbol="BTCUSDT", side=Side.LONG, qty=0.1, avg_price=50000.0, layers=1)
            await sync_preplaced_tp(broker, strat, cfg.exchange, "BTCUSDT", leg, active, 1000)
            assert len(broker.placed) == 1
            assert broker.placed[0][0] == pytest.approx(0.1)
            assert broker.placed[0][1] == pytest.approx(50500.0)
            assert broker.placed[0][2] is True

            # Calling again with identical qty & avg_price is a no-op
            await sync_preplaced_tp(broker, strat, cfg.exchange, "BTCUSDT", leg, active, 2000)
            assert len(broker.placed) == 1

            # Changing qty/avg_price cancels previous order and places updated TP
            leg2 = PositionLeg(symbol="BTCUSDT", side=Side.LONG, qty=0.25, avg_price=49500.0, layers=2)
            await sync_preplaced_tp(broker, strat, cfg.exchange, "BTCUSDT", leg2, active, 3000)
            assert len(broker.cancelled) == 1
            assert len(broker.placed) == 2

            # Closing leg cancels remaining TP order
            leg_closed = PositionLeg(symbol="BTCUSDT", side=Side.LONG, qty=0.0, avg_price=0.0, layers=0)
            await sync_preplaced_tp(broker, strat, cfg.exchange, "BTCUSDT", leg_closed, active, 4000)
            assert len(broker.cancelled) == 2
            assert active == {}

        asyncio.run(_run())

    def test_live_trade_history_and_pnl_report(self, tmp_path: Path) -> None:
        from src.backtest.live_report import (
            append_live_trade,
            format_live_pnl_report,
            load_live_trades,
            summarize_live_trades,
        )
        from src.models import OrderAction, TradeRecord

        hist = tmp_path / "live_trades_history.jsonl"
        now_ms = 1_764_700_000_000
        t1 = TradeRecord(
            timestamp_ms=now_ms - 60_000,
            symbol="BTCUSDT",
            side=Side.LONG,
            action=OrderAction.OPEN_LAYER,
            layer=1,
            price=90000.0,
            qty=0.01,
            fee=0.18,
            realized_pnl=0.0,
            reason="L1",
        )
        t2 = TradeRecord(
            timestamp_ms=now_ms - 10_000,
            symbol="BTCUSDT",
            side=Side.LONG,
            action=OrderAction.CLOSE_TP,
            layer=1,
            price=90720.0,
            qty=0.01,
            fee=0.18,
            realized_pnl=7.02,
            reason="TP",
        )
        append_live_trade(t1, hist)
        append_live_trade(t2, hist)

        loaded = load_live_trades(hist)
        assert len(loaded) == 2

        summary = summarize_live_trades(loaded, now_ms=now_ms)
        assert summary["today"]["closing_trades"] == 1
        assert summary["today"]["realized_pnl"] == pytest.approx(7.02)
        assert summary["all_time"]["total_fees"] == pytest.approx(0.36)

        report_txt = format_live_pnl_report(loaded, now_ms=now_ms)
        assert "BTCUSDT" in report_txt
        assert "7.02" in report_txt

    def test_telegram_notifier_noop_without_creds(self) -> None:
        from src.execution.telegram_notifier import TelegramNotifier
        from src.models import OrderAction, TradeRecord

        notifier = TelegramNotifier(bot_token="", chat_id="")
        assert notifier.enabled is False
        rec = TradeRecord(
            timestamp_ms=1_764_700_000_000,
            symbol="XRPUSDT",
            side=Side.LONG,
            action=OrderAction.CLOSE_TP,
            layer=1,
            price=2.0,
            qty=100.0,
            fee=0.04,
            realized_pnl=1.56,
            reason="TP",
        )
        assert asyncio.run(notifier.notify_start(["BTCUSDT"], True, 1000.0)) is False
        assert asyncio.run(notifier.notify_trade(rec, 2005.0, sweep_target=2000.0)) is False

    def test_extract_wallet_balances_handles_uta_and_fallback(self) -> None:
        from src.execution.runner import _extract_wallet_balances

        w1 = {"list": [{"totalEquity": "1500.5", "totalAvailableBalance": "420.25"}]}
        eq1, av1 = _extract_wallet_balances(w1, 1000.0)
        assert eq1 == pytest.approx(1500.5)
        assert av1 == pytest.approx(420.25)

        w2 = {
            "list": [
                {
                    "totalEquity": "1200.0",
                    "totalAvailableBalance": "",
                    "coin": [{"coin": "USDT", "walletBalance": "1100.0", "totalPositionIM": "300.0", "totalOrderIM": "50.0"}],
                }
            ]
        }
        eq2, av2 = _extract_wallet_balances(w2, 1000.0)
        assert eq2 == pytest.approx(1200.0)
        assert av2 == pytest.approx(750.0)





