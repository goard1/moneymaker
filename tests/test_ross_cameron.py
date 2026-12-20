"""Unit tests for Ross Cameron 1H EMA200 & 15m In-Play Scanner strategies."""
from __future__ import annotations

import json
from pathlib import Path

from src.execution.bot_controller import BotProcessController
from src.execution.chart_server import load_latest_bot_state
from src.models import Candle
from src.strategy.ross_cameron import (
    RossCameronPortfolioEngine,
    RossSignal,
    detect_momentum_pullback_signal,
    detect_ross_4step_signal,
)


def _bar(i: int, o: float, h: float, l: float, c: float, v: float = 100.0) -> Candle:
    return Candle(timestamp=1_700_000_000_000 + i * 900_000, open=o, high=h, low=l, close=c, volume=v)


def test_detect_momentum_pullback_bull_flag() -> None:
    candles: list[Candle] = []
    px = 100.0
    # 52 bars of realistic alternating uptrend with normal volume=100
    for i in range(52):
        step = 0.35 if i % 2 == 0 else -0.15
        o = px
        px += step
        candles.append(_bar(i, o, max(o, px) + 0.15, min(o, px) - 0.15, px, v=100.0))
    # Volume surge bar (4x average volume)
    o = px
    px += 1.2
    candles.append(_bar(52, o, px + 0.3, o - 0.2, px, v=420.0))
    # Pullback bearish bar touching EMA20 zone
    candles.append(_bar(53, px, px + 0.1, px - 2.6, px - 2.0, v=150.0))
    # Strong bullish engulfing closing above EMA20
    candles.append(_bar(54, px - 2.1, px + 0.5, px - 2.2, px + 0.3, v=260.0))

    sig = detect_momentum_pullback_signal("SOLUSDT", candles, rr_target=2.5, vol_surge_mult=2.5)
    assert sig is not None
    assert sig.side == "LONG"
    assert sig.tp > sig.entry > sig.sl
    assert "BULLFLAG" in sig.reason


def test_ross_portfolio_engine_sizing_exit_and_dashboard_sync(tmp_path: Path) -> None:
    state_file = tmp_path / "logs" / "ross_1h_state.json"
    eng = RossCameronPortfolioEngine(
        variant="1h_ema200",
        mode="paper",
        state_path=state_file,
        initial_capital=10_000.0,
        risk_pct=0.02,
    )
    sig = RossSignal(
        symbol="BTCUSDT",
        side="LONG",
        entry=50_000.0,
        sl=49_000.0,
        tp=53_000.0,
        reason="ROSS_4STEP_LONG",
        timestamp_ms=1_700_000_000_000,
    )
    pos = eng.open_position(sig)
    assert pos is not None
    # Risk $200 / $1,000 stop distance = 0.2 BTC
    assert pos["qty"] == 0.2
    eng.save_state()

    # Dashboard loader should pick up logs/ross_1h_state.json automatically
    dash = load_latest_bot_state(tmp_path)
    assert dash["connected"] is True
    assert dash["positions"]["BTCUSDT"]["long_leg"]["qty"] == 0.2

    # Hit TP -> closes position with positive net PnL
    closed = eng.check_exits({"BTCUSDT": 53_100.0})
    assert len(closed) == 1
    assert closed[0]["action"] == "CLOSE_TP"
    assert closed[0]["realized_pnl"] > 500.0
    assert "BTCUSDT" not in eng.positions


def test_bot_controller_ross_presets_runner_args(tmp_path: Path) -> None:
    ctrl = BotProcessController(tmp_path)
    ctrl.save_settings({"network": "paper", "preset": "ross_1h", "ai_mode": "local"})
    args1 = ctrl.build_runner_args(ctrl.get_settings())
    assert args1 == ["ross", "--variant", "1h_ema200", "--mode", "paper"]

    ctrl.save_settings({"network": "mainnet", "preset": "ross_scanner", "ai_mode": "local"})
    args2 = ctrl.build_runner_args(ctrl.get_settings())
    assert args2 == ["ross", "--variant", "scanner_15m", "--mode", "live", "--mainnet"]


def test_detect_ross_4step_returns_none_on_short_series() -> None:
    assert detect_ross_4step_signal("BTCUSDT", [_bar(i, 100, 101, 99, 100) for i in range(10)]) is None
