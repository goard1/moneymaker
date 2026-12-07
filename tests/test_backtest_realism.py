"""Backtest fill-realism, win-rate accounting and 5m-input regression tests."""

from __future__ import annotations

import pytest

from src.backtest.engine import (
    FIVE_MINUTES_MS,
    ONE_MINUTE_MS,
    HedgeBacktestEngine,
    _detect_base_interval_ms,
    _precompute_tf,
)
from src.data.synthetic import generate_synthetic_1m_candles, resample_candles
from src.models import AppConfig, OrderAction, Side


def _cfg(fill_model: str) -> AppConfig:
    cfg = AppConfig.from_yaml("config/settings_5m_active.yaml")
    cfg.symbols = {"BTCUSDT": cfg.symbols["BTCUSDT"]}
    cfg.symbols["BTCUSDT"].allocation = 1.0
    cfg.backtest.fill_model = fill_model  # type: ignore[assignment]
    return cfg


@pytest.fixture(scope="module")
def candles_1m():
    return generate_synthetic_1m_candles(
        num_candles=6 * 1440, start_ms=1_700_000_000_000 // 86_400_000 * 86_400_000,
        start_price=60_000.0, regime="mixed", seed=11,
    )


@pytest.fixture(scope="module")
def results(candles_1m):
    return {
        fm: HedgeBacktestEngine(_cfg(fm)).run({"BTCUSDT": candles_1m})
        for fm in ("optimistic", "conservative")
    }


def test_conservative_entries_fill_only_on_trade_through(results, candles_1m) -> None:
    res = results["conservative"]
    by_ts = {c.timestamp: c for c in candles_1m}
    opens = [t for t in res.trades if t.action == OrderAction.OPEN_LAYER]
    assert res.entry_orders_placed >= len(opens) > 0
    for t in opens:
        bar = by_ts[t.timestamp_ms]
        if t.side == Side.LONG:
            assert bar.low < t.price
        else:
            assert bar.high > t.price


def test_conservative_maker_tp_needs_trade_through(results, candles_1m) -> None:
    res = results["conservative"]
    by_ts = {c.timestamp: c for c in candles_1m}
    maker_tps = [
        t for t in res.trades
        if t.action == OrderAction.CLOSE_TP and abs(t.fee - t.qty * t.price * 0.0002) < 1e-9
    ]
    for t in maker_tps:
        bar = by_ts[t.timestamp_ms]
        if t.side == Side.LONG:
            assert bar.high > t.price
        else:
            assert bar.low < t.price


def test_optimistic_mode_keeps_legacy_fills(results) -> None:
    res = results["optimistic"]
    assert res.fill_model == "optimistic"
    assert res.tp_touch_no_fill == 0
    assert res.entry_orders_expired == 0
    opens = [t for t in res.trades if t.action == OrderAction.OPEN_LAYER]
    assert len(opens) == res.entry_orders_placed


def test_win_rate_counts_partial_unwind_losses(results) -> None:
    for res in results.values():
        closes = [
            t for t in res.trades
            if t.action in (
                OrderAction.CLOSE_TP,
                OrderAction.TIME_EXIT,
                OrderAction.CIRCUIT_BREAKER,
                OrderAction.PARTIAL_UNWIND,
            )
        ]
        assert res.closing_trades == len(closes)
        if closes:
            wins = sum(1 for t in closes if t.realized_pnl > 0)
            assert res.win_rate_pct == pytest.approx(wins / len(closes) * 100.0)


def test_detect_base_interval(candles_1m) -> None:
    assert _detect_base_interval_ms(candles_1m) == ONE_MINUTE_MS
    assert _detect_base_interval_ms(resample_candles(candles_1m, 5)) == FIVE_MINUTES_MS


def test_5m_input_closes_bars_on_their_own_tick(candles_1m) -> None:
    c5 = resample_candles(candles_1m, 5)
    cfg = _cfg("optimistic")
    tf = _precompute_tf(c5, 5, cfg.strategy, FIVE_MINUTES_MS)
    assert tf.close_times[0] == c5[0].timestamp
    tf1h = _precompute_tf(resample_candles(c5, 60), 60, cfg.strategy, FIVE_MINUTES_MS)
    assert tf1h.close_times[0] - resample_candles(c5, 60)[0].timestamp == 55 * ONE_MINUTE_MS


def test_5m_input_fills_at_signal_bar_not_one_bar_late(candles_1m) -> None:
    c5 = resample_candles(candles_1m, 5)
    by_ts = {c.timestamp: c for c in c5}
    res = HedgeBacktestEngine(_cfg("optimistic")).run({"BTCUSDT": c5})
    opens = [t for t in res.trades if t.action == OrderAction.OPEN_LAYER]
    assert opens
    for t in opens:
        # Entry limit = close of the signal bar, which is the bar on the same tick
        assert t.price == pytest.approx(by_ts[t.timestamp_ms].close, abs=0.1)


def test_rejects_input_coarser_than_5m(candles_1m) -> None:
    with pytest.raises(ValueError):
        HedgeBacktestEngine(_cfg("optimistic")).run({"BTCUSDT": resample_candles(candles_1m, 15)})
