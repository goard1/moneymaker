"""Tests for the edge-measurement toolkit (src/analysis/edge.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.analysis.edge import (
    _l1_signals,
    ev_decomposition,
    null_model_test,
    sign_flip_surrogates,
    signal_study,
    variance_ratio,
    variance_ratios,
)
from src.backtest.engine import HedgeBacktestEngine
from src.data.synthetic import generate_synthetic_1m_candles
from src.models import AppConfig, Candle, OrderAction

START = 1_700_000_000_000 // 86_400_000 * 86_400_000


def _cfg() -> AppConfig:
    cfg = AppConfig.from_yaml("config/settings_sweep_aggressive.yaml")
    cfg.symbols = {"BTCUSDT": cfg.symbols["BTCUSDT"]}
    cfg.symbols["BTCUSDT"].allocation = 1.0
    return cfg


@pytest.fixture(scope="module")
def candles() -> list[Candle]:
    return generate_synthetic_1m_candles(
        num_candles=6 * 1440, start_ms=START, start_price=60_000.0, regime="mixed", seed=5
    )


def test_variance_ratio_is_one_for_random_walk_and_below_one_for_mean_reversion() -> None:
    rng = np.random.default_rng(0)
    rw = np.cumsum(rng.normal(0, 0.001, 50_000))
    vr, z = variance_ratio(rw, 12)
    assert abs(vr - 1.0) < 0.05
    assert abs(z) < 3.0

    x = np.zeros(50_000)
    eps = rng.normal(0, 0.001, 50_000)
    for i in range(1, len(x)):
        x[i] = 0.9 * x[i - 1] + eps[i]  # stationary AR(1): strong mean reversion
    vr_mr, z_mr = variance_ratio(x, 12)
    assert vr_mr < 0.7
    assert z_mr < -5.0


def test_variance_ratios_report_has_whole_and_monthly(candles) -> None:
    rep = variance_ratios(candles)
    assert set(rep["whole"]) == {"15m", "60m", "240m", "1440m"}
    assert rep["monthly"] and "60m" in rep["monthly"][0]


def test_sign_flip_keeps_ranges_valid_and_signs_shared_across_symbols(candles) -> None:
    other = [
        Candle(timestamp=c.timestamp, open=c.open / 100, high=c.high / 100, low=c.low / 100,
               close=c.close / 100, volume=c.volume)
        for c in candles
    ]
    out = sign_flip_surrogates({"A": candles, "B": other}, seed=1)
    a, b = out["A"], out["B"]
    assert len(a) == len(candles)
    for orig, new in zip(candles[:2000], a[:2000]):
        assert new.low <= min(new.open, new.close) + 1e-9
        assert new.high >= max(new.open, new.close) - 1e-9
        assert math.isclose(new.high / new.low, orig.high / orig.low, rel_tol=1e-9)
    # identical relative paths -> identical signs were used for both symbols
    ra = np.diff(np.log([c.close for c in a]))
    rb = np.diff(np.log([c.close for c in b]))
    assert np.allclose(ra, rb)
    # the flipped path is not the original path
    assert not np.allclose(ra, np.diff(np.log([c.close for c in candles])))


def test_block_flip_keeps_returns_inside_a_block(candles) -> None:
    out = sign_flip_surrogates({"A": candles}, seed=2, block_minutes=1440)["A"]
    r_new = np.diff(np.log([c.close for c in out]))
    r_old = np.diff(np.log([c.close for c in candles]))
    ratio = r_new[1:1000] / np.where(r_old[1:1000] == 0, 1, r_old[1:1000])
    ratio = ratio[r_old[1:1000] != 0]
    # inside the first day the sign is constant: all +1 or all -1
    assert np.allclose(np.abs(ratio), 1.0, atol=1e-6)
    assert np.all(ratio > 0) or np.all(ratio < 0)


def test_signal_study_compares_signal_random_and_random_walk(candles) -> None:
    cfg = _cfg()
    assert _l1_signals(candles, cfg), "synthetic mixed regime should produce L1 triggers"
    rep = signal_study(candles, cfg, max_hold_days=2)
    for side in ("LONG", "SHORT"):
        s = rep["sides"][side]
        for row in s["tp_before_drawdown"]:
            assert 0.0 <= row["random_walk"] <= 1.0
            if s["cycles"]:
                assert 0.0 <= row["signal"] <= 1.0
        # larger allowed drawdown can only raise P(TP first)
        vals = [r["signal"] for r in s["tp_before_drawdown"] if not math.isnan(r["signal"])]
        assert vals == sorted(vals)


def test_null_model_and_ev_decomposition_run_on_engine(candles) -> None:
    cfg = _cfg()
    real = HedgeBacktestEngine(cfg).run({"BTCUSDT": candles}, None)
    rep = null_model_test(cfg, {"BTCUSDT": candles}, None, n_null=1, real=real)
    assert len(rep["null"]) == 1
    assert 0.0 <= rep["real_beats_null_share"] <= 1.0

    ev = ev_decomposition(real)
    closes = [t for t in real.trades if t.action != OrderAction.OPEN_LAYER]
    total = sum(v["pnl"] for v in ev["by_exit"].values())
    assert math.isclose(total, sum(t.realized_pnl for t in closes), rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(
        ev["entry_fees"] + sum(v["fees"] for v in ev["by_exit"].values()),
        real.total_fees_paid,
        rel_tol=1e-6,
        abs_tol=1e-6,
    )


def test_binance_vision_parsers_handle_header_and_microseconds() -> None:
    from src.data.binance_vision import months, parse_funding, parse_klines

    assert months("2025-11", "2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]
    rows = [
        ["open_time", "open", "high", "low", "close", "volume"],
        ["1733011200000", "1", "2", "0.5", "1.5", "10"],
        ["1733011260000000", "1.5", "2", "1", "1.2", "3"],
    ]
    k = parse_klines(rows)
    assert [c["timestamp"] for c in k] == [1733011200000, 1733011260000]
    f = parse_funding([["calc_time", "funding_interval_hours", "last_funding_rate"],
                       ["1733011200005", "8", "0.0001"]], "BTCUSDT")
    assert f == [{"symbol": "BTCUSDT", "timestamp_ms": 1733011200000, "funding_rate": 0.0001}]


def test_compare_variants_applies_edits_and_pairs(candles) -> None:
    import copy

    from src.analysis.compare_variants import VARIANTS, paired, run_one

    cfg = _cfg()
    for name, edits in VARIANTS.items():
        c = copy.deepcopy(cfg)
        for e in edits:
            e(c)
        if name == "sweep_1300":
            assert c.risk.profit_sweep.sweep_target == 1300.0
            assert cfg.risk.profit_sweep.sweep_target != 1300.0
        if name == "unwind_from_L2":
            assert c.strategy.partial_unwind_min_opp_layer == 2
    r = run_one(cfg, {"BTCUSDT": candles}, {})
    assert set(r) == {"profit", "mdd_pct", "blowups", "fees", "vault"}
    rows = [{"baseline": {"profit": 0.0}, "x": {"profit": d}} for d in (1.0, 2.0, 3.0)]
    p = paired(rows, "x", "profit")
    assert p["mean_diff"] == 2.0 and p["n"] == 3
