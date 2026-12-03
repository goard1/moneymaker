"""Unit tests for core indicators, Adaptive Hedge-Martingale strategy, and risk manager."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.indicators import (
    classify_regime_1h,
    compute_adx,
    compute_atr,
    compute_ema,
    compute_rsi,
    compute_snapshot,
    compute_volume_sma,
    is_macro_bull_4h,
)
from src.core.risk import RiskManager
from src.core.strategy import AdaptiveHedgeMartingaleStrategy
from src.core.structure import (
    analyze_market_structure,
    compute_range_box,
    extract_causal_pivots,
    fit_pivot_trendline,
)
from src.models import (
    AppConfig,
    Candle,
    IndicatorsSnapshot,
    MarketRegime,
    OrderAction,
    OrderIntent,
    PositionLeg,
    Side,
    StrategyParams,
    StructureSnapshot,
    SymbolPositions,
)


def make_candle(
    close: float,
    *,
    open_: float | None = None,
    high: float | None = None,
    low: float | None = None,
    volume: float = 100.0,
    ts: int = 1_700_000_000_000,
) -> Candle:
    o = close if open_ is None else open_
    h = max(o, close) if high is None else high
    l = min(o, close) if low is None else low
    return Candle(timestamp=ts, open=o, high=h, low=l, close=close, volume=volume)


def build_trend_candles(
    count: int,
    start_price: float,
    step: float,
    spread: float = 10.0,
    start_ts: int = 1_700_000_000_000,
    interval_ms: int = 3_600_000,
) -> list[Candle]:
    candles: list[Candle] = []
    price = start_price
    for i in range(count):
        o = price
        c = price + step
        h = max(o, c) + spread * 0.5
        l = min(o, c) - spread * 0.5
        candles.append(
            Candle(
                timestamp=start_ts + i * interval_ms,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=100.0 + i,
            )
        )
        price = c
    return candles


def build_range_candles(
    count: int,
    center: float = 50000.0,
    amp: float = 20.0,
    start_ts: int = 1_700_000_000_000,
    interval_ms: int = 3_600_000,
) -> list[Candle]:
    candles: list[Candle] = []
    for i in range(count):
        offset = amp if i % 2 == 0 else -amp
        o = center - offset * 0.5
        c = center + offset * 0.5
        h = center + amp
        l = center - amp
        candles.append(
            Candle(
                timestamp=start_ts + i * interval_ms,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=100.0,
            )
        )
    return candles


@pytest.fixture
def config() -> AppConfig:
    return AppConfig.from_yaml("config/settings.yaml")


@pytest.fixture
def strategy(config: AppConfig) -> AdaptiveHedgeMartingaleStrategy:
    return AdaptiveHedgeMartingaleStrategy(config)


@pytest.fixture
def risk_manager(config: AppConfig) -> RiskManager:
    return RiskManager(config)


# ---------------------------------------------------------------------------
# Indicators & Regime Classification
# ---------------------------------------------------------------------------


def test_compute_ema_exact_and_candle_input() -> None:
    vals = [10.0, 12.0, 14.0, 16.0, 18.0]
    ema = compute_ema(vals, period=3)
    assert np.isnan(ema[0])
    assert np.isnan(ema[1])
    # SMA seed = (10+12+14)/3 = 12.0, alpha = 2/(3+1) = 0.5
    assert ema[2] == pytest.approx(12.0)
    assert ema[3] == pytest.approx(0.5 * 16.0 + 0.5 * 12.0)  # 14.0
    assert ema[4] == pytest.approx(0.5 * 18.0 + 0.5 * 14.0)  # 16.0

    candles = [make_candle(v) for v in vals]
    ema_candles = compute_ema(candles, period=3)
    np.testing.assert_allclose(ema, ema_candles, equal_nan=True)

    with pytest.raises(ValueError):
        compute_ema(vals, period=0)


def test_compute_atr_wilder_rma() -> None:
    candles = [
        Candle(timestamp=1, open=100, high=105, low=95, close=102, volume=10),   # TR=10
        Candle(timestamp=2, open=102, high=110, low=100, close=108, volume=10),  # TR=10
        Candle(timestamp=3, open=108, high=112, low=104, close=106, volume=10),  # TR=8
        Candle(timestamp=4, open=106, high=120, low=105, close=118, volume=10),  # TR=15
    ]
    atr = compute_atr(candles, period=3)
    assert np.isnan(atr[0])
    assert np.isnan(atr[1])
    assert atr[2] == pytest.approx((10.0 + 10.0 + 8.0) / 3.0)
    expected_3 = (atr[2] * 2.0 + 15.0) / 3.0
    assert atr[3] == pytest.approx(expected_3)

    # Tuple of arrays input
    h = np.array([c.high for c in candles])
    l = np.array([c.low for c in candles])
    c = np.array([c.close for c in candles])
    atr_arr = compute_atr((h, l, c), period=3)
    np.testing.assert_allclose(atr, atr_arr, equal_nan=True)


def test_compute_rsi_wilder_edge_and_mixed() -> None:
    # Monotonic up -> RSI 100
    up = [100.0 + i for i in range(20)]
    rsi_up = compute_rsi(up, period=14)
    assert np.isnan(rsi_up[13])
    assert rsi_up[14] == pytest.approx(100.0)
    assert rsi_up[-1] == pytest.approx(100.0)

    # Monotonic down -> RSI 0
    down = [100.0 - i for i in range(20)]
    rsi_down = compute_rsi(down, period=14)
    assert rsi_down[14] == pytest.approx(0.0)

    # Flat -> RSI 50
    flat = [100.0] * 20
    rsi_flat = compute_rsi(flat, period=14)
    assert rsi_flat[-1] == pytest.approx(50.0)

    # Mixed 4-period verification
    prices = [44.0, 44.5, 44.0, 43.5, 44.5, 45.0]
    rsi_4 = compute_rsi(prices, period=4)
    # deltas: +0.5, -0.5, -0.5, +1.0, +0.5
    # first 4 avg_gain = 1.5/4 = 0.375, avg_loss = 1.0/4 = 0.25 -> rs=1.5 -> rsi=60.0
    assert rsi_4[4] == pytest.approx(60.0)
    # step 5 (delta +0.5): avg_gain=(0.375*3+0.5)/4=0.40625, avg_loss=(0.25*3+0)/4=0.1875
    expected_5 = 100.0 - 100.0 / (1.0 + 0.40625 / 0.1875)
    assert rsi_4[5] == pytest.approx(expected_5)


def test_compute_adx_and_volume_sma() -> None:
    trend = build_trend_candles(40, start_price=100.0, step=2.0, spread=1.0)
    adx = compute_adx(trend, period=14)
    assert np.all(np.isnan(adx[:27]))
    assert np.isfinite(adx[27])
    assert 0.0 <= adx[-1] <= 100.0
    assert adx[-1] > 25.0

    # Insufficient length
    assert np.all(np.isnan(compute_adx(trend[:20], period=14)))

    # Volume SMA
    vol_sma = compute_volume_sma(trend, period=5)
    assert np.all(np.isnan(vol_sma[:4]))
    assert vol_sma[4] == pytest.approx(102.0)  # mean(100, 101, 102, 103, 104)


def test_compute_snapshot_and_classify_regime() -> None:
    params = StrategyParams()
    short_candles = build_trend_candles(30, start_price=50000.0, step=10.0)
    assert compute_snapshot(short_candles, params) is None

    mid_candles = build_trend_candles(60, start_price=50000.0, step=10.0)
    snap_mid = compute_snapshot(mid_candles, params)
    assert snap_mid is not None
    assert snap_mid.ema_macro is None
    assert snap_mid.volume_sma is not None
    assert snap_mid.atr > 0.0

    long_candles = build_trend_candles(210, start_price=50000.0, step=10.0)
    snap_long = compute_snapshot(long_candles, params)
    assert snap_long is not None
    assert snap_long.ema_macro is not None

    # Regime classification
    assert classify_regime_1h(short_candles, params) == MarketRegime.RANGE
    up_candles = build_trend_candles(80, start_price=50000.0, step=50.0, spread=5.0)
    assert classify_regime_1h(up_candles, params) == MarketRegime.UPTREND

    down_candles = build_trend_candles(80, start_price=50000.0, step=-50.0, spread=5.0)
    assert classify_regime_1h(down_candles, params) == MarketRegime.DOWNTREND

    range_candles = build_range_candles(80, center=50000.0, amp=50.0)
    assert classify_regime_1h(range_candles, params) == MarketRegime.RANGE


# ---------------------------------------------------------------------------
# Strategy: Rounding, Entries, Martingale DCA, Exits
# ---------------------------------------------------------------------------


def test_rounding_precision(strategy: AdaptiveHedgeMartingaleStrategy) -> None:
    assert strategy.round_qty("BTCUSDT", 0.0039) == 0.003
    assert strategy.round_qty("BTCUSDT", 0.0009) == 0.0
    assert strategy.round_qty("ETHUSDT", 0.0299) == 0.02
    assert strategy.round_qty("ETHUSDT", 0.02999999999999999) == 0.03
    assert strategy.round_qty("SOLUSDT", 1.29) == 1.2

    assert strategy.round_price("BTCUSDT", 50123.46) == 50123.5
    assert strategy.round_price("ETHUSDT", 3000.126) == 3000.13
    assert strategy.round_price("SOLUSDT", 150.1234) == 150.123


def test_layer1_entry_long_and_short_and_countertrend_blocking(
    strategy: AdaptiveHedgeMartingaleStrategy,
) -> None:
    allocated = 5000.0  # 2% = $100 -> at $50,000 => 0.002 BTC
    snap_oversold = IndicatorsSnapshot(
        ema_fast=50000.0,
        ema_slow=50100.0,
        atr=100.0,
        rsi=30.0,
        adx=20.0,
    )
    candle_low = [make_candle(49900.0, open_=49950.0)]  # <= 50000 - 1*100

    long_leg = PositionLeg(symbol="BTCUSDT", side=Side.LONG)
    intent = strategy.evaluate_entry_and_dca(
        "BTCUSDT", long_leg, MarketRegime.RANGE, candle_low, snap_oversold, None, allocated
    )
    assert intent is not None
    assert intent.action == OrderAction.OPEN_LAYER
    assert intent.target_layer == 1
    assert intent.side == Side.LONG
    assert intent.qty == 0.002
    assert intent.limit_price == 49900.0
    assert intent.is_countertrend is False
    assert intent.requires_ai_review is False

    # Countertrend Layer 1 LONG blocked in DOWNTREND
    assert (
        strategy.evaluate_entry_and_dca(
            "BTCUSDT", long_leg, MarketRegime.DOWNTREND, candle_low, snap_oversold, None, allocated
        )
        is None
    )
    # EXTREME_RISK blocks all entries
    assert (
        strategy.evaluate_entry_and_dca(
            "BTCUSDT", long_leg, MarketRegime.EXTREME_RISK, candle_low, snap_oversold, None, allocated
        )
        is None
    )

    # Layer 1 SHORT
    snap_overbought = IndicatorsSnapshot(
        ema_fast=50000.0,
        ema_slow=49900.0,
        atr=100.0,
        rsi=70.0,
        adx=20.0,
    )
    candle_high = [make_candle(50100.0, open_=50050.0)]
    short_leg = PositionLeg(symbol="BTCUSDT", side=Side.SHORT)

    short_intent = strategy.evaluate_entry_and_dca(
        "BTCUSDT", short_leg, MarketRegime.DOWNTREND, candle_high, snap_overbought, None, allocated
    )
    assert short_intent is not None
    assert short_intent.target_layer == 1
    assert short_intent.side == Side.SHORT
    assert short_intent.requires_ai_review is False

    # Countertrend Layer 1 SHORT blocked in UPTREND
    assert (
        strategy.evaluate_entry_and_dca(
            "BTCUSDT", short_leg, MarketRegime.UPTREND, candle_high, snap_overbought, None, allocated
        )
        is None
    )


def test_martingale_dca_layers_gaps_sizing_and_reversal(
    strategy: AdaptiveHedgeMartingaleStrategy,
) -> None:
    allocated = 5000.0
    atr = 100.0
    prev_snap = IndicatorsSnapshot(
        ema_fast=50000.0, ema_slow=50100.0, atr=atr, rsi=25.0, adx=22.0
    )
    curr_snap_up_rsi = IndicatorsSnapshot(
        ema_fast=49800.0, ema_slow=50000.0, atr=atr, rsi=27.0, adx=22.0
    )
    curr_snap_down_rsi = IndicatorsSnapshot(
        ema_fast=49800.0, ema_slow=50000.0, atr=atr, rsi=23.0, adx=22.0
    )

    # Layer 2: gap = 1.2 * 100 = 120 from 50000 => 49880; no reversal required
    leg_l1 = PositionLeg(
        symbol="BTCUSDT",
        side=Side.LONG,
        layers=1,
        qty=0.002,
        avg_price=50000.0,
        last_entry_price=50000.0,
        last_entry_qty=0.002,
    )
    # Not far enough
    assert (
        strategy.evaluate_entry_and_dca(
            "BTCUSDT",
            leg_l1,
            MarketRegime.RANGE,
            [make_candle(49890.0, open_=49910.0)],
            curr_snap_down_rsi,
            prev_snap,
            allocated,
        )
        is None
    )
    # Far enough -> Layer 2 triggers even with bearish candle; qty = 100/49880 * 1.5 = 0.003007 -> 0.003
    l2_intent = strategy.evaluate_entry_and_dca(
        "BTCUSDT",
        leg_l1,
        MarketRegime.RANGE,
        [make_candle(49880.0, open_=49920.0)],
        curr_snap_down_rsi,
        prev_snap,
        allocated,
    )
    assert l2_intent is not None
    assert l2_intent.target_layer == 2
    assert l2_intent.qty == 0.003
    assert l2_intent.requires_ai_review is False

    # Layer 2 in countertrend DOWNTREND flags requires_ai_review = True
    l2_ct = strategy.evaluate_entry_and_dca(
        "BTCUSDT",
        leg_l1,
        MarketRegime.DOWNTREND,
        [make_candle(49880.0, open_=49920.0)],
        curr_snap_down_rsi,
        prev_snap,
        allocated,
    )
    assert l2_ct is not None
    assert l2_ct.is_countertrend is True
    assert l2_ct.requires_ai_review is True

    # Layer 3: gap = 1.8 * 100 = 180 from 49880 => 49700, requires reversal candle + RSI turn
    leg_l2 = PositionLeg(
        symbol="BTCUSDT",
        side=Side.LONG,
        layers=2,
        qty=0.005,
        avg_price=49928.0,
        last_entry_price=49880.0,
        last_entry_qty=0.003,
    )
    # Bearish candle -> rejected
    assert (
        strategy.evaluate_entry_and_dca(
            "BTCUSDT",
            leg_l2,
            MarketRegime.RANGE,
            [make_candle(49700.0, open_=49750.0)],
            curr_snap_up_rsi,
            prev_snap,
            allocated,
        )
        is None
    )
    # Bullish candle but RSI falling -> rejected
    assert (
        strategy.evaluate_entry_and_dca(
            "BTCUSDT",
            leg_l2,
            MarketRegime.RANGE,
            [make_candle(49700.0, open_=49680.0)],
            curr_snap_down_rsi,
            prev_snap,
            allocated,
        )
        is None
    )
    # Bullish candle AND RSI rising -> accepted! qty = (100/49700) * 1.5^2 = 0.004527 -> 0.004
    l3_intent = strategy.evaluate_entry_and_dca(
        "BTCUSDT",
        leg_l2,
        MarketRegime.RANGE,
        [make_candle(49700.0, open_=49680.0)],
        curr_snap_up_rsi,
        prev_snap,
        allocated,
    )
    assert l3_intent is not None
    assert l3_intent.target_layer == 3
    assert l3_intent.qty == 0.004
    assert l3_intent.requires_ai_review is True

    # SHORT Layer 3 reversal check (bearish candle + RSI falling)
    leg_short_l2 = PositionLeg(
        symbol="BTCUSDT",
        side=Side.SHORT,
        layers=2,
        qty=0.005,
        avg_price=50072.0,
        last_entry_price=50120.0,
        last_entry_qty=0.003,
    )
    short_prev = IndicatorsSnapshot(ema_fast=50000, ema_slow=49900, atr=atr, rsi=74.0, adx=20.0)
    short_curr = IndicatorsSnapshot(ema_fast=50200, ema_slow=50000, atr=atr, rsi=71.0, adx=20.0)
    s3_intent = strategy.evaluate_entry_and_dca(
        "BTCUSDT",
        leg_short_l2,
        MarketRegime.RANGE,
        [make_candle(50300.0, open_=50350.0)],  # close < open and rsi < prev_rsi
        short_curr,
        short_prev,
        allocated,
    )
    assert s3_intent is not None
    assert s3_intent.target_layer == 3
    assert s3_intent.requires_ai_review is True

    # Max layers (6) blocks Layer 7
    leg_l6 = PositionLeg(
        symbol="BTCUSDT",
        side=Side.LONG,
        layers=6,
        qty=0.04,
        avg_price=49000.0,
        last_entry_price=48000.0,
        last_entry_qty=0.015,
    )
    assert (
        strategy.evaluate_entry_and_dca(
            "BTCUSDT",
            leg_l6,
            MarketRegime.RANGE,
            [make_candle(47000.0, open_=46900.0)],
            curr_snap_up_rsi,
            prev_snap,
            allocated,
        )
        is None
    )


def test_evaluate_exit_trailing_mid_and_heavy(
    strategy: AdaptiveHedgeMartingaleStrategy,
    config: AppConfig,
) -> None:
    snap = IndicatorsSnapshot(ema_fast=50000, ema_slow=50000, atr=100.0, rsi=50.0, adx=20.0)

    # 1. Layers 1-2 Trailing TP (LONG)
    leg_l1 = PositionLeg(symbol="BTCUSDT", side=Side.LONG, layers=1, qty=0.002, avg_price=50000.0)
    # Not yet activated (needs >= 50100)
    assert (
        strategy.evaluate_exit(
            "BTCUSDT",
            leg_l1,
            make_candle(50080.0, open_=50000.0, high=50090.0, low=49990.0),
            snap,
            config.exchange,
        )
        is None
    )
    assert leg_l1.trailing_active is False

    # Activates at high=50150 (>= 50100), close=50140 doesn't pull back 30
    assert (
        strategy.evaluate_exit(
            "BTCUSDT",
            leg_l1,
            make_candle(50140.0, open_=50080.0, high=50150.0, low=50050.0),
            snap,
            config.exchange,
        )
        is None
    )
    assert leg_l1.trailing_active is True
    assert leg_l1.trailing_extreme_price == 50150.0

    # New peak 50180, low stays above 50180 - 30 = 50150
    assert (
        strategy.evaluate_exit(
            "BTCUSDT",
            leg_l1,
            make_candle(50170.0, open_=50140.0, high=50180.0, low=50155.0),
            snap,
            config.exchange,
        )
        is None
    )
    assert leg_l1.trailing_extreme_price == 50180.0

    # Pullback hits 50180 - 30 = 50150 -> triggers CLOSE_TP
    tp1 = strategy.evaluate_exit(
        "BTCUSDT",
        leg_l1,
        make_candle(50145.0, open_=50170.0, high=50175.0, low=50140.0),
        snap,
        config.exchange,
    )
    assert tp1 is not None
    assert tp1.action == OrderAction.CLOSE_TP
    assert tp1.qty == 0.002
    assert tp1.limit_price == 50150.0

    # Trailing TP (SHORT)
    leg_short_l2 = PositionLeg(symbol="BTCUSDT", side=Side.SHORT, layers=2, qty=0.005, avg_price=50000.0)
    assert (
        strategy.evaluate_exit(
            "BTCUSDT",
            leg_short_l2,
            make_candle(49880.0, open_=49950.0, high=49960.0, low=49860.0),
            snap,
            config.exchange,
        )
        is None
    )
    assert leg_short_l2.trailing_active is True
    assert leg_short_l2.trailing_extreme_price == 49860.0

    tp_short = strategy.evaluate_exit(
        "BTCUSDT",
        leg_short_l2,
        make_candle(49900.0, open_=49870.0, high=49895.0, low=49865.0),
        snap,
        config.exchange,
    )
    assert tp_short is not None
    assert tp_short.action == OrderAction.CLOSE_TP
    assert tp_short.limit_price == 49890.0  # 49860 + 0.3 * 100

    # 2. Layer 3 Fixed TP (+0.5%)
    leg_l3 = PositionLeg(symbol="BTCUSDT", side=Side.LONG, layers=3, qty=0.01, avg_price=50000.0)
    # Target = 50000 * 1.005 = 50250.0
    assert (
        strategy.evaluate_exit(
            "BTCUSDT",
            leg_l3,
            make_candle(50240.0, high=50249.9),
            snap,
            config.exchange,
        )
        is None
    )
    tp3 = strategy.evaluate_exit(
        "BTCUSDT",
        leg_l3,
        make_candle(50245.0, high=50250.0),
        snap,
        config.exchange,
    )
    assert tp3 is not None
    assert tp3.action == OrderAction.CLOSE_TP
    assert tp3.is_maker is True
    assert tp3.limit_price == 50250.0

    # 3. Layers 4-6 Breakeven Escape TP
    # avg=50000, qty=0.02, maker_fee=0.0002, funding=5.0, extra=0.0015
    # fees = 2 * 0.0002 * 50000 * 0.02 = 0.4; cost_total = 5.4; per_unit = 270.0
    # extra_per_unit = 50000 * 0.0015 = 75.0 -> tp = 50345.0
    leg_l5 = PositionLeg(
        symbol="BTCUSDT",
        side=Side.LONG,
        layers=5,
        qty=0.02,
        avg_price=50000.0,
        accumulated_funding=-5.0,  # abs() used per spec
    )
    assert (
        strategy.evaluate_exit(
            "BTCUSDT",
            leg_l5,
            make_candle(50340.0, high=50344.0),
            snap,
            config.exchange,
        )
        is None
    )
    tp5 = strategy.evaluate_exit(
        "BTCUSDT",
        leg_l5,
        make_candle(50340.0, high=50345.0),
        snap,
        config.exchange,
    )
    assert tp5 is not None
    assert tp5.action == OrderAction.CLOSE_TP
    assert tp5.limit_price == 50345.0


# ---------------------------------------------------------------------------
# Risk Manager: Exposure Caps, Time Exit, Circuit Breaker, Partial Unwind
# ---------------------------------------------------------------------------


def test_risk_entry_limits_margin_and_leverage(risk_manager: RiskManager) -> None:
    total_equity = 1000.0
    mark_prices = {"BTCUSDT": 50000.0, "ETHUSDT": 3000.0}

    # Existing BTC position: 0.05 BTC = $2,500 notional => $250 margin (25% of $1,000)
    btc_pos = SymbolPositions.empty("BTCUSDT")
    btc_pos.long_leg.layers = 3
    btc_pos.long_leg.qty = 0.05
    btc_pos.long_leg.avg_price = 50000.0
    positions = {"BTCUSDT": btc_pos}

    # Adding 0.005 BTC ($250 notional, $25 margin -> total 27.5% <= 30%, lev 2.75x <= 8x) -> OK
    ok_intent = OrderIntent(
        symbol="BTCUSDT",
        side=Side.LONG,
        action=OrderAction.OPEN_LAYER,
        qty=0.005,
        limit_price=50000.0,
    )
    allowed, reason = risk_manager.check_entry_limits(
        "BTCUSDT", ok_intent, positions, mark_prices, total_equity
    )
    assert allowed is True
    assert reason == "OK"

    # Adding 0.02 BTC ($1,000 notional -> total $350 margin = 35% > 30%) -> Blocked
    too_much_sym = OrderIntent(
        symbol="BTCUSDT",
        side=Side.LONG,
        action=OrderAction.OPEN_LAYER,
        qty=0.02,
        limit_price=50000.0,
    )
    allowed, reason = risk_manager.check_entry_limits(
        "BTCUSDT", too_much_sym, positions, mark_prices, total_equity
    )
    assert allowed is False
    assert "margin" in reason.lower()

    # Account-wide leverage cap (8x): BTC=$2,900, ETH=$2,900, adding SOL=$2,500 => $8,300 (8.3x > 8x)
    btc_pos.long_leg.qty = 0.058  # $2900 -> 29% margin
    eth_pos = SymbolPositions.empty("ETHUSDT")
    eth_pos.long_leg.layers = 2
    eth_pos.long_leg.qty = 0.966  # $2898 -> ~29% margin
    positions["ETHUSDT"] = eth_pos
    mark_prices["SOLUSDT"] = 100.0

    sol_intent = OrderIntent(
        symbol="SOLUSDT",
        side=Side.LONG,
        action=OrderAction.OPEN_LAYER,
        qty=25.0,  # $2,500 notional (25% margin OK individually, but total notional $8,298 > 8x)
        limit_price=100.0,
    )
    allowed, reason = risk_manager.check_entry_limits(
        "SOLUSDT", sol_intent, positions, mark_prices, total_equity
    )
    assert allowed is False
    assert "leverage" in reason.lower()


def test_risk_time_exit(risk_manager: RiskManager) -> None:
    t0 = 1_700_000_000_000
    leg = PositionLeg(
        symbol="BTCUSDT",
        side=Side.LONG,
        layers=2,
        qty=0.005,
        avg_price=50000.0,
        first_entry_time_ms=t0,
    )
    assert risk_manager.check_time_exit(leg, t0 + 71 * 3600 * 1000) is False
    assert risk_manager.check_time_exit(leg, t0 + 72 * 3600 * 1000) is True
    assert risk_manager.check_time_exit(PositionLeg(symbol="BTCUSDT", side=Side.LONG), t0) is False

    disabled_cfg = risk_manager.config.model_copy(deep=True)
    disabled_cfg.risk.max_hold_hours = 0.0
    disabled_rm = RiskManager(disabled_cfg)
    assert disabled_rm.check_time_exit(leg, t0 + 500 * 3600 * 1000) is False


def test_risk_circuit_breaker_and_cooldown(risk_manager: RiskManager) -> None:
    t0 = 1_700_000_000_000
    # -19% drawdown -> not triggered
    assert risk_manager.check_circuit_breaker(810.0, 1000.0, -190.0, t0) is False

    # -20% drawdown -> triggered, 6h cooldown starts
    assert risk_manager.check_circuit_breaker(800.0, 1000.0, -200.0, t0) is True
    assert risk_manager.is_in_cooldown(t0 + 1000) is True

    # 3h later, even with healthy equity/PnL, still halted by cooldown
    assert risk_manager.check_circuit_breaker(1000.0, 1000.0, 0.0, t0 + 3 * 3600 * 1000) is True

    # At 6h cooldown expiry, resumes normal operation
    assert risk_manager.check_circuit_breaker(1000.0, 1000.0, 0.0, t0 + 6 * 3600 * 1000) is False
    assert risk_manager.is_in_cooldown(t0 + 6 * 3600 * 1000) is False


def test_risk_compute_partial_unwind(risk_manager: RiskManager) -> None:
    # Opposite SHORT leg at layer 3, avg=50000, mark=51000 => loss_per_unit = 1000
    opp_short = PositionLeg(
        symbol="BTCUSDT",
        side=Side.SHORT,
        layers=3,
        qty=0.010,
        avg_price=50000.0,
    )

    # Realized profit = 10.0 -> budget = 6.0 -> raw_qty = 6.0 / 1000 = 0.006 BTC
    unwind = risk_manager.compute_partial_unwind(10.0, opp_short, 51000.0, "BTCUSDT")
    assert unwind is not None
    assert unwind.action == OrderAction.PARTIAL_UNWIND
    assert unwind.side == Side.SHORT
    assert unwind.qty == 0.006

    # Capped at opposite_leg.qty when profit is huge
    unwind_capped = risk_manager.compute_partial_unwind(100.0, opp_short, 51000.0, "BTCUSDT")
    assert unwind_capped is not None
    assert unwind_capped.qty == 0.010

    # Opposite leg below min layer (layer 2 < 3) -> None
    opp_l2 = PositionLeg(symbol="BTCUSDT", side=Side.SHORT, layers=2, qty=0.010, avg_price=50000.0)
    assert risk_manager.compute_partial_unwind(10.0, opp_l2, 51000.0, "BTCUSDT") is None

    # Opposite leg in profit (mark < avg for SHORT) -> None
    assert risk_manager.compute_partial_unwind(10.0, opp_short, 49000.0, "BTCUSDT") is None

    # Zero / negative realized profit -> None
    assert risk_manager.compute_partial_unwind(0.0, opp_short, 51000.0, "BTCUSDT") is None

    # Too small to meet min_qty (0.6 / 1000 = 0.0006 < 0.001) -> None
    assert risk_manager.compute_partial_unwind(1.0, opp_short, 51000.0, "BTCUSDT") is None


def test_block_countertrend_dca_and_maker_fixed_tp(config: AppConfig) -> None:
    cfg = config.model_copy(deep=True)
    cfg.strategy.block_countertrend_dca = True
    cfg.strategy.tp_light_mode = "maker_fixed"
    cfg.strategy.tp_light_maker_pct = 0.005
    strat = AdaptiveHedgeMartingaleStrategy(cfg)

    snap = IndicatorsSnapshot(ema_fast=50000.0, ema_slow=50100.0, atr=100.0, rsi=25.0, adx=30.0)
    prev_snap = IndicatorsSnapshot(ema_fast=50000.0, ema_slow=50100.0, atr=100.0, rsi=22.0, adx=30.0)
    leg_l1 = PositionLeg(
        symbol="BTCUSDT",
        side=Side.LONG,
        layers=1,
        qty=0.002,
        avg_price=50000.0,
        last_entry_price=50000.0,
        last_entry_qty=0.002,
    )

    # In DOWNTREND, LONG DCA is blocked when block_countertrend_dca=True
    assert (
        strat.evaluate_entry_and_dca(
            "BTCUSDT",
            leg_l1,
            MarketRegime.DOWNTREND,
            [make_candle(49500.0, open_=49400.0)],
            snap,
            prev_snap,
            5000.0,
        )
        is None
    )

    # In maker_fixed mode, Layer 1 LONG exits via Maker TP at +0.5% (50,250)
    assert (
        strat.evaluate_exit(
            "BTCUSDT",
            leg_l1,
            make_candle(50200.0, high=50240.0, low=49950.0),
            snap,
            cfg.exchange,
        )
        is None
    )
    tp_intent = strat.evaluate_exit(
        "BTCUSDT",
        leg_l1,
        make_candle(50220.0, high=50260.0, low=49980.0),
        snap,
        cfg.exchange,
    )
    assert tp_intent is not None
    assert tp_intent.action == OrderAction.CLOSE_TP
    assert tp_intent.is_maker is True
    assert tp_intent.limit_price == 50250.0


def test_macro_bull_4h_and_disable_short(config: AppConfig) -> None:
    bull_4h = build_trend_candles(60, start_price=40000.0, step=150.0, interval_ms=4 * 3_600_000)
    bear_4h = build_trend_candles(60, start_price=60000.0, step=-150.0, interval_ms=4 * 3_600_000)
    assert is_macro_bull_4h(bull_4h, config.strategy) is True
    assert is_macro_bull_4h(bear_4h, config.strategy) is False
    assert is_macro_bull_4h(bull_4h[:10], config.strategy) is False

    cfg = config.model_copy(deep=True)
    cfg.strategy.macro_bull_disable_short = True
    cfg.strategy.block_countertrend_dca = True
    strat = AdaptiveHedgeMartingaleStrategy(cfg)

    snap_overbought = IndicatorsSnapshot(ema_fast=50000.0, ema_slow=49900.0, atr=100.0, rsi=72.0, adx=20.0)
    candle_hi = [make_candle(50150.0, open_=50050.0)]
    short_l0 = PositionLeg(symbol="BTCUSDT", side=Side.SHORT)

    # Normal RANGE without macro bull allows SHORT L1
    intent_ok = strat.evaluate_entry_and_dca(
        "BTCUSDT", short_l0, MarketRegime.RANGE, candle_hi, snap_overbought, None, 5000.0, macro_bull_4h=False
    )
    assert intent_ok is not None

    # Macro bull 4h blocks SHORT L1 even when 1h regime is RANGE
    assert (
        strat.evaluate_entry_and_dca(
            "BTCUSDT", short_l0, MarketRegime.RANGE, candle_hi, snap_overbought, None, 5000.0, macro_bull_4h=True
        )
        is None
    )


def test_causal_pivots_zero_lookahead() -> None:
    """Confirm pivots extracted on candles[:k] never depend on bars >= k."""
    closes = [
        100.0, 102.0, 104.0, 108.0, 105.0, 102.0, 99.0,  # high pivot at idx 3
        96.0, 93.0, 97.0, 101.0, 104.0,                  # low pivot at idx 8
        106.0, 110.0, 107.0, 103.0, 101.0,               # high pivot at idx 13
        98.0, 100.0, 103.0, 105.0,
    ]
    candles = [
        make_candle(
            c,
            open_=c - 0.5,
            high=c + 1.0,
            low=c - 1.0,
            ts=1_700_000_000_000 + i * 3_600_000,
        )
        for i, c in enumerate(closes)
    ]

    k = 13  # Up to index 12 closed
    highs_prefix, lows_prefix = extract_causal_pivots(candles[:k], left_bars=3, right_bars=3)
    assert highs_prefix == [(3, 109.0)]
    assert lows_prefix == [(8, 92.0)]

    # Mutate future bars >= k wildly and verify earlier confirmed pivots remain identical
    mutated = list(candles[:k]) + [
        make_candle(500.0, high=520.0, low=10.0, ts=1_700_000_000_000 + j * 3_600_000)
        for j in range(k, len(candles))
    ]
    highs_mutated, lows_mutated = extract_causal_pivots(mutated, left_bars=3, right_bars=3)
    assert [p for p in highs_mutated if p[0] < k - 3] == highs_prefix
    assert [p for p in lows_mutated if p[0] < k - 3] == lows_prefix


def test_diagonal_trendline_projection_and_break(config: AppConfig) -> None:
    """Verify ascending diagonal support (빗각) projection, touch, and break detection."""
    # Construct 30 1h candles with two rising swing lows:
    # - Low pivot #1 around idx 6 (~100.0)
    # - Low pivot #2 around idx 16 (~110.0 -> slope = +1.0/bar)
    # - Projected support at idx 29 should be near 123.0
    candles_1h: list[Candle] = []
    for i in range(30):
        base_sup = 94.0 + i * 1.0
        # Add clean wave above base_sup touching at idx 6 and idx 16
        dist_6 = abs(i - 6)
        dist_16 = abs(i - 16)
        if i <= 11:
            c = base_sup + min(dist_6, 5) * 1.5
        else:
            c = base_sup + min(dist_16, 5) * 1.5
        candles_1h.append(
            make_candle(
                c,
                open_=c - 0.3,
                high=c + 0.8,
                low=c - 0.5,
                ts=1_700_000_000_000 + i * 3_600_000,
            )
        )

    # Touch case: last candle sits right near projected ascending support (~123)
    snap_touch = analyze_market_structure(candles_1h, [], config.strategy)
    assert snap_touch is not None
    assert snap_touch.support_1h is not None
    assert snap_touch.support_slope_1h is not None
    assert snap_touch.support_slope_1h > 0.5
    assert snap_touch.box_low is not None and snap_touch.box_high is not None

    # Breakdown case: last candle closes well below projected ascending support
    broken_candles = list(candles_1h[:-1]) + [
        make_candle(
            105.0,
            open_=115.0,
            high=116.0,
            low=104.0,
            ts=candles_1h[-1].timestamp,
        )
    ]
    snap_broken = analyze_market_structure(broken_candles, [], config.strategy)
    assert snap_broken is not None
    assert snap_broken.support_broken is True


def test_range_box_and_structure_strategy_filters(config: AppConfig) -> None:
    """Verify L1 box-zone blocking, touch requirement, and DCA pause on break."""
    snap_oversold = IndicatorsSnapshot(
        ema_fast=50000.0, ema_slow=49950.0, atr=100.0, rsi=25.0, adx=18.0
    )
    prev_snap = IndicatorsSnapshot(
        ema_fast=50000.0, ema_slow=49950.0, atr=100.0, rsi=20.0, adx=18.0
    )
    candle_low = [make_candle(49850.0, open_=49800.0)]

    # 1. Default (structure_filter_enabled=False) ignores structure snapshot
    strat_default = AdaptiveHedgeMartingaleStrategy(config)
    long_l0 = PositionLeg(symbol="BTCUSDT", side=Side.LONG)
    bad_structure = StructureSnapshot(
        box_low=48000.0,
        box_high=50000.0,
        box_position_pct=0.92,
        near_support=False,
        support_broken=True,
    )
    assert (
        strat_default.evaluate_entry_and_dca(
            "BTCUSDT",
            long_l0,
            MarketRegime.RANGE,
            candle_low,
            snap_oversold,
            prev_snap,
            5000.0,
            structure=bad_structure,
        )
        is not None
    )

    # 2. Enabled structure_block_bad_zone_l1 blocks LONG near box top (>0.75)
    cfg_struct = config.model_copy(deep=True)
    cfg_struct.strategy.structure_filter_enabled = True
    cfg_struct.strategy.structure_block_bad_zone_l1 = True
    cfg_struct.strategy.structure_pause_dca_on_break = True
    strat_struct = AdaptiveHedgeMartingaleStrategy(cfg_struct)

    assert (
        strat_struct.evaluate_entry_and_dca(
            "BTCUSDT",
            long_l0,
            MarketRegime.RANGE,
            candle_low,
            snap_oversold,
            prev_snap,
            5000.0,
            structure=bad_structure,
        )
        is None
    )

    good_structure = StructureSnapshot(
        box_low=49500.0,
        box_high=51500.0,
        box_position_pct=0.18,
        near_support=True,
        support_broken=False,
    )
    assert (
        strat_struct.evaluate_entry_and_dca(
            "BTCUSDT",
            long_l0,
            MarketRegime.RANGE,
            candle_low,
            snap_oversold,
            prev_snap,
            5000.0,
            structure=good_structure,
        )
        is not None
    )

    # 3. Require touch L1 blocks entries away from support/resistance
    cfg_touch = cfg_struct.model_copy(deep=True)
    cfg_touch.strategy.structure_require_touch_l1 = True
    strat_touch = AdaptiveHedgeMartingaleStrategy(cfg_touch)
    mid_no_touch = StructureSnapshot(
        box_low=49000.0,
        box_high=51000.0,
        box_position_pct=0.45,
        near_support=False,
        support_broken=False,
    )
    assert (
        strat_touch.evaluate_entry_and_dca(
            "BTCUSDT",
            long_l0,
            MarketRegime.RANGE,
            candle_low,
            snap_oversold,
            prev_snap,
            5000.0,
            structure=mid_no_touch,
        )
        is None
    )

    # 4. DCA paused when diagonal support is broken
    long_l1 = PositionLeg(symbol="BTCUSDT", side=Side.LONG, layers=1, qty=0.01, avg_price=50100.0, last_entry_price=50100.0)
    assert (
        strat_struct.evaluate_entry_and_dca(
            "BTCUSDT",
            long_l1,
            MarketRegime.RANGE,
            candle_low,
            snap_oversold,
            prev_snap,
            5000.0,
            structure=bad_structure,
        )
        is None
    )
    assert (
        strat_struct.evaluate_entry_and_dca(
            "BTCUSDT",
            long_l1,
            MarketRegime.RANGE,
            candle_low,
            snap_oversold,
            prev_snap,
            5000.0,
            structure=good_structure,
        )
        is not None
    )


def test_structure_soft_sizing_tilt(config: AppConfig) -> None:
    """Verify structure_sizing_enabled scales favorable vs stretched limit entries cleanly."""
    snap_oversold = IndicatorsSnapshot(
        ema_fast=50000.0, ema_slow=49950.0, atr=100.0, rsi=25.0, adx=18.0
    )
    snap_overbought = IndicatorsSnapshot(
        ema_fast=50000.0, ema_slow=50050.0, atr=100.0, rsi=75.0, adx=18.0
    )
    prev_snap = IndicatorsSnapshot(
        ema_fast=50000.0, ema_slow=49950.0, atr=100.0, rsi=20.0, adx=18.0
    )
    c_low = [make_candle(49850.0, open_=49800.0)]
    c_hi = [make_candle(50150.0, open_=50200.0)]

    cfg = config.model_copy(deep=True)
    cfg.strategy.structure_filter_enabled = False
    cfg.strategy.structure_sizing_enabled = True
    cfg.strategy.structure_favorable_mult = 1.25
    cfg.strategy.structure_unfavorable_mult = 0.50
    strat = AdaptiveHedgeMartingaleStrategy(cfg)

    base_strat = AdaptiveHedgeMartingaleStrategy(config)
    long_l0 = PositionLeg(symbol="BTCUSDT", side=Side.LONG)
    short_l0 = PositionLeg(symbol="BTCUSDT", side=Side.SHORT)

    base_long_qty = base_strat.evaluate_entry_and_dca(
        "BTCUSDT", long_l0, MarketRegime.RANGE, c_low, snap_oversold, prev_snap, 10_000.0
    ).qty
    base_short_qty = base_strat.evaluate_entry_and_dca(
        "BTCUSDT", short_l0, MarketRegime.RANGE, c_hi, snap_overbought, prev_snap, 10_000.0
    ).qty

    floor_struct = StructureSnapshot(box_low=49500.0, box_high=51500.0, box_position_pct=0.18, near_support=True)
    ceil_struct = StructureSnapshot(box_low=48500.0, box_high=50500.0, box_position_pct=0.85, near_resistance=True)

    fav_long = strat.evaluate_entry_and_dca(
        "BTCUSDT", long_l0, MarketRegime.RANGE, c_low, snap_oversold, prev_snap, 10_000.0, structure=floor_struct
    )
    unfav_long = strat.evaluate_entry_and_dca(
        "BTCUSDT", long_l0, MarketRegime.RANGE, c_low, snap_oversold, prev_snap, 10_000.0, structure=ceil_struct
    )
    fav_short = strat.evaluate_entry_and_dca(
        "BTCUSDT", short_l0, MarketRegime.RANGE, c_hi, snap_overbought, prev_snap, 10_000.0, structure=ceil_struct
    )
    unfav_short = strat.evaluate_entry_and_dca(
        "BTCUSDT", short_l0, MarketRegime.RANGE, c_hi, snap_overbought, prev_snap, 10_000.0, structure=floor_struct
    )

    assert fav_long is not None and fav_long.qty > base_long_qty
    assert unfav_long is not None and unfav_long.qty < base_long_qty
    assert fav_short is not None and fav_short.qty > base_short_qty
    assert unfav_short is not None and unfav_short.qty < base_short_qty


def test_volatility_boost_sizing_scales_notional(config: AppConfig) -> None:
    cfg = config.model_copy(deep=True)
    cfg.strategy.vol_boost_enabled = True
    cfg.strategy.vol_atr_pct_high = 0.004
    cfg.strategy.vol_atr_pct_low = 0.0015
    cfg.strategy.vol_high_mult = 1.25
    cfg.strategy.vol_low_mult = 0.80

    strat = AdaptiveHedgeMartingaleStrategy(cfg)
    base_strat = AdaptiveHedgeMartingaleStrategy(config)

    c_low = [make_candle(49500.0, open_=49450.0)]
    prev_snap = IndicatorsSnapshot(ema_fast=50000.0, ema_slow=49950.0, atr=120.0, rsi=20.0, adx=18.0)
    high_vol_snap = IndicatorsSnapshot(ema_fast=50000.0, ema_slow=49950.0, atr=250.0, rsi=25.0, adx=18.0)
    low_vol_snap = IndicatorsSnapshot(ema_fast=50000.0, ema_slow=49950.0, atr=50.0, rsi=25.0, adx=18.0)

    leg = PositionLeg(symbol="BTCUSDT", side=Side.LONG)
    base_intent = base_strat.evaluate_entry_and_dca(
        "BTCUSDT", leg, MarketRegime.RANGE, c_low, high_vol_snap, prev_snap, 10_000.0
    )
    boosted_intent = strat.evaluate_entry_and_dca(
        "BTCUSDT", leg, MarketRegime.RANGE, c_low, high_vol_snap, prev_snap, 10_000.0
    )
    shrunk_intent = strat.evaluate_entry_and_dca(
        "BTCUSDT", leg, MarketRegime.RANGE, c_low, low_vol_snap, prev_snap, 10_000.0
    )

    assert base_intent is not None
    assert boosted_intent is not None and boosted_intent.qty > base_intent.qty
    assert shrunk_intent is not None and shrunk_intent.qty < base_intent.qty


def test_get_maker_tp_price_modes(config: AppConfig) -> None:
    cfg = config.model_copy(deep=True)
    cfg.strategy.tp_light_mode = "maker_fixed"
    cfg.strategy.tp_light_maker_pct = 0.008
    cfg.strategy.tp_mid_layer = 3
    cfg.strategy.tp_mid_pct = 0.0055
    cfg.strategy.tp_heavy_extra_pct = 0.001

    strat = AdaptiveHedgeMartingaleStrategy(cfg)
    leg_l1 = PositionLeg(symbol="BTCUSDT", side=Side.LONG, qty=0.1, avg_price=50000.0, layers=1)
    assert strat.get_maker_tp_price("BTCUSDT", leg_l1, cfg.exchange) == pytest.approx(50400.0)

    leg_l3 = PositionLeg(symbol="BTCUSDT", side=Side.SHORT, qty=0.2, avg_price=50000.0, layers=3)
    assert strat.get_maker_tp_price("BTCUSDT", leg_l3, cfg.exchange) == pytest.approx(49725.0)

    leg_l4 = PositionLeg(symbol="BTCUSDT", side=Side.LONG, qty=0.5, avg_price=50000.0, layers=4)
    tp_l4 = strat.get_maker_tp_price("BTCUSDT", leg_l4, cfg.exchange)
    assert tp_l4 is not None and tp_l4 > 50000.0

    # Trailing mode returns None for L1-2
    cfg_trail = cfg.model_copy(deep=True)
    cfg_trail.strategy.tp_light_mode = "trailing"
    strat_trail = AdaptiveHedgeMartingaleStrategy(cfg_trail)
    assert strat_trail.get_maker_tp_price("BTCUSDT", leg_l1, cfg_trail.exchange) is None


def test_bb_squeeze_filter_blocks_breakout_l1(config: AppConfig) -> None:
    from src.core.indicators import compute_bb_squeeze

    # Build 60 tight candles followed by a squeeze check
    tight_candles = [make_candle(50000.0 + (i % 2) * 5.0, open_=50000.0) for i in range(80)]
    sq = compute_bb_squeeze(tight_candles, bb_period=20, lookback=48, percentile=0.35)
    assert len(sq) == 80

    cfg = config.model_copy(deep=True)
    cfg.strategy.bb_squeeze_filter_enabled = True
    cfg.strategy.bb_squeeze_breakout_atr_mult = 1.5
    strat = AdaptiveHedgeMartingaleStrategy(cfg)

    leg = PositionLeg(symbol="BTCUSDT", side=Side.LONG)
    prev_snap = IndicatorsSnapshot(ema_fast=50000.0, ema_slow=49950.0, atr=100.0, rsi=20.0, adx=18.0)
    squeeze_snap = IndicatorsSnapshot(
        ema_fast=50000.0, ema_slow=49950.0, atr=100.0, rsi=25.0, adx=18.0, bb_squeeze=True
    )
    # Huge expansion bar (high-low = 300 >= 1.5 * 100) -> blocked
    wide_candle = [Candle(timestamp=1_700_000_000_000, open=49800.0, high=49900.0, low=49600.0, close=49650.0, volume=100.0)]
    assert strat.evaluate_entry_and_dca("BTCUSDT", leg, MarketRegime.RANGE, wide_candle, squeeze_snap, prev_snap, 10_000.0) is None

    # Normal bar (high-low = 50 < 1.5 * 100) -> allowed
    calm_candle = [Candle(timestamp=1_700_000_000_000, open=49650.0, high=49680.0, low=49630.0, close=49650.0, volume=100.0)]
    assert strat.evaluate_entry_and_dca("BTCUSDT", leg, MarketRegime.RANGE, calm_candle, squeeze_snap, prev_snap, 10_000.0) is not None


