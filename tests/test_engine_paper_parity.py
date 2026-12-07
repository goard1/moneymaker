"""Backtest engine and paper broker must book the same trades on the same candles.

Both now sit on src.core.ledger (position accounting, funding, liquidation,
profit-sweep wallet) and src.core.fills (fill model), so a paper run and a
backtest of the same data agree on side, action, layer, price and qty.
"""

from __future__ import annotations

import asyncio

import pytest

from src.backtest.engine import HedgeBacktestEngine
from src.core.fills import PendingEntryBook, maker_tp_fills
from src.core.ledger import SweepWallet, isolated_liquidation_fill
from src.data.synthetic import generate_synthetic_1m_candles, resample_candles
from src.execution.paper_broker import PaperBroker
from src.models import AppConfig, Candle, OrderAction, OrderIntent, PositionLeg, Side

ONE_MINUTE_MS = 60_000


def _closed_bars(candles_1m: list[Candle], tf_minutes: int, now_ms: int) -> list[Candle]:
    span = tf_minutes * ONE_MINUTE_MS
    return [
        bar
        for bar in resample_candles(candles_1m, tf_minutes)
        if bar.timestamp + span - ONE_MINUTE_MS <= now_ms
    ]


def _signature(trades) -> list[tuple]:
    return [
        (t.side.value, t.action.value, t.layer, round(t.price, 6), round(t.qty, 8))
        for t in trades
    ]


async def _run_paper(cfg: AppConfig, symbol: str, candles: list[Candle]) -> PaperBroker:
    broker = PaperBroker(cfg)
    history: list[Candle] = []
    for candle in candles:
        history.append(candle)
        ts = candle.timestamp
        broker.candles_5m[symbol] = _closed_bars(history, 5, ts)
        await broker.on_1m_tick(symbol, candle)
        if (ts + ONE_MINUTE_MS) % (5 * ONE_MINUTE_MS) == 0:
            await broker.on_5m_close(
                symbol,
                candles_5m=_closed_bars(history, 5, ts),
                candles_15m=_closed_bars(history, 15, ts),
                candles_1h=_closed_bars(history, 60, ts),
                candles_4h=_closed_bars(history, 240, ts),
            )
    return broker


@pytest.mark.parametrize("fill_model", ["conservative", "optimistic"])
def test_paper_broker_matches_backtest_engine(fill_model: str) -> None:
    cfg = AppConfig.from_yaml("config/settings_sweep_aggressive.yaml")
    cfg.backtest.fill_model = fill_model
    symbol = "BTCUSDT"
    cfg.symbols = {symbol: cfg.symbols[symbol]}
    candles = generate_synthetic_1m_candles(
        num_candles=3_000, start_price=60_000.0, seed=5, volatility_1m=0.002
    )

    engine_result = HedgeBacktestEngine(cfg).run({symbol: candles})
    broker = asyncio.run(_run_paper(cfg, symbol, candles))

    assert engine_result.trades, "scenario produced no trades; it would not test anything"
    assert _signature(broker.trades) == _signature(engine_result.trades)
    paper_equity = broker.wallet.account_equity(broker.cash, broker.unrealized_pnl_total())
    assert paper_equity == pytest.approx(engine_result.equity_curve[-1][1], rel=1e-9)


def test_isolated_liquidation_fills_at_the_gap_open() -> None:
    """A bar that opens past the liquidation price fills there, not at the liq price."""
    leg = PositionLeg(symbol="BTCUSDT", side=Side.LONG, layers=1, qty=1.0, avg_price=100.0)
    gap = Candle(timestamp=0, open=80.0, high=81.0, low=70.0, close=75.0, volume=1.0)
    hit = isolated_liquidation_fill(leg, gap, leverage=5, mmr=0.005)
    assert hit is not None
    fill_px, liq_px = hit
    assert fill_px == pytest.approx(80.0)
    assert fill_px < liq_px

    calm = Candle(timestamp=0, open=100.0, high=101.0, low=99.0, close=100.0, volume=1.0)
    assert isolated_liquidation_fill(leg, calm, leverage=5, mmr=0.005) is None


def test_maker_tp_needs_a_trade_through_only_when_conservative() -> None:
    touch = Candle(timestamp=0, open=99.0, high=100.0, low=98.0, close=99.5, volume=1.0)
    through = Candle(timestamp=0, open=99.0, high=100.5, low=98.0, close=100.2, volume=1.0)
    assert maker_tp_fills(Side.LONG, 100.0, touch, conservative=True) is False
    assert maker_tp_fills(Side.LONG, 100.0, through, conservative=True) is True
    assert maker_tp_fills(Side.LONG, 100.0, touch, conservative=False) is True


def test_pending_entry_expires_and_voids_on_layer_change() -> None:
    book = PendingEntryBook(timeout_minutes=3)
    intent = OrderIntent(
        symbol="BTCUSDT",
        side=Side.LONG,
        action=OrderAction.OPEN_LAYER,
        qty=1.0,
        limit_price=100.0,
        is_maker=True,
        target_layer=1,
        reason="test",
    )
    book.place("BTCUSDT", Side.LONG, intent, 100.0, 0, prev_layers=0)
    no_touch = Candle(timestamp=0, open=101.0, high=102.0, low=100.5, close=101.0, volume=1.0)
    assert book.check("BTCUSDT", Side.LONG, 0, no_touch, ONE_MINUTE_MS) is None
    assert ("BTCUSDT", Side.LONG) in book
    assert book.check("BTCUSDT", Side.LONG, 0, no_touch, 3 * ONE_MINUTE_MS) is None
    assert ("BTCUSDT", Side.LONG) not in book
    assert book.expired == 1

    book.place("BTCUSDT", Side.LONG, intent, 100.0, 0, prev_layers=0)
    assert book.check("BTCUSDT", Side.LONG, 1, no_touch, ONE_MINUTE_MS) is None
    assert ("BTCUSDT", Side.LONG) not in book
    assert book.expired == 2

    book.place("BTCUSDT", Side.LONG, intent, 100.0, 0, prev_layers=0)
    fills = Candle(timestamp=0, open=100.0, high=101.0, low=99.5, close=100.0, volume=1.0)
    order = book.check("BTCUSDT", Side.LONG, 0, fills, ONE_MINUTE_MS)
    assert order is not None and order.intent.limit_price == pytest.approx(100.0)


def test_sweep_wallet_compounding_and_blowup_step_down() -> None:
    cfg = AppConfig.from_yaml("config/settings_sweep_aggressive.yaml")
    ps = cfg.risk.profit_sweep
    ps.enabled = True
    ps.compound_enabled = True
    ps.compound_mode = "ratchet_10pct"
    ps.wallet_unit = 1_000.0
    ps.sweep_target = 1_100.0
    ps.compound_reinvest_pct = 0.1
    ps.compound_max_mult = 3.0
    ps.compound_reset_on_blowup = True
    ps.auto_refill_on_blowup = True
    ps.blowup_floor_pct = 0.5

    wallet = SweepWallet.from_config(ps, 10_000.0)
    assert wallet.starting_cash == pytest.approx(1_000.0)

    cash, event = wallet.on_flat(1_200.0, ps)
    assert event == "sweep"
    # 10% of the $200 profit is reinvested, the rest goes to the vault.
    assert wallet.wallet_unit == pytest.approx(1_020.0)
    assert wallet.vault_swept_total == pytest.approx(180.0)
    assert cash == pytest.approx(1_020.0)
    assert wallet.current_sweep_target == pytest.approx(1_122.0)

    cash, event = wallet.on_flat(400.0, ps)
    assert event == "blowup"
    assert wallet.blowup_count == 1
    # Remaining equity = 10000 + 180 + 400 - 1000 = $9,580 -> 10% = $958 -> floored at $1,000.
    assert wallet.wallet_unit == pytest.approx(1_000.0)
    assert cash == pytest.approx(1_000.0)
    assert wallet.total_capital_injected == pytest.approx(1_000.0 + 600.0)
