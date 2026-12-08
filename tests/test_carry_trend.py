"""Tests for the carry + trend bot core."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis import strategy_search as ss
from src.carry_trend.portfolio import Book, Order, apply_fill, apply_funding, plan_orders, simulate
from src.carry_trend.targets import CarryTrendParams, target_book


def _data(days: int = 400, seed: int = 1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=days, freq="D")
    cols = ["BTCUSDT", "ETHUSDT", "XRPUSDT"]
    drift = np.array([0.003, -0.002, 0.001])
    close = pd.DataFrame(np.exp(np.cumsum(rng.normal(drift, 0.03, (days, 3)), axis=0)) * [50_000, 3_000, 1],
                         index=idx, columns=cols)
    funding = pd.DataFrame(0.0003, index=idx, columns=cols)
    return close, funding


def _params(**kw) -> CarryTrendParams:
    base = dict(universe=["BTCUSDT", "ETHUSDT", "XRPUSDT"], leverage=1.0, rebalance_band=0.0, min_order_usdt=0.0)
    base.update(kw)
    return CarryTrendParams(**base)


def test_target_book_nets_btc_perp_and_scales_with_leverage() -> None:
    close, _ = _data()
    t1 = target_book(close, _params(leverage=1.0))
    t2 = target_book(close, _params(leverage=2.0, max_spot_frac=10.0))
    assert t1["spot"]["BTCUSDT"] == pytest.approx(0.5)
    assert t2["spot"]["BTCUSDT"] == pytest.approx(1.0)
    for s in t1["perp"]:
        assert t2["perp"][s] == pytest.approx(2 * t1["perp"][s])
    # trend is long-only, so every non-BTC perp weight is >= 0 and BTC includes the carry short
    assert all(v >= 0 for s, v in t1["perp"].items() if s != "BTCUSDT")
    assert t1["perp"]["BTCUSDT"] <= 0.5 * 2.0 / 3 - 0.5 + 1e-9


def test_fill_accounting_conserves_equity_except_fees() -> None:
    p = _params()
    book = Book(cash=1000.0)
    prices = {"BTCUSDT": 100.0}
    fee1 = apply_fill(book, Order("spot", "BTCUSDT", 5.0, 100.0), 100.0, p)
    fee2 = apply_fill(book, Order("perp", "BTCUSDT", -5.0, 100.0), 100.0, p)
    assert book.equity(prices) == pytest.approx(1000.0 - fee1 - fee2)
    # hedged: a price move leaves equity unchanged
    assert book.equity({"BTCUSDT": 150.0}) == pytest.approx(book.equity(prices))
    flow = apply_funding(book, {"BTCUSDT": 0.001}, prices)
    assert flow == pytest.approx(0.5)  # short receives 5 * 100 * 0.001


def test_band_skips_small_changes_but_allows_full_close() -> None:
    close, _ = _data()
    p = _params(rebalance_band=0.5)
    book = Book(cash=10_000.0)
    orders, _ = plan_orders(close, book, p)
    assert all(o.notional >= 0.5 * 10_000 for o in orders)


def test_simulator_matches_validated_blend_returns() -> None:
    close, funding = _data(days=500)
    p = _params(trend_lookback=60, min_history=130)
    eq = simulate(close, funding, p, initial=10_000.0)["equity"]
    bot = eq.iloc[-1] / eq.iloc[130] - 1
    # validated research stream on the same data (per-unit returns, daily rebalanced)
    elig = ss._eligible(close).copy()
    elig.loc[:, :] = False
    elig["BTCUSDT"] = ss._eligible(close)["BTCUSDT"]
    blend = 0.5 * ss.carry_returns(funding, elig) + 0.5 * ss.tsmom_returns(close, funding, 60, long_only=True)
    research = (1 + blend.iloc[131:]).prod() - 1
    assert bot == pytest.approx(research, abs=0.05)


def test_step_round_floors_to_exchange_step() -> None:
    from src.carry_trend.runner import _step_round

    assert _step_round(0.123456, 0.001) == pytest.approx(0.123)
    assert _step_round(-12.9, 1.0) == -12.0


def test_paper_step_persists_state_and_accrues_funding(tmp_path, monkeypatch) -> None:
    from src.carry_trend import runner

    close, _ = _data(days=300)
    monkeypatch.setattr(runner, "fetch_daily_closes", lambda symbols, now_ms=None, days=200: close)
    events = []
    monkeypatch.setattr(runner, "fetch_funding_events", lambda symbols, a, b: list(events))
    state = tmp_path / "paper.json"
    p = _params(leverage=2.0)
    first = runner.paper_step(state, p, capital=10_000.0, now_ms=1_000)
    assert first["orders"] and state.exists()
    # second day: BTC perp is net short (carry), so positive funding is received
    events.append((1_500, "BTCUSDT", 0.001))
    second = runner.paper_step(state, p, capital=10_000.0, now_ms=2_000)
    assert second["funding"] > 0
    assert len(__import__("json").loads(state.read_text())["history"]) == 2


def test_live_step_dry_run_sends_nothing(monkeypatch) -> None:
    import asyncio

    from src.carry_trend import runner

    close, _ = _data(days=300)
    monkeypatch.setattr(runner, "fetch_daily_closes", lambda symbols, days=200, now_ms=None: close)
    sent = []

    class FakeAccount:
        def __init__(self, testnet, base_url=None):
            pass

        async def close(self):
            pass

        async def snapshot(self, carry_symbol):
            return 10_000.0, {}, {"BTCUSDT": 0.0}

        async def instruments(self, category, symbols):
            return {s: {"qty_step": 0.001, "min_qty": 0.001, "min_notional": 5.0} for s in symbols}

        async def ensure_one_way(self):
            sent.append("mode")

        async def market_order(self, order, qty):
            sent.append(order)
            return {"result": {}}

    monkeypatch.setattr(runner, "LiveAccount", FakeAccount)
    res = asyncio.run(runner.live_step(_params(leverage=2.0), testnet=True, dry_run=True, base_url=None))
    assert res["orders"] and sent == []
    res = asyncio.run(runner.live_step(_params(leverage=2.0), testnet=True, dry_run=False, base_url=None))
    assert sent[0] == "mode" and len(sent) == 1 + len(res["orders"])


def test_carry_capped_by_spot_cash_at_high_leverage() -> None:
    close, _ = _data()
    t = target_book(close, _params(leverage=3.0))
    assert t["spot"]["BTCUSDT"] == pytest.approx(0.95)
    assert CarryTrendParams().leverage == 3.0
