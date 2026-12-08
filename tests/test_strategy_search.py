"""Tests for the pre-registered daily strategy search."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis import strategy_search as ss


def _data(days: int = 900, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=days, freq="D")
    cols = list(ss.UNIVERSE)
    close = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0, 0.03, (days, len(cols))), axis=0)) * 100, index=idx, columns=cols
    )
    funding = pd.DataFrame(0.0003, index=idx, columns=cols)
    return close, funding


def test_carry_always_earns_funding_minus_entry_cost() -> None:
    close, funding = _data()
    elig = ss._eligible(close)
    r = ss.carry_returns(funding, elig)
    live = r[elig.any(axis=1)]
    assert np.isclose(live.iloc[0], 0.0003 - (ss.PERP_FEE + ss.SPOT_FEE))
    assert np.allclose(live.iloc[1:], 0.0003)


def test_tsmom_profits_from_persistent_trend_and_not_from_noise() -> None:
    close, funding = _data()
    funding[:] = 0.0
    trend = close.copy()
    trend.iloc[:, :5] = trend.iloc[:, :5].mul(np.exp(np.arange(len(trend)) * 0.004), axis=0)
    trend.iloc[:, 5:] = trend.iloc[:, 5:].mul(np.exp(-np.arange(len(trend)) * 0.004), axis=0)
    m_trend = ss.metrics(ss.tsmom_returns(trend, funding, 60, long_only=False).iloc[ss.MIN_HISTORY:])
    m_noise = ss.metrics(ss.tsmom_returns(close, funding, 60, long_only=False).iloc[ss.MIN_HISTORY:])
    assert m_trend["sharpe"] > 1.0
    assert m_noise["sharpe"] < m_trend["sharpe"]


def test_positions_use_only_past_information() -> None:
    close, funding = _data()
    base = ss.tsmom_returns(close, funding, 20, long_only=False)
    shocked = close.copy()
    shocked.iloc[-1] *= 5.0  # a future shock must not change earlier returns
    after = ss.tsmom_returns(shocked, funding, 20, long_only=False)
    assert np.allclose(base.iloc[:-1], after.iloc[:-1])


def test_protocol_reports_and_selects() -> None:
    close, funding = _data(days=2000)
    streams = {"carry": ss.carry_returns(funding, ss._eligible(close)), "x": ss.xsmom_returns(close, funding, 30)}
    rows = ss.run_protocol(streams)
    assert rows["carry"]["selected"]  # constant positive carry is perfectly steady
    assert set(rows["x"]) == {"discovery", "holdout", "positive_years", "selected"}


def test_leverage_table_scales_and_flags_ruin() -> None:
    idx = pd.date_range("2020-01-01", periods=2000, freq="D")
    r = pd.Series(0.001, index=idx)
    r.iloc[1500] = -0.3
    t = ss.leverage_table(r, levels=(1, 4))
    assert not t["1x"]["all"]["ruined"] and t["4x"]["all"]["ruined"]
    assert t["4x"]["holdout"]["ann_return"] > t["1x"]["holdout"]["ann_return"]
    assert t["4x"]["discovery"]["ann_return"] == -1.0
