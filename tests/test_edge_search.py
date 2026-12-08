"""Tests for the pre-registered edge search."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.edge_search import (
    candidate_rules,
    evaluate_symbol,
    holm,
    resample,
    select_and_validate,
    trades_for,
)


def _frame(log_price: np.ndarray, start: str = "2023-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(log_price), freq="1min", tz="UTC")
    c = np.exp(log_price)
    o = np.concatenate([[c[0]], c[:-1]])
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0002, "low": np.minimum(o, c) * 0.9998, "close": c}, index=idx)


def test_resample_labels_bars_by_close_time() -> None:
    df = _frame(np.log(np.arange(1, 31, dtype=float)))
    r = resample(df, 15)
    assert r.index[0] == df.index[0] + pd.Timedelta(minutes=15)
    assert r["close"].iloc[0] == df["close"].iloc[14]


def test_trades_do_not_overlap_and_use_side_sign() -> None:
    df = _frame(np.linspace(0, 0.1, 600))  # steady uptrend
    times = df.index[[10, 20, 100, 400]].to_numpy()
    long_ = trades_for(times, df["close"], 60, "LONG")
    short = trades_for(times, df["close"], 60, "SHORT")
    assert len(long_) == 3  # t=20 overlaps the trade opened at t=10
    assert (long_["ret"] > 0).all() and (short["ret"] < 0).all()


def test_holm_rejects_in_order() -> None:
    assert holm([0.001, 0.02, 0.5]) == [True, True, False]
    assert holm([0.001, 0.03, 0.5]) == [True, False, False]
    assert holm([0.01, 0.02]) == [True, True]


def test_search_finds_reversion_on_mean_reverting_series_only() -> None:
    rng = np.random.default_rng(0)
    n = 60 * 24 * 120
    # 1h-scale mean reversion: OU on top of a small random walk
    x = np.zeros(n)
    e = rng.normal(0, 0.0008, n)
    for i in range(1, n):
        x[i] = x[i - 1] * (1 - 1 / 240) + e[i]
    rw = np.cumsum(rng.normal(0, 0.0002, n))
    df = _frame(x + rw)
    rules = [r for r in candidate_rules() if r.family == "zdev" and r.tf == 60 and r.n == 20 and r.k == 2.0 and r.hold == 240]
    split = df.index[0] + pd.Timedelta(days=90)
    res = evaluate_symbol(df, rules, split)
    for name, r in res.items():
        assert r["discovery"]["n"] > 20
        assert r["discovery"]["mean_gross"] > 0, name

    pure = _frame(np.cumsum(rng.normal(0, 0.0008, n)))
    res_rw = evaluate_symbol(pure, rules, split)
    summary = select_and_validate({"RW": res_rw})
    assert summary["selected"] == []
