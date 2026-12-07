"""Walk-forward (out-of-sample) validation tests."""

from __future__ import annotations

import pytest

from src.backtest.engine import HedgeBacktestEngine
from src.backtest.walk_forward import DAY_MS, format_walk_forward, main, make_folds, run_walk_forward
from src.data.bybit_fetcher import BybitDataFetcher
from src.data.synthetic import generate_synthetic_1m_candles
from src.models import AppConfig, OrderAction

START = 1_700_000_000_000 // DAY_MS * DAY_MS


def _cfg(entry_mult: float = 0.6) -> AppConfig:
    cfg = AppConfig.from_yaml("config/settings_5m_active.yaml")
    cfg.symbols = {"BTCUSDT": cfg.symbols["BTCUSDT"]}
    cfg.symbols["BTCUSDT"].allocation = 1.0
    cfg.strategy.entry_atr_mult = entry_mult
    return cfg


@pytest.fixture(scope="module")
def candles():
    return generate_synthetic_1m_candles(
        num_candles=12 * 1440, start_ms=START, start_price=60_000.0, regime="mixed", seed=3
    )


def test_make_folds_rolls_without_overlap_between_train_and_test() -> None:
    folds = make_folds(0, 100 * DAY_MS, train_days=30, test_days=10)
    assert len(folds) == 7
    for f in folds:
        assert f.train_end == f.test_start
        assert f.test_end - f.test_start == 10 * DAY_MS
    assert make_folds(0, 10 * DAY_MS, 30, 10) == []


def test_trade_start_blocks_entries_during_warmup(candles) -> None:
    start = START + 4 * DAY_MS
    res = HedgeBacktestEngine(_cfg()).run({"BTCUSDT": candles}, trade_start_ms=start)
    opens = [t for t in res.trades if t.action == OrderAction.OPEN_LAYER]
    assert all(t.timestamp_ms >= start for t in opens)
    assert res.equity_curve and res.equity_curve[0][0] >= start


def test_walk_forward_reports_in_and_out_of_sample(candles) -> None:
    cands = {"a": _cfg(0.6), "b": _cfg(1.2)}
    rep = run_walk_forward(cands, {"BTCUSDT": candles}, train_days=4, test_days=2, warmup_days=2)
    assert len(rep.folds) == 3  # 12 days of data: folds start at day 0, 2, 4
    for f in rep.folds:
        assert f.chosen in cands
        assert set(f.all_oos_returns) == {"a", "b"}
    text = format_walk_forward(rep, 4, 2)
    assert "OOS compounded return" in text


def test_cli_with_csv(tmp_path, candles, capsys) -> None:
    csv_path = tmp_path / "btc.csv"
    f = BybitDataFetcher(testnet=False)
    f.save_candles_csv("BTCUSDT", "1m", candles, path=csv_path)
    f.close()
    out = tmp_path / "wf.json"
    rc = main([
        "--config", "config/settings_5m_active.yaml",
        "--csv", f"BTCUSDT={csv_path}",
        "--train-days", "4", "--test-days", "2", "--warmup-days", "2",
        "--output", str(out),
    ])
    assert rc == 0
    assert out.exists()
    assert "Walk-forward" in capsys.readouterr().out
