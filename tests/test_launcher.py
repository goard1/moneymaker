"""Tests for Moneymaker all-in-one launcher helpers and AI mode overrides."""

from __future__ import annotations

from pathlib import Path

from src.ai.providers import MockAIReviewer
from src.execution.runner import _build_ai_gate
from src.launcher import (
    _ensure_runtime_files,
    is_real_secret,
    mask_secret,
    upsert_env_vars,
)
from src.models import AppConfig


def test_is_real_secret_and_mask() -> None:
    assert not is_real_secret("")
    assert not is_real_secret("your_bybit_api_key")
    assert not is_real_secret("placeholder_key_12345")
    assert not is_real_secret("short")
    assert is_real_secret("AIzaSyD1234567890abcdef")
    assert mask_secret("your_gemini_api_key") == "미설정"
    assert mask_secret("AIzaSyD1234567890abcdef") == "AIza****cdef"


def test_upsert_env_vars_preserves_comments_and_updates(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Header comment\n"
        "BYBIT_API_KEY=your_bybit_api_key\n"
        "GEMINI_API_KEY=your_gemini_api_key\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("BYBIT_API_KEY", raising=False)
    monkeypatch.delenv("MONEYMAKER_AI_MODE", raising=False)

    upsert_env_vars(
        env_file,
        {
            "BYBIT_API_KEY": "REAL_BYBIT_KEY_12345",
            "MONEYMAKER_AI_MODE": "local",
        },
    )

    content = env_file.read_text(encoding="utf-8")
    assert "# Header comment" in content
    assert "BYBIT_API_KEY=REAL_BYBIT_KEY_12345" in content
    assert "GEMINI_API_KEY=your_gemini_api_key" in content
    assert "MONEYMAKER_AI_MODE=local" in content


def test_ensure_runtime_files_bootstraps_standalone_dir(tmp_path: Path) -> None:
    res_root = tmp_path / "bundled"
    app_root = tmp_path / "standalone_exe_dir"
    (res_root / "config").mkdir(parents=True)
    (res_root / "web").mkdir(parents=True)
    (res_root / "config" / "settings_sweep_active.yaml").write_text("a: 1\n", encoding="utf-8")
    (res_root / "web" / "diagonal_trendline_chart.html").write_text("<html/>", encoding="utf-8")
    (res_root / ".env.example").write_text("BYBIT_API_KEY=your_bybit_api_key\n", encoding="utf-8")
    app_root.mkdir()

    _ensure_runtime_files(app_root, res_root)

    assert (app_root / "config" / "settings_sweep_active.yaml").exists()
    assert (app_root / "web" / "diagonal_trendline_chart.html").exists()
    assert (app_root / ".env").exists()
    assert (app_root / "logs").is_dir()


def test_build_ai_gate_respects_moneymaker_ai_mode(monkeypatch) -> None:
    cfg = AppConfig.from_yaml("config/settings_sweep_active.yaml")

    monkeypatch.setenv("MONEYMAKER_AI_MODE", "off")
    assert _build_ai_gate(cfg, force_mock=False) is None

    monkeypatch.setenv("MONEYMAKER_AI_MODE", "local")
    gate = _build_ai_gate(cfg, force_mock=False)
    assert gate is not None
    assert isinstance(gate.reviewer, MockAIReviewer)


def test_apply_compound_env_override(monkeypatch) -> None:
    from src.execution.runner import _apply_compound_env_override

    cfg = AppConfig.from_yaml("config/settings_sweep_active.yaml")
    monkeypatch.setenv("MONEYMAKER_COMPOUND_MODE", "method1")
    _apply_compound_env_override(cfg)
    assert cfg.risk.profit_sweep.compound_enabled is True
    assert cfg.risk.profit_sweep.compound_mode == "step_10pct"
    assert cfg.risk.profit_sweep.compound_max_mult == 5.0
    assert cfg.risk.profit_sweep.compound_reset_on_blowup is True

    monkeypatch.setenv("MONEYMAKER_COMPOUND_MODE", "ratchet")
    _apply_compound_env_override(cfg)
    assert cfg.risk.profit_sweep.compound_enabled is True
    assert cfg.risk.profit_sweep.compound_mode == "ratchet_10pct"
    assert cfg.risk.profit_sweep.compound_max_mult == 0.0
    assert cfg.risk.profit_sweep.compound_wallet_pct == 0.10

    monkeypatch.setenv("MONEYMAKER_COMPOUND_MODE", "fixed")
    _apply_compound_env_override(cfg)
    assert cfg.risk.profit_sweep.compound_enabled is False


def test_load_daily_pnl_aggregates_by_date(tmp_path: Path) -> None:
    import json
    from src.execution.chart_server import load_daily_pnl

    # Two trades on day 1 and one trade on day 2
    t1 = {"timestamp_ms": 1733356800000, "symbol": "BTCUSDT", "side": "LONG", "action": "CLOSE_TP", "layer": 1, "price": 95000.0, "qty": 0.01, "fee": 0.2, "realized_pnl": 12.5, "reason": "TP"}
    t2 = {"timestamp_ms": 1733360400000, "symbol": "XRPUSDT", "side": "SHORT", "action": "CLOSE_TP", "layer": 1, "price": 2.0, "qty": 100.0, "fee": 0.1, "realized_pnl": -2.5, "reason": "EXIT"}
    t3 = {"timestamp_ms": 1733443200000, "symbol": "BTCUSDT", "side": "SHORT", "action": "CLOSE_TP", "layer": 1, "price": 94000.0, "qty": 0.01, "fee": 0.2, "realized_pnl": 20.0, "reason": "TP"}
    (tmp_path / "live_trades_history.jsonl").write_text(
        "\n".join(json.dumps(x) for x in (t1, t2, t3)) + "\n", encoding="utf-8"
    )
    (tmp_path / "live_state.json").write_text(
        json.dumps({"total_equity": 1030.0, "unrealized_pnl": 5.0, "trades": [t3]}),
        encoding="utf-8",
    )

    res = load_daily_pnl(tmp_path)
    assert res["ok"] is True
    assert res["summary"]["total_closes"] == 3
    assert res["summary"]["total_realized_pnl"] == 30.0
    assert res["summary"]["total_return_pct"] == 3.0
    assert len(res["daily"]) == 2
    assert len(res["recent_trades"]) == 3


def test_sync_bybit_closed_pnl_records_deduplicates(tmp_path: Path) -> None:
    from src.execution.runner import sync_bybit_closed_pnl_records
    from src.models import Side, TradeRecord

    hist = tmp_path / "live_trades_history.jsonl"
    trades: list[TradeRecord] = []
    bybit_rows = [
        {
            "orderId": "ord-1",
            "symbol": "BTCUSDT",
            "side": "Sell",  # closing a LONG
            "closedSize": "0.004",
            "avgEntryPrice": "94000",
            "avgExitPrice": "94800",
            "closedPnl": "3.12",
            "updatedTime": "1733443200000",
        },
        {
            "orderId": "ord-2",
            "symbol": "XRPUSDT",
            "side": "Buy",  # closing a SHORT
            "closedSize": "516",
            "avgEntryPrice": "2.10",
            "avgExitPrice": "2.05",
            "closedPnl": "25.40",
            "updatedTime": "1733446800000",
        },
    ]

    added1 = sync_bybit_closed_pnl_records(bybit_rows, trades, hist)
    assert added1 == 2
    assert trades[0].side == Side.LONG
    assert trades[1].side == Side.SHORT
    assert trades[0].realized_pnl == 3.12
    assert hist.exists()

    # Re-syncing the exact same Bybit rows after a restart must add 0 duplicates
    added2 = sync_bybit_closed_pnl_records(bybit_rows, trades, hist)
    assert added2 == 0
    assert len(trades) == 2


def test_reset_trade_history_blocks_old_bybit_reimport(tmp_path: Path) -> None:
    import json
    from src.execution.chart_server import load_daily_pnl, reset_trade_history
    from src.execution.runner import sync_bybit_closed_pnl_records
    from src.models import TradeRecord

    hist = tmp_path / "live_trades_history.jsonl"
    hist.write_text('{"timestamp_ms":1733443200000,"symbol":"BTCUSDT","side":"LONG","action":"CLOSE_TP","layer":1,"price":95000,"qty":0.01,"fee":0.1,"realized_pnl":15.0,"reason":"TP"}\n', encoding="utf-8")
    (tmp_path / "live_state.json").write_text(json.dumps({"total_equity": 1015.0, "trades": [{"timestamp_ms": 1733443200000, "symbol": "BTCUSDT"}]}), encoding="utf-8")

    res = reset_trade_history(tmp_path, clear_logs=True)
    assert res["ok"] is True
    assert load_daily_pnl(tmp_path)["recent_trades"] == []

    # Old Bybit closed-pnl rows prior to reset_at_ms must NOT be re-imported
    trades: list[TradeRecord] = []
    old_rows = [{"orderId": "old-1", "symbol": "BTCUSDT", "side": "Sell", "closedSize": "0.01", "avgEntryPrice": "94000", "avgExitPrice": "95000", "closedPnl": "10.0", "updatedTime": "1733443200000"}]
    assert sync_bybit_closed_pnl_records(old_rows, trades, hist) == 0


def test_run_live_refuses_mainnet_url_without_flag(monkeypatch) -> None:
    import asyncio
    from argparse import Namespace
    from src.execution.runner import run_live_command

    monkeypatch.setenv("BYBIT_API_KEY", "dummy_key_12345")
    monkeypatch.setenv("BYBIT_API_SECRET", "dummy_secret_12345")
    monkeypatch.setenv("BYBIT_BASE_URL", "https://api.bybit.com")
    args = Namespace(
        config="config/settings_sweep_aggressive.yaml",
        confirm_live=True,
        mainnet=False,
        duration=1.0,
        state="live_state.json",
    )
    rc = asyncio.run(run_live_command(args))
    assert rc == 2





