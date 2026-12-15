"""Unit and HTTP integration tests for the Web GUI Control Center & BotProcessController."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from src.execution.bot_controller import BotProcessController
from src.execution.chart_server import make_handler


def test_bot_controller_save_mask_and_preserve_secrets(tmp_path: Path) -> None:
    ctrl = BotProcessController(tmp_path)

    # Save initial settings + secrets
    st = ctrl.save_settings({
        "network": "demo",
        "preset": "ai_regime_safe",
        "ai_mode": "gemini",
        "ai_model": "gemini-flash-lite-latest",
        "auto_sweep_transfer": "internal",
        "sweep_to_account": "FUND",
        "bybit_api_key": "BYBIT_KEY_12345678",
        "bybit_api_secret": "BYBIT_SEC_87654321",
        "gemini_api_key": "AIzaSy_SECRET_KEY_9999",
    })
    assert st["network"] == "demo"
    assert st["preset"] == "ai_regime_safe"
    assert st["auto_sweep_transfer"] == "internal"
    assert st["secrets"]["bybit_api_key_set"] is True
    assert "12345678" not in st["secrets"]["bybit_api_key_masked"]
    assert st["secrets"]["gemini_api_key_set"] is True

    # Saving again with blank secret fields must preserve existing keys
    st2 = ctrl.save_settings({
        "network": "paper",
        "preset": "defensive",
        "ai_mode": "local",
        "bybit_api_key": "",
        "bybit_api_secret": "",
        "gemini_api_key": "",
    })
    assert st2["network"] == "paper"
    assert st2["preset"] == "defensive"
    assert st2["secrets"]["bybit_api_key_set"] is True
    assert st2["secrets"]["gemini_api_key_set"] is True


def test_bot_controller_runner_args_and_safety_guards(tmp_path: Path) -> None:
    ctrl = BotProcessController(tmp_path)

    assert ctrl.build_runner_args({"preset": "ai_regime", "network": "demo"}) == [
        "ai-regime", "--state", "logs/ai_regime_paper_state.json", "--capital", "10000"
    ]
    assert ctrl.build_runner_args({"preset": "ai_regime_safe", "network": "mainnet"}) == [
        "ai-regime", "--state", "logs/ai_regime_safe_paper_state.json", "--capital", "10000", "--dd-brake"
    ]
    assert ctrl.build_runner_args({"preset": "aggressive", "network": "mainnet"}) == [
        "live", "--config", "config/settings_sweep_aggressive.yaml", "--confirm-live", "--mainnet"
    ]
    assert ctrl.build_runner_args({"preset": "defensive", "network": "paper"}) == [
        "paper", "--config", "config/settings_sweep_defensive.yaml", "--state", "paper_state.json"
    ]

    # Mainnet start without confirmation must be rejected
    ctrl.save_settings({"network": "mainnet", "preset": "aggressive", "bybit_api_key": "KEY_12345678", "bybit_api_secret": "SEC_12345678"})
    with pytest.raises(ValueError, match="Mainnet"):
        ctrl.start_bot(confirm_mainnet=False)


def test_bot_controller_reset_cooldown(tmp_path: Path) -> None:
    state_file = tmp_path / "live_state.json"
    state_file.write_text(json.dumps({
        "equity": 9113.05,
        "risk_state": {"peak_equity": 100000.0, "cooldown_until_ms": 9999999999999},
    }))
    ctrl = BotProcessController(tmp_path)
    res = ctrl.reset_cooldown()
    assert res["ok"] is True
    reloaded = json.loads(state_file.read_text())
    assert reloaded["risk_state"]["cooldown_until_ms"] is None
    assert reloaded["risk_state"]["peak_equity"] == pytest.approx(9113.05)


def test_chart_server_control_panel_http_endpoints(tmp_path: Path) -> None:
    web_dir = tmp_path / "web"
    web_dir.mkdir()
    (web_dir / "diagonal_trendline_chart.html").write_text("<html>chart</html>", encoding="utf-8")
    (web_dir / "control_panel.html").write_text("<html>control_panel</html>", encoding="utf-8")

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path, web_dir / "diagonal_trendline_chart.html"))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1. GET /control
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/control", timeout=5) as r:
            assert r.status == 200
            assert "control_panel" in r.read().decode("utf-8")

        # 2. POST /api/settings
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/settings",
            data=json.dumps({"network": "demo", "preset": "ai_regime", "ai_mode": "local"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
            assert data["preset"] == "ai_regime"
            assert data["ai_mode"] == "local"

        # 3. GET /api/bot/status
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/bot/status", timeout=5) as r:
            assert r.status == 200
            st = json.loads(r.read().decode("utf-8"))
            assert st["running"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_save_settings_stops_running_bot(tmp_path: Path) -> None:
    class _FakeProc:
        pid = 99999
        def poll(self):
            return None
        def terminate(self):
            self.terminated = True
        def wait(self, timeout=None):
            return 0

    ctrl = BotProcessController(tmp_path)
    ctrl._proc = _FakeProc()  # type: ignore[assignment]
    res = ctrl.save_settings({"network": "paper", "preset": "defensive", "ai_mode": "local"})
    assert res["stopped_for_edit"] is True
    assert ctrl.get_status()["running"] is False


def test_bot_log_reader_tees_to_file(tmp_path: Path, capsys) -> None:
    import io

    class _ProcWithStdout:
        stdout = io.StringIO("line one\nline two\n")

        def poll(self):
            return 0

    ctrl = BotProcessController(tmp_path)
    ctrl._log_reader(_ProcWithStdout())  # type: ignore[arg-type]
    log_file = tmp_path / "logs" / "bot.log"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "line one" in content
    assert "line two" in content
    captured = capsys.readouterr()
    assert "line one" in captured.out
    assert "line two" in captured.out


def test_load_latest_bot_state_supports_ai_regime_hybrid(tmp_path: Path) -> None:
    from src.execution.chart_server import load_latest_bot_state

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True)
    (logs_dir / "ai_regime_paper_state.json").write_text(
        json.dumps(
            {
                "mode": "ai_regime_hybrid_paper",
                "equity": 12345.67,
                "initial_capital": 10000.0,
                "last_prices": {"BTCUSDT": 90000.0},
                "positions_qty": {"BTCUSDT": 0.1},
                "last_decision": {"regime": "TRENDING_UP", "active_strategy": "MOMENTUM", "timestamp_ms": 1700000000000},
            }
        ),
        encoding="utf-8",
    )
    st = load_latest_bot_state(tmp_path)
    assert st["connected"] is True
    assert st["mode"] == "ai_regime_hybrid_paper"
    assert st["total_equity"] == 12345.67
    assert st["positions"]["BTCUSDT"]["long_leg"]["qty"] == 0.1


def test_load_daily_pnl_analytics_and_paper_close_position(tmp_path: Path) -> None:
    from src.execution.chart_server import close_bot_position, load_daily_pnl

    paper = {
        "mode": "paper",
        "cash": 1000.0,
        "total_equity": 1000.0,
        "mark_prices": {"BTCUSDT": 92000.0},
        "positions": {
            "BTCUSDT": {
                "long_leg": {"side": "LONG", "qty": 0.01, "avg_price": 90000.0, "layers": 1, "unrealized_pnl": 20.0},
                "short_leg": {"side": "SHORT", "qty": 0.0, "avg_price": 0.0, "layers": 0, "unrealized_pnl": 0.0},
            }
        },
        "trades": [
            {"timestamp_ms": 1700000000000, "symbol": "BTCUSDT", "side": "LONG", "action": "CLOSE_TP", "realized_pnl": 30.0, "fee": 0.5},
            {"timestamp_ms": 1700000060000, "symbol": "ETHUSDT", "side": "SHORT", "action": "CLOSE_SL", "realized_pnl": -10.0, "fee": 0.2},
        ],
    }
    (tmp_path / "paper_state.json").write_text(json.dumps(paper), encoding="utf-8")

    dp = load_daily_pnl(tmp_path)
    assert dp["analytics"]["profit_factor"] == 3.0
    assert dp["analytics"]["avg_win"] == 30.0
    assert dp["analytics"]["avg_loss"] == 10.0
    assert len(dp["analytics"]["by_symbol"]) == 2

    res = close_bot_position(tmp_path, None, {"symbol": "BTCUSDT", "side": "LONG", "stop_bot": False})
    assert res["ok"] is True
    assert len(res["closed"]) == 1
    assert res["closed"][0]["realized_pnl"] == 20.0

    updated = json.loads((tmp_path / "paper_state.json").read_text(encoding="utf-8"))
    assert updated["positions"]["BTCUSDT"]["long_leg"]["qty"] == 0.0
    assert updated["cash"] == 1020.0


def test_chart_server_market_intel_route(tmp_path: Path, monkeypatch) -> None:
    web_dir = tmp_path / "web"
    web_dir.mkdir()
    (web_dir / "diagonal_trendline_chart.html").write_text("<html>chart</html>", encoding="utf-8")

    import src.execution.chart_server as cs_mod

    monkeypatch.setattr(
        cs_mod,
        "fetch_market_microstructure",
        lambda sym: {"ok": True, "symbol": sym, "funding_pct": 0.01, "overheat": "NORMAL", "tip": "ok"},
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path, web_dir / "diagonal_trendline_chart.html"))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/market_intel?symbol=SOLUSDT", timeout=5) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
            assert data["ok"] is True
            assert data["symbol"] == "SOLUSDT"
            assert data["funding_pct"] == 0.01
    finally:
        server.shutdown()
        server.server_close()


def test_custom_circuit_breaker_settings_and_risk_trigger(tmp_path: Path) -> None:
    from src.core.risk import RiskManager
    from src.models import AppConfig, RiskParams

    ctrl = BotProcessController(tmp_path)
    saved = ctrl.save_settings({"network": "demo", "preset": "aggressive", "cb_enabled": True, "cb_dd_pct": 30, "cb_max_loss_usd": 250})
    assert saved["cb_enabled"] is True
    assert saved["cb_dd_pct"] == 30.0
    assert saved["cb_max_loss_usd"] == 250.0

    rm = RiskManager(AppConfig(risk=RiskParams(circuit_breaker_dd_pct=0.85, circuit_breaker_max_loss_usd=250.0, circuit_breaker_cooldown_hours=1.0)))
    assert rm.check_circuit_breaker(1000.0, 1000.0, -100.0, 1_000_000) is False
    assert rm.check_circuit_breaker(1000.0, 1000.0, -260.0, 1_001_000) is True


def test_classify_oi_flow_and_route(tmp_path: Path, monkeypatch) -> None:
    import src.execution.chart_server as cs_mod

    assert cs_mod.classify_oi_flow(1.2, 0.8)[0] == "NEW_LONG"
    assert cs_mod.classify_oi_flow(1.2, -0.8)[0] == "SHORT_LIQ"
    assert cs_mod.classify_oi_flow(-1.2, 0.8)[0] == "NEW_SHORT"
    assert cs_mod.classify_oi_flow(-1.2, -0.8)[0] == "LONG_LIQ"
    assert cs_mod.classify_oi_flow(0.02, 0.01)[0] == "NEUTRAL"

    web_dir = tmp_path / "web"
    web_dir.mkdir()
    (web_dir / "diagonal_trendline_chart.html").write_text("<html>chart</html>", encoding="utf-8")
    monkeypatch.setattr(
        cs_mod,
        "fetch_oi_flow_table",
        lambda: {"ok": True, "rows": [{"symbol": "BTCUSDT", "flow_code": "LONG_LIQ", "flow_label": "🟠 롱 청산(투매)"}]},
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path, web_dir / "diagonal_trendline_chart.html"))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/oi_flow", timeout=5) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
            assert data["ok"] is True
            assert data["rows"][0]["flow_code"] == "LONG_LIQ"
    finally:
        server.shutdown()
        server.server_close()


def test_connection_and_macro_hud_routes(tmp_path: Path, monkeypatch) -> None:
    import src.execution.chart_server as cs_mod

    web_dir = tmp_path / "web"
    web_dir.mkdir()
    (web_dir / "diagonal_trendline_chart.html").write_text("<html>chart</html>", encoding="utf-8")

    monkeypatch.setattr(
        cs_mod,
        "fetch_macro_hud",
        lambda: {"ok": True, "kimp_pct": 1.23, "fng_value": 65, "fng_label": "탐욕", "macro_events": []},
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path, web_dir / "diagonal_trendline_chart.html"))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/bot/test_connection",
            data=json.dumps({"network": "paper"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            res = json.loads(r.read().decode("utf-8"))
            assert res["ok"] is True
            assert res["network"] == "paper"

        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/bot/test_connection",
            data=json.dumps({"network": "demo"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as r:
            res2 = json.loads(r.read().decode("utf-8"))
            assert res2["ok"] is False

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/macro_hud", timeout=5) as r:
            m = json.loads(r.read().decode("utf-8"))
            assert m["ok"] is True
            assert m["kimp_pct"] == 1.23
            assert m["fng_value"] == 65
    finally:
        server.shutdown()
        server.server_close()





