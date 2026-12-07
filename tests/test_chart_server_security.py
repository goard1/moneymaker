"""Access-control tests for the local chart/monitor HTTP server."""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from src.execution.chart_server import is_trusted_origin, make_handler


@pytest.mark.parametrize(
    "origin,host,expected",
    [
        ("", "", True),
        ("http://127.0.0.1:8765", "", True),
        ("http://localhost:8765", "", True),
        ("http://192.168.0.5:8765", "", True),
        ("http://10.1.2.3", "", True),
        ("http://172.16.0.9", "", True),
        ("http://100.101.102.103", "", True),  # Tailscale CGNAT
        ("http://myhost.lan:8765", "myhost.lan:8765", True),  # same host
        ("http://10.evil.com", "", False),  # look-alike domain
        ("http://172.217.0.1", "", False),  # public 172.x
        ("http://100.1.1.1", "", False),  # public 100.x
        ("https://evil.example", "", False),
        ("null", "", False),
    ],
)
def test_is_trusted_origin(origin: str, host: str, expected: bool) -> None:
    assert is_trusted_origin(origin, host) is expected


@pytest.fixture()
def server(tmp_path: Path):
    html = tmp_path / "web" / "chart.html"
    html.parent.mkdir(parents=True)
    html.write_text("<html><head></head></html>")
    handler = make_handler(tmp_path, html)
    remote = {"flag": False}

    class Handler(handler):  # type: ignore[misc, valid-type]
        def _client_is_loopback(self) -> bool:
            return not remote["flag"] and super()._client_is_loopback()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", remote
    srv.shutdown()
    srv.server_close()


def test_state_has_no_wildcard_cors(server) -> None:
    base, _ = server
    r = httpx.get(f"{base}/api/state", trust_env=False, headers={"Origin": "https://evil.example"})
    assert r.status_code == 200
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}
    r2 = httpx.get(f"{base}/api/state", trust_env=False, headers={"Origin": "http://192.168.0.7:8765"})
    assert r2.headers.get("access-control-allow-origin") == "http://192.168.0.7:8765"


def test_cross_origin_post_blocked(server) -> None:
    base, _ = server
    r = httpx.post(f"{base}/api/reset_history", trust_env=False, json={}, headers={"Origin": "http://10.evil.com"})
    assert r.status_code == 403


def test_loopback_post_allowed(server) -> None:
    base, _ = server
    r = httpx.post(f"{base}/api/reset_history", trust_env=False, json={})
    assert r.status_code == 200


def test_remote_post_needs_token(server, monkeypatch) -> None:
    base, remote = server
    remote["flag"] = True
    monkeypatch.delenv("MONEYMAKER_CHART_TOKEN", raising=False)
    assert httpx.post(f"{base}/api/reset_history", trust_env=False, json={}).status_code == 403
    monkeypatch.setenv("MONEYMAKER_CHART_TOKEN", "s3cret")
    assert httpx.post(f"{base}/api/reset_history", trust_env=False, json={}).status_code == 403
    ok = httpx.post(f"{base}/api/reset_history", trust_env=False, json={}, headers={"X-Moneymaker-Token": "s3cret"})
    assert ok.status_code == 200


def test_remote_get_requires_token_only_when_configured(server, monkeypatch) -> None:
    base, remote = server
    remote["flag"] = True
    monkeypatch.delenv("MONEYMAKER_CHART_TOKEN", raising=False)
    assert httpx.get(f"{base}/api/state", trust_env=False).status_code == 200
    monkeypatch.setenv("MONEYMAKER_CHART_TOKEN", "s3cret")
    assert httpx.get(f"{base}/api/state", trust_env=False).status_code == 401
    assert httpx.get(f"{base}/api/state?token=s3cret", trust_env=False).status_code == 200
    # Pages stay reachable so the token can be passed on first load
    assert httpx.get(f"{base}/", trust_env=False).status_code == 200


def _fake_candles(n: int):
    from src.models import Candle

    return [
        Candle(timestamp=1_700_000_000_000 + i * 60_000, open=100, high=101, low=99, close=100, volume=1)
        for i in range(n)
    ]


def test_optimize_refuses_without_enough_real_candles(server, monkeypatch) -> None:
    import src.execution.chart_server as cs

    monkeypatch.setattr(cs, "fetch_recent_1m_candles", lambda sym, days: _fake_candles(100))
    base, _ = server
    r = httpx.post(f"{base}/api/optimize", json={"symbol": "BTCUSDT"}, trust_env=False)
    assert r.status_code == 400
    body = r.json()
    assert body["ok"] is False
    assert "합성" in body["error"]


def test_optimize_uses_real_candles_and_reports_source(server, monkeypatch, tmp_path: Path) -> None:
    import shutil

    import src.execution.chart_server as cs

    repo_root = Path(__file__).resolve().parents[1]
    (tmp_path / "config").mkdir(exist_ok=True)
    shutil.copy(repo_root / cs.DEFAULT_PRESET_PATH, tmp_path / cs.DEFAULT_PRESET_PATH)

    seen: dict = {}
    monkeypatch.setattr(cs, "fetch_recent_1m_candles", lambda sym, days: seen.update(days=days) or _fake_candles(1500))

    def fake_optimize(self, symbol, candles_1m, start_price, base_config):
        seen["n"] = len(candles_1m)
        seen["fill_model"] = base_config.backtest.fill_model
        return []

    monkeypatch.setattr(cs.AlphaOptimizer, "optimize", fake_optimize)
    base, _ = server
    r = httpx.post(f"{base}/api/optimize", json={"symbol": "btcusdt", "days": 99}, trust_env=False)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["symbol"] == "BTCUSDT"
    assert body["data"]["source"] == "bybit_1m"
    assert body["data"]["candles"] == 1500
    assert seen == {"days": cs.OPTIMIZE_MAX_DAYS, "n": 1500, "fill_model": "conservative"}
