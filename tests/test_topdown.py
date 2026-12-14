"""Unit and HTTP tests for Top-Down Multi-Timeframe Break & Retest Analyzer."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from src.analysis.topdown import analyze_topdown_candles
from src.execution.chart_server import make_handler


def _make_trend_bars(n: int, start: float, step: float, wobble: float = 0.2) -> list[dict[str, float]]:
    bars = []
    px = start
    for i in range(n):
        # Zigzag with clear directional drift so swing highs/lows are cleanly formed
        wave = wobble if (i % 4 in (1, 2)) else -wobble * 0.5
        o = px
        c = px + step + wave
        hi = max(o, c) + abs(wobble) * 0.4
        lo = min(o, c) - abs(wobble) * 0.4
        bars.append({"ts": float(i * 3_600_000), "open": o, "high": hi, "low": lo, "close": c})
        px = c
    return bars


def test_topdown_aligned_uptrend_and_downtrend() -> None:
    w_up = _make_trend_bars(30, 100.0, 2.0, 0.5)
    d_up = _make_trend_bars(40, 120.0, 1.2, 0.4)
    h4_up = _make_trend_bars(50, 140.0, 0.8, 0.3)
    h1_up = _make_trend_bars(50, 160.0, 0.4, 0.2)

    res_up = analyze_topdown_candles("BTCUSDT", w_up, d_up, h4_up, h1_up)
    assert res_up["aligned"] == "LONG"
    assert res_up["setup"] is not None
    assert res_up["setup"]["side"] == "LONG"
    assert res_up["setup"]["take_profit_3r"] > res_up["setup"]["take_profit_2r"] > res_up["setup"]["entry"] > res_up["setup"]["stop_loss"]
    assert res_up["setup"]["when_to_enter"] and res_up["setup"]["when_to_exit"]

    w_dn = _make_trend_bars(30, 200.0, -2.0, 0.5)
    d_dn = _make_trend_bars(40, 180.0, -1.2, 0.4)
    h4_dn = _make_trend_bars(50, 160.0, -0.8, 0.3)
    h1_dn = _make_trend_bars(50, 140.0, -0.4, 0.2)

    res_dn = analyze_topdown_candles("BTCUSDT", w_dn, d_dn, h4_dn, h1_dn)
    assert res_dn["aligned"] == "SHORT"
    assert res_dn["setup"] is not None
    assert res_dn["setup"]["side"] == "SHORT"
    assert res_dn["setup"]["take_profit_3r"] < res_dn["setup"]["take_profit_2r"] < res_dn["setup"]["entry"] < res_dn["setup"]["stop_loss"]
    assert res_dn["setup"]["when_to_enter"] and res_dn["setup"]["when_to_exit"]


def test_topdown_mixed_alignment_returns_none() -> None:
    w_up = _make_trend_bars(30, 100.0, 2.0, 0.5)
    d_dn = _make_trend_bars(40, 180.0, -1.2, 0.4)
    h4_up = _make_trend_bars(50, 140.0, 0.8, 0.3)
    h1_up = _make_trend_bars(50, 160.0, 0.4, 0.2)

    res = analyze_topdown_candles("XRPUSDT", w_up, d_dn, h4_up, h1_up)
    assert res["aligned"] == "NONE"
    assert res["setup"] is None


def test_chart_server_topdown_route(tmp_path: Path, monkeypatch) -> None:
    web_dir = tmp_path / "web"
    web_dir.mkdir()
    (web_dir / "diagonal_trendline_chart.html").write_text("<html>chart</html>", encoding="utf-8")

    import src.analysis.topdown as td_mod

    monkeypatch.setattr(
        td_mod,
        "fetch_topdown_analysis",
        lambda sym: {"symbol": sym, "aligned": "SHORT", "verdict": "하락 일치", "setup": None, "timeframes": {}},
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path, web_dir / "diagonal_trendline_chart.html"))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/topdown?symbol=ETHUSDT", timeout=5) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
            assert data["symbol"] == "ETHUSDT"
            assert data["aligned"] == "SHORT"
    finally:
        server.shutdown()
        server.server_close()


def test_scan_topdown_universe_sorts_by_readiness(monkeypatch) -> None:
    import src.analysis.topdown as td_mod

    monkeypatch.setattr(td_mod, "TOPDOWN_SCAN_UNIVERSE", ["BTCUSDT", "ETHUSDT", "XRPUSDT"])

    def _fake_fetch(sym: str) -> dict:
        if sym == "BTCUSDT":
            return {"symbol": sym, "aligned": "NONE", "verdict": "대기", "setup": None}
        if sym == "ETHUSDT":
            return {
                "symbol": sym,
                "aligned": "LONG",
                "verdict": "상승 일치",
                "setup": {"entry_status": "READY_NOW", "side": "LONG", "entry": 3000.0, "stop_loss": 2900.0, "take_profit_3r": 3300.0},
            }
        return {
            "symbol": sym,
            "aligned": "SHORT",
            "verdict": "하락 일치",
            "setup": {"entry_status": "WAIT_RETEST", "side": "SHORT", "entry": 2.0, "stop_loss": 2.1, "take_profit_3r": 1.7},
        }

    monkeypatch.setattr(td_mod, "fetch_topdown_analysis", _fake_fetch)
    rows = td_mod.scan_topdown_universe(symbols=("BTCUSDT", "ETHUSDT", "XRPUSDT"))
    assert [r["symbol"] for r in rows] == ["ETHUSDT", "XRPUSDT", "BTCUSDT"]
    assert rows[0]["entry_status"] == "READY_NOW"
    assert rows[0]["side"] == "LONG"


def test_chart_server_topdown_scan_route(tmp_path: Path, monkeypatch) -> None:
    web_dir = tmp_path / "web"
    web_dir.mkdir()
    (web_dir / "diagonal_trendline_chart.html").write_text("<html>chart</html>", encoding="utf-8")

    import src.analysis.topdown as td_mod

    monkeypatch.setattr(
        td_mod,
        "scan_topdown_universe",
        lambda: [{"symbol": "SOLUSDT", "aligned": "LONG", "entry_status": "READY_NOW", "verdict": "ok", "side": "LONG"}],
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path, web_dir / "diagonal_trendline_chart.html"))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/topdown_scan", timeout=5) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
            assert data["ok"] is True
            assert data["results"][0]["symbol"] == "SOLUSDT"
    finally:
        server.shutdown()
        server.server_close()

