"""Lightweight local HTTP server for the real-time diagonal trendline chart + live bot state."""

from __future__ import annotations

import argparse
import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _compute_tp_price(leg: dict[str, Any], side: str, tp_cfg: dict[str, Any]) -> float | None:
    qty = float(leg.get("qty", 0.0) or 0.0)
    avg = float(leg.get("avg_price", 0.0) or 0.0)
    layers = int(leg.get("layers", 0) or 0)
    if qty <= 0.0 or avg <= 0.0 or layers <= 0:
        return None
    mid_layer = int(tp_cfg.get("tp_mid_layer", 3))
    if layers < mid_layer:
        pct = float(tp_cfg.get("tp_light_maker_pct", 0.008))
    elif layers == mid_layer:
        pct = float(tp_cfg.get("tp_mid_pct", 0.0055))
    else:
        pct = float(tp_cfg.get("tp_heavy_extra_pct", 0.0008)) + 0.0004
    return avg * (1.0 + pct) if side == "LONG" else avg * (1.0 - pct)


def load_latest_bot_state(root: Path) -> dict[str, Any]:
    """Load the most recently updated state file (`live_state.json` or `paper_state.json`)."""
    candidates = [root / "live_state.json", root / "paper_state.json"]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        return {
            "connected": False,
            "mode": "offline",
            "positions": {},
            "trades": [],
        }

    latest_path = max(existing, key=lambda p: p.stat().st_mtime)
    try:
        raw = json.loads(latest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "connected": False,
            "mode": "error",
            "error": str(exc),
            "positions": {},
            "trades": [],
        }

    mark_prices: dict[str, float] = {
        k: float(v) for k, v in (raw.get("mark_prices") or {}).items()
    }
    tp_cfg = raw.get("tp_config") or {}
    positions_out: dict[str, Any] = {}
    total_u_pnl = 0.0

    for sym, pos in (raw.get("positions") or {}).items():
        px = mark_prices.get(sym, 0.0)
        sym_entry: dict[str, Any] = {}
        for leg_key, side in (("long_leg", "LONG"), ("short_leg", "SHORT")):
            leg = dict(pos.get(leg_key) or {})
            qty = float(leg.get("qty", 0.0) or 0.0)
            avg = float(leg.get("avg_price", 0.0) or 0.0)
            u_pnl = 0.0
            if qty > 0.0 and avg > 0.0 and px > 0.0:
                u_pnl = (px - avg) * qty if side == "LONG" else (avg - px) * qty
            total_u_pnl += u_pnl
            leg["unrealized_pnl"] = round(u_pnl, 4)
            leg["tp_price"] = _compute_tp_price(leg, side, tp_cfg)
            sym_entry[leg_key] = leg
        positions_out[sym] = sym_entry

    cash = float(raw.get("cash", 0.0) or 0.0)
    total_equity = float(raw.get("total_equity", cash + total_u_pnl) or 0.0)
    mode = raw.get("mode") or ("paper" if latest_path.name == "paper_state.json" else "live")

    ai_desk = raw.get("ai_desk")
    if ai_desk is None:
        report_file = root / "logs" / "ai_cost_report.json"
        if report_file.exists():
            try:
                rep = json.loads(report_file.read_text(encoding="utf-8"))
                ai_desk = {"cost": rep, "recent_tickets": rep.get("recent_tickets", [])}
            except Exception:
                ai_desk = None

    return {
        "connected": True,
        "source_file": latest_path.name,
        "mode": mode,
        "updated_at_ms": int(raw.get("updated_at_ms") or int(latest_path.stat().st_mtime * 1000)),
        "cash": round(cash, 2),
        "total_equity": round(total_equity, 2),
        "unrealized_pnl": round(total_u_pnl, 2),
        "vault_swept_total": round(float(raw.get("vault_swept_total", 0.0) or 0.0), 2),
        "sweep_count": int(raw.get("sweep_count", 0) or 0),
        "blowup_count": int(raw.get("blowup_count", 0) or 0),
        "mark_prices": mark_prices,
        "positions": positions_out,
        "trades": list(raw.get("trades") or [])[-40:],
        "ai_desk": ai_desk,
    }


def make_handler(root: Path, html_path: Path) -> type[BaseHTTPRequestHandler]:
    class ChartHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/api/state"):
                payload = json.dumps(load_latest_bot_state(root), separators=(",", ":")).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path in ("/", "/index.html", "/diagonal_trendline_chart.html"):
                if not html_path.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "Chart HTML not found")
                    return
                body = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    return ChartHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Local chart server for Moneymaker")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", type=str, default=".")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    html_path = root / "web" / "diagonal_trendline_chart.html"

    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(root, html_path))
    except OSError:
        print(f"Chart server already listening on http://{args.host}:{args.port}")
        return 0

    print(f"Moneymaker Chart Server running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
