"""Lightweight local HTTP server for the real-time diagonal trendline chart + live bot state."""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import logging
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
from dotenv import load_dotenv

from src.ai.reflector import ReflectAgent, load_reflection
from src.backtest.optimizer import AlphaOptimizer
from src.models import AppConfig

load_dotenv()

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
    """Load the most recently updated state file (`live_state.json`, `paper_state.json`, or AI regime state)."""
    candidates = [
        root / "live_state.json",
        root / "paper_state.json",
        root / "logs" / "ai_regime_paper_state.json",
        root / "logs" / "ai_regime_safe_paper_state.json",
        root / "logs" / "ross_1h_state.json",
        root / "logs" / "ross_scanner_state.json",
    ]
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

    if raw.get("mode") == "ai_regime_hybrid_paper":
        last_prices = {k: float(v) for k, v in (raw.get("last_prices") or {}).items()}
        pos_out: dict[str, Any] = {}
        for sym, qty_raw in (raw.get("positions_qty") or {}).items():
            q = float(qty_raw or 0.0)
            px = last_prices.get(sym, 0.0)
            if abs(q) <= 0:
                continue
            side = "LONG" if q > 0 else "SHORT"
            leg_dict = {
                "side": side,
                "qty": abs(q),
                "avg_price": px,
                "layers": 1,
                "unrealized_pnl": 0.0,
                "tp_price": None,
            }
            pos_out[sym] = {
                "long_leg": leg_dict if q > 0 else {"side": "LONG", "qty": 0.0, "avg_price": 0.0, "layers": 0, "unrealized_pnl": 0.0},
                "short_leg": leg_dict if q < 0 else {"side": "SHORT", "qty": 0.0, "avg_price": 0.0, "layers": 0, "unrealized_pnl": 0.0},
            }
        eq = float(raw.get("equity", raw.get("initial_capital", 10000.0)) or 0.0)
        return {
            "connected": True,
            "source_file": latest_path.name,
            "mode": "ai_regime_hybrid_paper",
            "updated_at_ms": int((raw.get("last_decision") or {}).get("timestamp_ms") or int(latest_path.stat().st_mtime * 1000)),
            "cash": round(eq, 2),
            "total_equity": round(eq, 2),
            "unrealized_pnl": 0.0,
            "vault_swept_total": 0.0,
            "sweep_count": int(raw.get("rebalance_count", 0) or 0),
            "blowup_count": 0,
            "mark_prices": last_prices,
            "positions": pos_out,
            "open_orders": [],
            "trades": [],
            "ai_desk": None,
            "last_decision": raw.get("last_decision"),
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

    reset_at_ms = 0
    reset_marker = root / "logs" / "history_reset.json"
    if reset_marker.exists():
        try:
            reset_at_ms = int(json.loads(reset_marker.read_text(encoding="utf-8")).get("reset_at_ms") or 0)
        except Exception:
            reset_at_ms = 0

    filtered_trades = [
        t for t in (raw.get("trades") or [])
        if not (reset_at_ms > 0 and isinstance(t, dict) and int(t.get("timestamp_ms") or 0) < reset_at_ms)
    ]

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
        "open_orders": list(raw.get("open_orders") or []),
        "trades": filtered_trades[-40:],
        "ai_desk": ai_desk,
    }


def _build_local_quant_answer(prompt: str, context: dict[str, Any]) -> str:
    sym = str(context.get("symbol") or "UNKNOWN")
    tf = str(context.get("tf") or "1h")
    price = context.get("price")
    struct = context.get("structure") or {}
    ind = context.get("indicators") or {}
    bot = context.get("bot_position") or {}

    lines: list[str] = [f"[{sym} · {tf} 실시간 차트 스냅샷 기반 분석]"]
    if price is not None:
        lines.append(f"• 현재가: {price}")
    box_pct = struct.get("box_pos_pct")
    sup = struct.get("support")
    res = struct.get("resistance")
    if sup is not None or res is not None or box_pct is not None:
        lines.append(
            f"• 구조: 지지 빗각 {sup if sup is not None else '-'} / 저항 빗각 {res if res is not None else '-'} / 박스권 위치 {box_pct if box_pct is not None else '-'}%"
        )

    ind_parts: list[str] = []
    for k in ("rsi14", "supertrend", "ema20", "ema50", "ema200", "macd", "sqz_mom", "wavetrend", "adx14"):
        if ind.get(k) is not None:
            ind_parts.append(f"{k}={ind[k]}")
    if ind_parts:
        lines.append("• 활성 지표: " + ", ".join(ind_parts))

    if bot:
        long_leg = bot.get("long_leg") or {}
        short_leg = bot.get("short_leg") or {}
        if (long_leg.get("layers") or 0) > 0 or (short_leg.get("layers") or 0) > 0:
            lines.append(
                f"• 봇 포지션: LONG {long_leg.get('layers', 0)}단(평단 {long_leg.get('avg_price', '-')}, TP {long_leg.get('tp_price', '-')}) | "
                f"SHORT {short_leg.get('layers', 0)}단(평단 {short_leg.get('avg_price', '-')}, TP {short_leg.get('tp_price', '-')})"
            )

    if box_pct is not None:
        try:
            bp = float(box_pct)
            if bp >= 75:
                lines.append("• 전략 코멘트: 박스 상단(>=75%) 구간으로 신규 롱 추격 매수는 불리하며 저항 돌파 확인 또는 숏/익절 대응이 유리합니다.")
            elif bp <= 25:
                lines.append("• 전략 코멘트: 박스 하단(<=25%) 구간으로 지지 빗각 반등 확인 시 분할 롱 접근 및 숏 추격 자제 구간입니다.")
            else:
                lines.append("• 전략 코멘트: 박스 중단 중립 구간으로 추세선/모멘텀(RSI·슈퍼트렌드·스퀴즈) 방향 확인 후 진입을 권장합니다.")
        except (TypeError, ValueError):
            pass

    lines.append(f"• 사용자 요청: \"{prompt}\"")
    lines.append("※ 참고: 외부 LLM API 키(GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY)가 설정되지 않아 로컬 정량 AI 엔진이 응답했습니다.")
    return "\n".join(lines)


def ask_chart_ai(prompt: str, context: dict[str, Any], reflection_text: str = "") -> dict[str, Any]:
    """Send user prompt + current chart snapshot + reflection feedback to configured LLM or local fallback."""
    sys_msg = (
        "You are an expert quantitative trading assistant embedded in a TradingView-style Superchart. "
        "Analyze the user's question together with the exact live chart state JSON provided. "
        "If recent Reflect-agent trade critique is provided, adapt your risk advice accordingly. "
        "Respond concisely in Korean with actionable levels, risk notes, and clear bullet points."
    )
    ref_block = f"\n\n[최근 매매 복기(Reflect) 피드백]\n{reflection_text}" if reflection_text else ""
    user_msg = (
        f"[사용자 질문]\n{prompt}{ref_block}\n\n"
        f"[현재 차트 실시간 값 (JSON)]\n{json.dumps(context, ensure_ascii=False, indent=2)}"
    )

    def _is_real_api_key(val: str) -> bool:
        v = val.strip()
        if not v or len(v) < 12:
            return False
        low = v.lower()
        return not (
            low.startswith("your_")
            or "your_" in low
            or "placeholder" in low
            or "changeme" in low
            or "example" in low
        )

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if _is_real_api_key(gemini_key):
        gem_headers = {"x-goog-api-key": gemini_key}
        # Latest Dec 2026 Google AI Studio models (fast + free-tier capable)
        # Tuple: (model_id, thinking_level)
        candidate_specs: list[tuple[str, str | None]] = [
            ("gemini-3.5-flash-lite", "MINIMAL"),
            ("gemini-4-hydrogen", "LOW"),
            ("gemini-3.6-flash", "LOW"),
            ("gemini-flash-lite-latest", None),
            ("gemini-3.8-flash", "LOW"),
        ]
        candidate_models = [m for m, _ in candidate_specs]

        def _make_gem_payload(thinking_level: str | None) -> dict[str, Any]:
            gen_cfg: dict[str, Any] = {"temperature": 0.3, "maxOutputTokens": 900}
            if thinking_level:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
            return {
                "systemInstruction": {"parts": [{"text": sys_msg}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generationConfig": gen_cfg,
            }

        # Auto-discover available generateContent models if needed
        def _discover_studio_model() -> str | None:
            try:
                mr = httpx.get(
                    "https://generativelanguage.googleapis.com/v1beta/models",
                    headers=gem_headers,
                    timeout=6.0,
                )
                if mr.status_code == 200:
                    models = mr.json().get("models") or []
                    flash_picks = []
                    other_picks = []
                    for m in models:
                        name = str(m.get("name") or "").replace("models/", "")
                        methods = m.get("supportedGenerationMethods") or []
                        if "generateContent" not in methods:
                            continue
                        low = name.lower()
                        if any(bad in low for bad in ("tts", "image", "embedding", "aqa", "robotics")):
                            continue
                        if "flash" in low or "hydrogen" in low:
                            flash_picks.append(name)
                        else:
                            other_picks.append(name)
                    for pick in flash_picks + other_picks:
                        if pick not in candidate_models:
                            return pick
            except Exception:
                pass
            return None

        for label, t_level in candidate_specs:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{label}:generateContent"
            try:
                resp = httpx.post(url, headers=gem_headers, json=_make_gem_payload(t_level), timeout=20.0)
                resp.raise_for_status()
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                return {"ok": True, "provider": label, "answer": text}
            except httpx.HTTPStatusError as exc:
                detail = exc.response.text[:300].replace("\n", " ")
                logger.warning("Gemini (%s) chart AI HTTP %s: %s", label, exc.response.status_code, detail)
            except Exception as exc:
                logger.warning("Gemini (%s) chart AI failed, trying next: %s", label, exc)

        discovered = _discover_studio_model()
        if discovered:
            try:
                d_url = f"https://generativelanguage.googleapis.com/v1beta/models/{discovered}:generateContent"
                resp = httpx.post(d_url, headers=gem_headers, json=_make_gem_payload(None), timeout=20.0)
                resp.raise_for_status()
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                return {"ok": True, "provider": discovered, "answer": text}
            except Exception as exc:
                logger.warning("Gemini discovered (%s) failed: %s", discovered, exc)

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if _is_real_api_key(openai_key):
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {openai_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 900,
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            return {"ok": True, "provider": "openai-gpt-4o-mini", "answer": text}
        except Exception as exc:
            logger.warning("OpenAI chart AI failed, falling back: %s", exc)

    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if _is_real_api_key(anthropic_key):
        try:
            resp = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": anthropic_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": "claude-3-5-haiku-latest",
                    "max_tokens": 900,
                    "system": sys_msg,
                    "messages": [{"role": "user", "content": user_msg}],
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["content"][0]["text"].strip()
            return {"ok": True, "provider": "claude-3-5-haiku", "answer": text}
        except Exception as exc:
            logger.warning("Anthropic chart AI failed, falling back: %s", exc)

    return {
        "ok": True,
        "provider": "local-quant",
        "answer": _build_local_quant_answer(prompt, context),
    }


def load_chart_drawings(root: Path) -> dict[str, Any]:
    path = root / "logs" / "chart_drawings.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_chart_drawings(root: Path, drawings: dict[str, Any]) -> None:
    path = root / "logs" / "chart_drawings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(drawings, ensure_ascii=False, indent=2), encoding="utf-8")


def load_recent_logs(root: Path, limit: int = 120) -> dict[str, Any]:
    """Return recent desk_ledger entries and text log lines for chart & mobile monitoring."""
    logs_dir = root / "logs"
    desk_ledger: list[dict[str, Any]] = []
    ledger_path = logs_dir / "desk_ledger.jsonl"
    if ledger_path.exists():
        try:
            lines = [ln.strip() for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for ln in lines[-limit:]:
                try:
                    desk_ledger.append(json.loads(ln))
                except Exception:
                    continue
        except Exception:
            pass

    log_lines: list[str] = []
    if logs_dir.exists():
        log_files = sorted(logs_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        for lf in log_files[:2]:
            try:
                lines = [ln for ln in lf.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                log_lines.extend(lines[-limit:])
            except Exception:
                continue

    return {"ok": True, "desk_ledger": desk_ledger[-limit:], "log_lines": log_lines[-limit:]}


def load_daily_pnl(root: Path) -> dict[str, Any]:
    """Aggregate daily realized PnL, return %, win rate, and recent detailed trades."""
    from datetime import datetime

    state = load_latest_bot_state(root)
    all_trades: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    reset_at_ms = 0
    reset_marker = root / "logs" / "history_reset.json"
    if reset_marker.exists():
        try:
            reset_at_ms = int(json.loads(reset_marker.read_text(encoding="utf-8")).get("reset_at_ms") or 0)
        except Exception:
            reset_at_ms = 0

    def _add_trade(rec: dict[str, Any]) -> None:
        ts_ms = int(rec.get("timestamp_ms") or 0)
        if reset_at_ms > 0 and ts_ms < reset_at_ms:
            return
        key = (
            ts_ms,
            str(rec.get("symbol", "")),
            str(rec.get("side", "")),
            str(rec.get("action", "")),
            round(float(rec.get("price") or 0.0), 6),
            round(float(rec.get("qty") or 0.0), 6),
        )
        if key in seen_keys:
            return
        seen_keys.add(key)
        all_trades.append(rec)

    hist_path = root / "live_trades_history.jsonl"
    if hist_path.exists():
        try:
            for ln in hist_path.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    _add_trade(json.loads(ln))
                except Exception:
                    continue
        except Exception:
            pass

    for state_name in ("live_state.json", "paper_state.json"):
        sp = root / state_name
        if not sp.exists():
            continue
        try:
            raw = json.loads(sp.read_text(encoding="utf-8"))
            for t in raw.get("trades") or []:
                if isinstance(t, dict):
                    _add_trade(t)
        except Exception:
            continue

    all_trades.sort(key=lambda r: int(r.get("timestamp_ms") or 0))

    closing_actions = {"CLOSE_TP", "TIME_EXIT", "CIRCUIT_BREAKER", "PARTIAL_UNWIND", "CLOSE"}
    total_equity = float(state.get("total_equity") or 0.0)
    unrealized_pnl = float(state.get("unrealized_pnl") or 0.0)

    daily_map: dict[str, dict[str, Any]] = {}
    total_realized = 0.0
    total_fees = 0.0
    total_closes = 0
    total_wins = 0
    gross_profit = 0.0
    gross_loss = 0.0
    win_pnls: list[float] = []
    loss_pnls: list[float] = []
    sym_stats: dict[str, dict[str, Any]] = {}

    for t in all_trades:
        ts_ms = int(t.get("timestamp_ms") or 0)
        if ts_ms <= 0:
            continue
        dt_str = datetime.fromtimestamp(ts_ms / 1000.0).strftime("%Y-%m-%d")
        bucket = daily_map.setdefault(
            dt_str,
            {
                "date": dt_str,
                "realized_pnl": 0.0,
                "fees": 0.0,
                "trades": 0,
                "closes": 0,
                "wins": 0,
            },
        )
        pnl = float(t.get("realized_pnl") or 0.0)
        fee = float(t.get("fee") or 0.0)
        action = str(t.get("action") or "").upper()
        sym = str(t.get("symbol") or "UNKNOWN").upper()
        bucket["trades"] += 1
        bucket["fees"] += fee
        total_fees += fee
        is_close = action in closing_actions or abs(pnl) > 1e-12
        if is_close:
            bucket["closes"] += 1
            bucket["realized_pnl"] += pnl
            total_closes += 1
            total_realized += pnl
            sb = sym_stats.setdefault(sym, {"symbol": sym, "closes": 0, "wins": 0, "realized_pnl": 0.0})
            sb["closes"] += 1
            sb["realized_pnl"] += pnl
            if pnl > 0.0:
                bucket["wins"] += 1
                total_wins += 1
                sb["wins"] += 1
                gross_profit += pnl
                win_pnls.append(pnl)
            elif pnl < 0.0:
                gross_loss += abs(pnl)
                loss_pnls.append(abs(pnl))

    # Estimate base equity prior to realized PnL for percentage calculation
    base_equity = max(100.0, total_equity - total_realized) if total_equity > 0.0 else 1000.0
    running_equity = base_equity
    running_cum_pnl = 0.0
    daily_rows: list[dict[str, Any]] = []
    for dt_str in sorted(daily_map.keys()):
        b = daily_map[dt_str]
        day_pnl = b["realized_pnl"]
        ret_pct = (day_pnl / running_equity * 100.0) if running_equity > 0.0 else 0.0
        running_equity = max(100.0, running_equity + day_pnl)
        running_cum_pnl += day_pnl
        wr = (b["wins"] / b["closes"] * 100.0) if b["closes"] > 0 else 0.0
        daily_rows.append(
            {
                "date": dt_str,
                "realized_pnl": round(day_pnl, 4),
                "return_pct": round(ret_pct, 2),
                "fees": round(b["fees"], 4),
                "trades": b["trades"],
                "closes": b["closes"],
                "wins": b["wins"],
                "win_rate_pct": round(wr, 1),
                "cum_pnl": round(running_cum_pnl, 4),
            }
        )

    today_str = datetime.now().strftime("%Y-%m-%d")
    today_row = next((r for r in daily_rows if r["date"] == today_str), None)
    today_pnl = today_row["realized_pnl"] if today_row else 0.0
    today_ret = today_row["return_pct"] if today_row else 0.0
    today_closes = today_row["closes"] if today_row else 0
    today_wr = today_row["win_rate_pct"] if today_row else 0.0

    total_ret_pct = (total_realized / base_equity * 100.0) if base_equity > 0.0 else 0.0
    total_wr = (total_wins / total_closes * 100.0) if total_closes > 0 else 0.0

    avg_win = (sum(win_pnls) / len(win_pnls)) if win_pnls else 0.0
    avg_loss = (sum(loss_pnls) / len(loss_pnls)) if loss_pnls else 0.0
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0.0 else (99.9 if gross_profit > 0.0 else 0.0)
    payoff_ratio = round(avg_win / avg_loss, 2) if avg_loss > 0.0 else (99.9 if avg_win > 0.0 else 0.0)
    by_symbol_list = []
    for sb in sym_stats.values():
        c = sb["closes"]
        by_symbol_list.append(
            {
                "symbol": sb["symbol"],
                "closes": c,
                "wins": sb["wins"],
                "win_rate_pct": round((sb["wins"] / c * 100.0) if c > 0 else 0.0, 1),
                "realized_pnl": round(sb["realized_pnl"], 2),
            }
        )
    by_symbol_list.sort(key=lambda x: abs(x["realized_pnl"]), reverse=True)

    open_positions: list[dict[str, Any]] = []
    mark_prices_map = state.get("mark_prices") or {}
    for sym, pos_dict in (state.get("positions") or {}).items():
        mpx = float(mark_prices_map.get(sym) or 0.0)
        for leg_key, side_label in (("long_leg", "LONG"), ("short_leg", "SHORT")):
            leg = pos_dict.get(leg_key) or {}
            qty = float(leg.get("qty") or 0.0)
            avg = float(leg.get("avg_price") or 0.0)
            if qty <= 0.0:
                continue
            upnl = float(leg.get("unrealized_pnl") or 0.0)
            notional = qty * avg
            pnl_pct = ((mpx - avg) / avg * 100.0) if (avg > 0 and mpx > 0 and side_label == "LONG") else (((avg - mpx) / avg * 100.0) if (avg > 0 and mpx > 0) else 0.0)
            open_positions.append(
                {
                    "symbol": sym,
                    "side": side_label,
                    "layers": int(leg.get("layers") or 1),
                    "qty": qty,
                    "avg_price": avg,
                    "mark_price": mpx,
                    "tp_price": leg.get("tp_price"),
                    "notional": round(notional, 2),
                    "unrealized_pnl": round(upnl, 4),
                    "pnl_pct": round(pnl_pct, 2),
                }
            )

    return {
        "ok": True,
        "summary": {
            "today_date": today_str,
            "today_pnl": round(today_pnl, 4),
            "today_return_pct": round(today_ret, 2),
            "today_closes": today_closes,
            "today_win_rate_pct": round(today_wr, 1),
            "total_realized_pnl": round(total_realized, 4),
            "total_return_pct": round(total_ret_pct, 2),
            "total_fees": round(total_fees, 4),
            "total_closes": total_closes,
            "total_win_rate_pct": round(total_wr, 1),
            "total_equity": round(total_equity, 2),
            "unrealized_pnl": round(unrealized_pnl, 4),
        },
        "analytics": {
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(gross_loss, 2),
            "profit_factor": profit_factor,
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "payoff_ratio": payoff_ratio,
            "by_symbol": by_symbol_list[:8],
        },
        "open_positions": open_positions,
        "open_orders": list(state.get("open_orders") or []),
        "daily": list(reversed(daily_rows[-30:])),
        "recent_trades": list(reversed(all_trades[-80:])),
        "file_paths": {
            "trades_history": str((root / "live_trades_history.jsonl").resolve()),
            "live_state": str((root / "live_state.json").resolve()),
            "paper_state": str((root / "paper_state.json").resolve()),
            "bot_log": str((root / "logs" / "bot.log").resolve()),
            "desk_ledger": str((root / "logs" / "desk_ledger.jsonl").resolve()),
        },
    }


def fetch_market_microstructure(symbol: str) -> dict[str, Any]:
    """Fetch Bybit linear perpetual funding rate, open interest, and 24h stats."""
    import httpx

    sym = (symbol or "BTCUSDT").strip().upper() or "BTCUSDT"
    with httpx.Client(base_url="https://api.bybit.com", timeout=6.0) as client:
        tk_resp = client.get("/v5/market/tickers", params={"category": "linear", "symbol": sym})
        tk_resp.raise_for_status()
        tk_data = tk_resp.json()
        tk_list = ((tk_data.get("result") or {}).get("list") or [])
        tk = tk_list[0] if tk_list else {}

        oi_resp = client.get(
            "/v5/market/open-interest",
            params={"category": "linear", "symbol": sym, "intervalTime": "1h", "limit": 2},
        )
        oi_change_1h_pct = 0.0
        if oi_resp.status_code == 200:
            oi_list = ((oi_resp.json().get("result") or {}).get("list") or [])
            if len(oi_list) >= 2:
                oi_now = float(oi_list[0].get("openInterest") or 0.0)
                oi_prev = float(oi_list[1].get("openInterest") or 0.0)
                if oi_prev > 0:
                    oi_change_1h_pct = ((oi_now - oi_prev) / oi_prev) * 100.0

    last_px = float(tk.get("lastPrice") or 0.0)
    funding_rate = float(tk.get("fundingRate") or 0.0)
    funding_pct = funding_rate * 100.0
    next_funding_ms = int(tk.get("nextFundingTime") or 0)
    oi_qty = float(tk.get("openInterest") or 0.0)
    oi_value = float(tk.get("openInterestValue") or (oi_qty * last_px))
    turnover_24h = float(tk.get("turnover24h") or 0.0)
    price_24h_pcnt = float(tk.get("price24hPcnt") or 0.0) * 100.0

    if funding_rate >= 0.0003:
        overheat = "LONG_CROWDED"
        tip = "펀딩비가 높습니다(+0.03%↑). 롱 쏠림이 심해 급락 스퀴즈(롱 청산)를 조심하세요."
    elif funding_rate <= -0.0003:
        overheat = "SHORT_CROWDED"
        tip = "펀딩비가 음수로 과열되었습니다(-0.03%↓). 숏 쏠림이 심해 급등 숏 스퀴즈를 조심하세요."
    else:
        overheat = "NORMAL"
        tip = "펀딩비가 중립 구간입니다. 한쪽 쏠림 없이 정상적인 수급 상태입니다."

    return {
        "ok": True,
        "symbol": sym,
        "last_price": last_px,
        "funding_rate": funding_rate,
        "funding_pct": round(funding_pct, 4),
        "next_funding_time_ms": next_funding_ms,
        "open_interest": oi_qty,
        "open_interest_value": round(oi_value, 2),
        "oi_change_1h_pct": round(oi_change_1h_pct, 2),
        "turnover_24h": round(turnover_24h, 2),
        "price_24h_pcnt": round(price_24h_pcnt, 2),
        "overheat": overheat,
        "tip": tip,
    }


def classify_oi_flow(price_chg_pct: float, oi_chg_pct: float) -> tuple[str, str, str]:
    """Classify futures positioning from Price% vs Open Interest% change."""
    if price_chg_pct >= 0.12 and oi_chg_pct >= 0.15:
        return (
            "NEW_LONG",
            "🟢 신규 롱 유입",
            "가격↑ + OI↑ : 새 매수 자금이 유입되며 오르는 건강한 상승세",
        )
    if price_chg_pct >= 0.12 and oi_chg_pct <= -0.15:
        return (
            "SHORT_LIQ",
            "🟡 숏 청산(숏커버)",
            "가격↑ + OI↓ : 기존 숏이 손절·강제청산되며 반등 (추세 힘 약할 수 있음)",
        )
    if price_chg_pct <= -0.12 and oi_chg_pct >= 0.15:
        return (
            "NEW_SHORT",
            "🔴 신규 숏 유입",
            "가격↓ + OI↑ : 새 공매도 자금이 들어오며 누르는 하락 압력",
        )
    if price_chg_pct <= -0.12 and oi_chg_pct <= -0.15:
        return (
            "LONG_LIQ",
            "🟠 롱 청산(투매)",
            "가격↓ + OI↓ : 기존 롱이 강제청산·손절되며 빠지는 구간 (투매 후 반등 체크)",
        )
    return (
        "NEUTRAL",
        "⚪ 횡보 · 관망",
        "가격·OI 변화가 작아 뚜렷한 수급 쏠림이 없습니다",
    )


_OI_FLOW_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


def fetch_oi_flow_table(symbols: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Fetch 15m/1H Price vs OI flow & Long/Short account ratio for major linear symbols."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    import httpx
    from src.analysis.topdown import TOPDOWN_SCAN_UNIVERSE

    now_s = time.time()
    if symbols is None and _OI_FLOW_CACHE["data"] is not None and (now_s - float(_OI_FLOW_CACHE["ts"] or 0.0)) < 60.0:
        return dict(_OI_FLOW_CACHE["data"])

    target_syms = tuple(symbols or TOPDOWN_SCAN_UNIVERSE)
    ticker_map: dict[str, dict[str, Any]] = {}
    with httpx.Client(base_url="https://api.bybit.com", timeout=7.0) as client:
        try:
            tk_resp = client.get("/v5/market/tickers", params={"category": "linear"})
            if tk_resp.status_code == 200:
                for row in ((tk_resp.json().get("result") or {}).get("list") or []):
                    s = str(row.get("symbol") or "").upper()
                    if s in target_syms:
                        ticker_map[s] = row
        except Exception:
            pass

    def _one(sym: str) -> dict[str, Any]:
        tk = ticker_map.get(sym, {})
        last_px = float(tk.get("lastPrice") or 0.0)
        funding_pct = float(tk.get("fundingRate") or 0.0) * 100.0
        oi_val = float(tk.get("openInterestValue") or 0.0)
        px_15m_chg = 0.0
        px_1h_chg = 0.0
        oi_15m_chg = 0.0
        oi_1h_chg = 0.0
        long_ratio_pct: float | None = None
        short_ratio_pct: float | None = None

        with httpx.Client(base_url="https://api.bybit.com", timeout=6.0) as c:
            try:
                kl_resp = c.get(
                    "/v5/market/kline",
                    params={"category": "linear", "symbol": sym, "interval": "15", "limit": 5},
                )
                if kl_resp.status_code == 200:
                    klist = ((kl_resp.json().get("result") or {}).get("list") or [])
                    if len(klist) >= 2:
                        c_now = float(klist[0][4])
                        c_15m = float(klist[1][4])
                        c_1h = float(klist[-1][4])
                        if last_px <= 0.0:
                            last_px = c_now
                        if c_15m > 0.0:
                            px_15m_chg = (c_now - c_15m) / c_15m * 100.0
                        if c_1h > 0.0:
                            px_1h_chg = (c_now - c_1h) / c_1h * 100.0
            except Exception:
                pass

            try:
                oi_resp = c.get(
                    "/v5/market/open-interest",
                    params={"category": "linear", "symbol": sym, "intervalTime": "15min", "limit": 5},
                )
                if oi_resp.status_code == 200:
                    olist = ((oi_resp.json().get("result") or {}).get("list") or [])
                    if len(olist) >= 2:
                        o_now = float(olist[0].get("openInterest") or 0.0)
                        o_15m = float(olist[1].get("openInterest") or 0.0)
                        o_1h = float(olist[-1].get("openInterest") or 0.0)
                        if o_15m > 0.0:
                            oi_15m_chg = (o_now - o_15m) / o_15m * 100.0
                        if o_1h > 0.0:
                            oi_1h_chg = (o_now - o_1h) / o_1h * 100.0
                        if oi_val <= 0.0 and last_px > 0.0:
                            oi_val = o_now * last_px
            except Exception:
                pass

            try:
                ar_resp = c.get(
                    "/v5/market/account-ratio",
                    params={"category": "linear", "symbol": sym, "period": "1h", "limit": 1},
                )
                if ar_resp.status_code == 200:
                    alist = ((ar_resp.json().get("result") or {}).get("list") or [])
                    if alist:
                        long_ratio_pct = round(float(alist[0].get("buyRatio") or 0.0) * 100.0, 1)
                        short_ratio_pct = round(float(alist[0].get("sellRatio") or 0.0) * 100.0, 1)
            except Exception:
                pass

        code_1h, label_1h, desc_1h = classify_oi_flow(px_1h_chg, oi_1h_chg)
        code_15m, label_15m, _ = classify_oi_flow(px_15m_chg, oi_15m_chg)
        return {
            "symbol": sym,
            "last_price": last_px,
            "funding_pct": round(funding_pct, 4),
            "open_interest_value": round(oi_val, 2),
            "px_chg_15m_pct": round(px_15m_chg, 2),
            "oi_chg_15m_pct": round(oi_15m_chg, 2),
            "px_chg_1h_pct": round(px_1h_chg, 2),
            "oi_chg_1h_pct": round(oi_1h_chg, 2),
            "long_ratio_pct": long_ratio_pct,
            "short_ratio_pct": short_ratio_pct,
            "flow_code": code_1h,
            "flow_label": label_1h,
            "flow_desc": desc_1h,
            "flow_15m_code": code_15m,
            "flow_15m_label": label_15m,
        }

    with ThreadPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(_one, target_syms))
    out = {"ok": True, "rows": rows}
    if symbols is None:
        _OI_FLOW_CACHE["ts"] = now_s
        _OI_FLOW_CACHE["data"] = out
    return dict(out)


def close_bot_position(root: Path, bot_controller: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Manually close one open position leg or panic-close all open positions."""
    import asyncio
    from src.execution.bot_controller import STRATEGY_PRESETS
    from src.execution.bybit_broker import BybitLiveBroker
    from src.models import AppConfig, OrderAction, OrderIntent, Side, utc_now_ms

    close_all = bool(payload.get("all", False))
    stop_bot = bool(payload.get("stop_bot", close_all))
    target_sym = str(payload.get("symbol") or "").strip().upper()
    target_side = str(payload.get("side") or "").strip().upper()

    stopped_bot = False
    if stop_bot and bot_controller is not None:
        bot_controller.stop_bot()
        stopped_bot = True

    state = load_latest_bot_state(root)
    if not state.get("connected"):
        return {"ok": False, "error": "열려 있는 봇 상태 파일이 없습니다.", "stopped_bot": stopped_bot}

    positions = state.get("positions") or {}
    targets: list[tuple[str, str, float, float]] = []
    mark_prices = state.get("mark_prices") or {}
    for sym, pos_dict in positions.items():
        if not close_all and sym != target_sym:
            continue
        mpx = float(mark_prices.get(sym) or 0.0)
        for leg_key, s_label in (("long_leg", "LONG"), ("short_leg", "SHORT")):
            if not close_all and s_label != target_side:
                continue
            leg = pos_dict.get(leg_key) or {}
            qty = float(leg.get("qty") or 0.0)
            avg = float(leg.get("avg_price") or 0.0)
            if qty > 0.0:
                targets.append((sym, s_label, qty, mpx if mpx > 0 else avg))

    if not targets:
        return {"ok": True, "closed": [], "message": "청산할 열린 포지션이 없습니다.", "stopped_bot": stopped_bot}

    mode = str(state.get("mode") or "")
    source_file = str(state.get("source_file") or "")
    closed: list[dict[str, Any]] = []

    if mode.startswith("live") or source_file == "live_state.json":
        settings = bot_controller.get_settings() if bot_controller is not None else {}
        env_map = bot_controller._read_env() if bot_controller is not None else {}
        api_key = env_map.get("BYBIT_API_KEY") or os.environ.get("BYBIT_API_KEY", "")
        api_secret = env_map.get("BYBIT_API_SECRET") or os.environ.get("BYBIT_API_SECRET", "")
        if not api_key or not api_secret:
            raise ValueError("실거래/데모 청산을 위해 Bybit API Key/Secret 설정이 필요합니다.")
        network = str(settings.get("network") or ("mainnet" if mode == "live_mainnet" else ("testnet" if mode == "live_testnet" else "demo")))
        preset = str(settings.get("preset") or "sweep_aggressive")
        cfg_rel = (STRATEGY_PRESETS.get(preset) or {}).get("config") or DEFAULT_PRESET_PATH
        cfg = AppConfig.from_yaml(root / cfg_rel)
        base_url = "https://api-demo.bybit.com" if network == "demo" else None
        testnet = network == "testnet"

        async def _run_close() -> None:
            broker = BybitLiveBroker(cfg, api_key=api_key, api_secret=api_secret, testnet=testnet, base_url=base_url)
            try:
                for sym, s_label, qty, px in targets:
                    intent = OrderIntent(
                        symbol=sym,
                        side=Side.LONG if s_label == "LONG" else Side.SHORT,
                        action=OrderAction.CLOSE_TP,
                        qty=qty,
                        reason="MANUAL_UI_CLOSE",
                        is_maker=False,
                    )
                    await broker.place_order(intent, reduce_only=True)
                    closed.append({"symbol": sym, "side": s_label, "qty": qty, "price": px})
            finally:
                await broker.close()

        asyncio.run(_run_close())

        # Reflect closure immediately in live_state.json
        live_path = root / "live_state.json"
        if live_path.exists():
            try:
                raw = json.loads(live_path.read_text(encoding="utf-8"))
                for sym, s_label, _, _ in targets:
                    p = (raw.get("positions") or {}).get(sym)
                    if isinstance(p, dict):
                        lk = "long_leg" if s_label == "LONG" else "short_leg"
                        if isinstance(p.get(lk), dict):
                            p[lk]["qty"] = 0.0
                            p[lk]["layers"] = 0
                tmp = live_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
                os.replace(tmp, live_path)
            except Exception:
                pass
    else:
        # Paper / AI Regime paper state update
        candidates = [root / "paper_state.json", root / "logs" / "ai_regime_paper_state.json", root / "logs" / "ai_regime_safe_paper_state.json"]
        state_path = next((p for p in candidates if p.name == source_file and p.exists()), root / "paper_state.json")
        if state_path.exists():
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            now_ms = utc_now_ms()
            if raw.get("mode") == "ai_regime_hybrid_paper":
                pos_qty = raw.get("positions_qty") or {}
                eq = float(raw.get("equity") or 0.0)
                for sym, s_label, qty, px in targets:
                    pos_qty[sym] = 0.0
                    closed.append({"symbol": sym, "side": s_label, "qty": qty, "price": px})
                raw["positions_qty"] = pos_qty
                raw["equity"] = eq
            else:
                cash = float(raw.get("cash") or 0.0)
                trades = list(raw.get("trades") or [])
                for sym, s_label, qty, px in targets:
                    p = (raw.get("positions") or {}).get(sym)
                    if isinstance(p, dict):
                        lk = "long_leg" if s_label == "LONG" else "short_leg"
                        leg = p.get(lk)
                        if isinstance(leg, dict):
                            avg = float(leg.get("avg_price") or px)
                            rpnl = (px - avg) * qty if s_label == "LONG" else (avg - px) * qty
                            cash += rpnl
                            leg["qty"] = 0.0
                            leg["layers"] = 0
                            leg["unrealized_pnl"] = 0.0
                            trades.append({
                                "timestamp_ms": now_ms,
                                "symbol": sym,
                                "side": s_label,
                                "action": "MANUAL_CLOSE",
                                "layer": 1,
                                "qty": qty,
                                "price": px,
                                "realized_pnl": round(rpnl, 4),
                                "fee": 0.0,
                            })
                            closed.append({"symbol": sym, "side": s_label, "qty": qty, "price": px, "realized_pnl": round(rpnl, 4)})
                raw["cash"] = round(cash, 4)
                raw["total_equity"] = round(cash, 4)
                raw["trades"] = trades[-200:]
            tmp = state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            os.replace(tmp, state_path)

    return {"ok": True, "closed": closed, "stopped_bot": stopped_bot}


def test_bybit_connection(root: Path, bot_controller: Any, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Test Bybit API key against the selected network and return clear Korean diagnostics."""
    import asyncio
    from src.execution.bybit_broker import BybitBrokerError, BybitLiveBroker
    from src.models import AppConfig

    data = payload or {}
    settings = bot_controller.get_settings() if bot_controller is not None else {}
    env_map = bot_controller._read_env() if bot_controller is not None else {}
    network = str(data.get("network") or settings.get("network") or "demo").strip().lower()
    if network == "paper":
        return {"ok": True, "network": "paper", "message": "✅ 로컬 페이퍼 모드는 API 키 없이 바로 실행 가능합니다."}

    api_key = str(data.get("bybit_api_key") or "").strip() or env_map.get("BYBIT_API_KEY") or os.environ.get("BYBIT_API_KEY", "")
    api_secret = str(data.get("bybit_api_secret") or "").strip() or env_map.get("BYBIT_API_SECRET") or os.environ.get("BYBIT_API_SECRET", "")
    if not api_key or not api_secret:
        return {"ok": False, "network": network, "message": "❌ Bybit API Key와 Secret을 먼저 입력해 주세요."}

    base_url = "https://api-demo.bybit.com" if network == "demo" else None
    testnet = network == "testnet"
    cfg_path = root / DEFAULT_PRESET_PATH
    cfg = AppConfig.from_yaml(cfg_path) if cfg_path.exists() else AppConfig()

    async def _probe() -> dict[str, Any]:
        broker = BybitLiveBroker(cfg, api_key=api_key, api_secret=api_secret, testnet=testnet, base_url=base_url)
        try:
            res = await broker.get_wallet_balance()
            acct = ((res.get("list") or [{}])[0]) if isinstance(res.get("list"), list) else {}
            eq = float(acct.get("totalEquity") or 0.0)
            avail = float(acct.get("totalAvailableBalance") or 0.0)
            return {
                "ok": True,
                "network": network,
                "equity": round(eq, 2),
                "available": round(avail, 2),
                "message": f"✅ {network.upper()} 연결 성공! (총 자산 ${eq:,.2f} · 주문 가능 ${avail:,.2f})",
            }
        finally:
            await broker.close()

    try:
        return asyncio.run(_probe())
    except BybitBrokerError as exc:
        msg = str(exc)
        if "10003" in msg:
            hint = f"API 키가 유효하지 않습니다 (retCode=10003). 현재 선택한 '{network.upper()}' 네트워크와 발급받은 키 종류(Demo/Testnet/Mainnet)가 일치하는지 확인하세요."
        elif "10004" in msg:
            hint = "API Secret 서명 오류입니다 (retCode=10004). Secret 키에 공백이나 오타가 없는지 확인하세요."
        elif "10005" in msg:
            hint = "API 키 권한 부족입니다 (retCode=10005). Bybit에서 Unified Trading(계약·지갑 조회) 권한을 체크하세요."
        elif "10010" in msg:
            hint = "IP 주소 제한에 걸렸습니다 (retCode=10010). Bybit API 설정에서 현재 PC 공인 IP를 허용하거나 IP 제한을 해제하세요."
        else:
            hint = msg
        return {"ok": False, "network": network, "message": f"❌ {hint}", "raw_error": msg}
    except Exception as exc:
        return {"ok": False, "network": network, "message": f"❌ 연결 오류: {exc}"}


_MACRO_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


def fetch_macro_hud() -> dict[str, Any]:
    """Fetch Kimchi Premium, Fear & Greed Index, and upcoming USD High-Impact macro events (5m cache)."""
    import time
    from datetime import datetime, timezone, timedelta
    import httpx

    now_s = time.time()
    if _MACRO_CACHE["data"] is not None and (now_s - float(_MACRO_CACHE["ts"] or 0.0)) < 300.0:
        return dict(_MACRO_CACHE["data"])

    kimp_pct: float | None = None
    upbit_btc_krw: float | None = None
    usdkrw: float | None = None
    global_btc_usd: float | None = None
    fng_value: int | None = None
    fng_label = ""
    macro_events: list[dict[str, str]] = []

    with httpx.Client(timeout=5.0) as client:
        try:
            r_up = client.get("https://api.upbit.com/v1/ticker", params={"markets": "KRW-BTC,KRW-USDT"})
            if r_up.status_code == 200:
                for row in (r_up.json() or []):
                    if row.get("market") == "KRW-BTC":
                        upbit_btc_krw = float(row.get("trade_price") or 0.0)
                    elif row.get("market") == "KRW-USDT":
                        usdkrw = float(row.get("trade_price") or 0.0)
        except Exception:
            pass

        try:
            r_fx = client.get("https://open.er-api.com/v6/latest/USD")
            if r_fx.status_code == 200:
                krw_rate = float(((r_fx.json().get("rates") or {}).get("KRW")) or 0.0)
                if krw_rate > 0:
                    usdkrw = krw_rate
        except Exception:
            pass

        try:
            r_by = client.get("https://api.bybit.com/v5/market/tickers", params={"category": "linear", "symbol": "BTCUSDT"})
            if r_by.status_code == 200:
                lst = ((r_by.json().get("result") or {}).get("list") or [])
                if lst:
                    global_btc_usd = float(lst[0].get("lastPrice") or 0.0)
        except Exception:
            pass

        if upbit_btc_krw and usdkrw and global_btc_usd and global_btc_usd > 0:
            kimp_pct = round(((upbit_btc_krw / usdkrw) / global_btc_usd - 1.0) * 100.0, 2)

        try:
            r_fng = client.get("https://api.alternative.me/fng/", params={"limit": "1"})
            if r_fng.status_code == 200:
                d0 = ((r_fng.json().get("data") or [{}])[0])
                fng_value = int(d0.get("value") or 0)
                raw_cls = str(d0.get("value_classification") or "")
                cls_map = {
                    "Extreme Fear": "극단적 공포",
                    "Fear": "공포",
                    "Neutral": "중립",
                    "Greed": "탐욕",
                    "Extreme Greed": "극단적 탐욕",
                }
                fng_label = cls_map.get(raw_cls, raw_cls)
        except Exception:
            pass

        try:
            r_cal = client.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json")
            if r_cal.status_code == 200:
                kst = timezone(timedelta(hours=9))
                now_kst = datetime.now(kst)
                for ev in (r_cal.json() or []):
                    if str(ev.get("country") or "").upper() != "USD":
                        continue
                    if str(ev.get("impact") or "").lower() != "high":
                        continue
                    dt_str = str(ev.get("date") or "")
                    if not dt_str:
                        continue
                    try:
                        ev_dt = datetime.fromisoformat(dt_str).astimezone(kst)
                    except Exception:
                        continue
                    diff_h = (ev_dt - now_kst).total_seconds() / 3600.0
                    if -1.0 <= diff_h <= 24.0:
                        macro_events.append({
                            "title": str(ev.get("title") or "USD 주요 지표"),
                            "time_kst": ev_dt.strftime("%m/%d %H:%M"),
                            "forecast": str(ev.get("forecast") or ""),
                            "previous": str(ev.get("previous") or ""),
                        })
        except Exception:
            pass

    out = {
        "ok": True,
        "kimp_pct": kimp_pct,
        "usdkrw": round(usdkrw, 1) if usdkrw else None,
        "fng_value": fng_value,
        "fng_label": fng_label,
        "macro_events": macro_events[:3],
    }
    _MACRO_CACHE["ts"] = now_s
    _MACRO_CACHE["data"] = out
    return dict(out)


_WHALE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def fetch_whale_radar(symbol: str = "BTCUSDT") -> dict[str, Any]:
    """Fetch real-time Bybit linear whale trades and orderbook whale walls (15s cache)."""
    import time
    import httpx

    sym = (symbol or "BTCUSDT").strip().upper() or "BTCUSDT"
    now_s = time.time()
    cached = _WHALE_CACHE.get(sym)
    if cached is not None and (now_s - cached[0]) < 15.0:
        return dict(cached[1])

    min_notional = 50_000.0 if sym in ("BTCUSDT", "ETHUSDT") else 15_000.0
    whale_trades: list[dict[str, Any]] = []
    buy_vol = 0.0
    sell_vol = 0.0
    bid_walls: list[dict[str, Any]] = []
    ask_walls: list[dict[str, Any]] = []
    bid_total = 0.0
    ask_total = 0.0

    with httpx.Client(base_url="https://api.bybit.com", timeout=6.0) as client:
        try:
            tr_resp = client.get(
                "/v5/market/recent-trade",
                params={"category": "linear", "symbol": sym, "limit": 500},
            )
            if tr_resp.status_code == 200:
                for t in ((tr_resp.json().get("result") or {}).get("list") or []):
                    px = float(t.get("price") or 0.0)
                    sz = float(t.get("size") or 0.0)
                    val = px * sz
                    if val < min_notional:
                        continue
                    side = str(t.get("side") or "")
                    if side.lower() == "buy":
                        buy_vol += val
                    else:
                        sell_vol += val
                    whale_trades.append(
                        {
                            "time_ms": int(t.get("time") or 0),
                            "side": "BUY" if side.lower() == "buy" else "SELL",
                            "price": px,
                            "qty": sz,
                            "value_usd": round(val, 2),
                        }
                    )
        except Exception:
            pass

        try:
            ob_resp = client.get(
                "/v5/market/orderbook",
                params={"category": "linear", "symbol": sym, "limit": 50},
            )
            if ob_resp.status_code == 200:
                res = ob_resp.json().get("result") or {}
                bids = []
                for row in (res.get("b") or []):
                    px, sz = float(row[0]), float(row[1])
                    val = px * sz
                    bid_total += val
                    bids.append({"price": px, "qty": sz, "value_usd": round(val, 2)})
                asks = []
                for row in (res.get("a") or []):
                    px, sz = float(row[0]), float(row[1])
                    val = px * sz
                    ask_total += val
                    asks.append({"price": px, "qty": sz, "value_usd": round(val, 2)})
                bids.sort(key=lambda x: x["value_usd"], reverse=True)
                asks.sort(key=lambda x: x["value_usd"], reverse=True)
                bid_walls = bids[:3]
                ask_walls = asks[:3]
        except Exception:
            pass

    total_whale = buy_vol + sell_vol
    buy_pct = round((buy_vol / total_whale * 100.0) if total_whale > 0 else 50.0, 1)
    ob_total = bid_total + ask_total
    ob_bid_pct = round((bid_total / ob_total * 100.0) if ob_total > 0 else 50.0, 1)
    net_delta = round(buy_vol - sell_vol, 2)

    if total_whale <= 0:
        verdict = "⚪ 최근 고래급 대량 체결이 적습니다 (소강 상태)"
    elif buy_pct >= 62.0:
        verdict = f"🐋 고래 매수 우위 (매수 {buy_pct}% · 순매수 +${net_delta:,.0f})"
    elif buy_pct <= 38.0:
        verdict = f"🐋 고래 매도 우위 (매도 {100.0 - buy_pct:.1f}% · 순매도 -${abs(net_delta):,.0f})"
    else:
        verdict = f"⚖️ 고래 매수/매도 팽팽 (매수 {buy_pct}% · 공방 중)"

    out = {
        "ok": True,
        "symbol": sym,
        "min_notional_usd": min_notional,
        "whale_buy_usd": round(buy_vol, 2),
        "whale_sell_usd": round(sell_vol, 2),
        "whale_net_usd": net_delta,
        "whale_buy_pct": buy_pct,
        "ob_bid_pct": ob_bid_pct,
        "verdict": verdict,
        "bid_walls": bid_walls,
        "ask_walls": ask_walls,
        "trades": whale_trades[:12],
    }
    _WHALE_CACHE[sym] = (now_s, out)
    return dict(out)


def reset_trade_history(root: Path, clear_logs: bool = False) -> dict[str, Any]:
    """Clear stored trade history & mark reset timestamp so old Bybit fills are not re-imported."""
    import time

    now_ms = int(time.time() * 1000)
    cleared: list[str] = []

    hist_path = root / "live_trades_history.jsonl"
    if hist_path.exists():
        hist_path.write_text("", encoding="utf-8")
        cleared.append(hist_path.name)

    for state_name in ("live_state.json", "paper_state.json"):
        sp = root / state_name
        if not sp.exists():
            continue
        try:
            raw = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                raw["trades"] = []
                sp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
                cleared.append(f"{state_name}:trades")
        except Exception:
            continue

    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    reset_marker = logs_dir / "history_reset.json"
    reset_marker.write_text(
        json.dumps({"reset_at_ms": now_ms}, indent=2),
        encoding="utf-8",
    )

    if clear_logs:
        for lf in logs_dir.glob("*.log"):
            try:
                lf.write_text("", encoding="utf-8")
                cleared.append(f"logs/{lf.name}")
            except Exception:
                continue
        ledger_path = logs_dir / "desk_ledger.jsonl"
        if ledger_path.exists():
            ledger_path.write_text("", encoding="utf-8")
            cleared.append("logs/desk_ledger.jsonl")

    return {"ok": True, "reset_at_ms": now_ms, "cleared": cleared}


_CGNAT = ipaddress.ip_network("100.64.0.0/10")  # Tailscale


def _is_loopback_host(host: str) -> bool:
    h = host.strip().strip("[]").lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def is_trusted_origin(origin: str, host_header: str = "") -> bool:
    """True for same-host, loopback, private-LAN or Tailscale origins.

    The origin's hostname is parsed as a real IP address, so look-alike domains
    such as ``http://10.evil.com`` or public ``172.x``/``100.x`` addresses are
    not trusted.
    """
    origin = (origin or "").strip()
    if not origin:
        return True
    parsed = urlparse(origin)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host_header = (host_header or "").strip().lower()
    if host_header and parsed.netloc.lower() == host_header:
        return True
    hostname = parsed.hostname.lower()
    if hostname == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip in _CGNAT


OPTIMIZE_DEFAULT_DAYS = 7
OPTIMIZE_MAX_DAYS = 30
DEFAULT_PRESET_PATH = "config/settings_sweep_aggressive.yaml"


def fetch_recent_1m_candles(symbol: str, days: int) -> list[Any]:
    """Last ``days`` of real Bybit 1m candles (CSV-cached). Never synthetic."""
    from src.data.bybit_fetcher import BybitDataFetcher
    from src.models import utc_now_ms

    end_ms = utc_now_ms()
    start_ms = end_ms - days * 86_400_000
    with BybitDataFetcher(testnet=False, graceful_fallback=True) as fetcher:
        return fetcher.fetch_klines(symbol, "1m", start_ms, end_ms, use_cache=True)


def make_handler(root: Path, html_path: Path) -> type[BaseHTTPRequestHandler]:
    from src.execution.bot_controller import BotProcessController

    _shared_controller = BotProcessController(root)

    class ChartHandler(BaseHTTPRequestHandler):
        bot_controller = _shared_controller

        def log_message(self, format: str, *args: Any) -> None:
            return

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return

        def _send_json(self, status: HTTPStatus, obj: Any) -> None:
            payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return

        def _read_json_body(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                parsed = json.loads(raw.decode("utf-8") or "{}")
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}

        def _client_is_loopback(self) -> bool:
            client_ip = str(self.client_address[0]) if self.client_address else ""
            if _is_loopback_host(client_ip):
                return True
            try:
                import socket

                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                    s.connect(("8.8.8.8", 80))
                    own_ip = str(s.getsockname()[0])
                if client_ip == own_ip:
                    return True
            except Exception:
                pass
            return False

        def _is_trusted_origin(self) -> bool:
            origin = (self.headers.get("Origin") or "").strip()
            if not origin:
                return True
            host = (self.headers.get("Host") or "").strip().lower()
            return is_trusted_origin(origin, host)

        def _token_ok(self) -> bool:
            expected = os.getenv("MONEYMAKER_CHART_TOKEN", "").strip()
            if not expected:
                return False
            supplied = (self.headers.get("X-Moneymaker-Token") or "").strip()
            if not supplied:
                qs = parse_qs(urlparse(self.path).query)
                supplied = (qs.get("token") or [""])[0].strip()
            return bool(supplied) and hmac.compare_digest(supplied, expected)

        def _post_allowed(self) -> tuple[bool, str]:
            """POST endpoints change files or spend AI credits.

            Loopback clients need a same-site Origin. Any other client (LAN, Tailscale)
            also needs ``MONEYMAKER_CHART_TOKEN`` via the X-Moneymaker-Token header or
            ``?token=``; without a configured token remote POSTs are refused.
            """
            if not self._is_trusted_origin():
                return False, "Cross-origin POST blocked"
            if self._client_is_loopback():
                return True, ""
            if self._token_ok():
                return True, ""
            return False, "Remote POST requires MONEYMAKER_CHART_TOKEN"

        def send_header(self, keyword: str, value: str) -> None:
            # Never answer with a wildcard CORS header: echo only a trusted Origin,
            # so an arbitrary web page cannot read balances/positions from this server.
            if keyword.lower() == "access-control-allow-origin":
                origin = (self.headers.get("Origin") or "").strip()
                if not origin or not self._is_trusted_origin():
                    return
                super().send_header(keyword, origin)
                super().send_header("Vary", "Origin")
                return
            super().send_header(keyword, value)

        def do_OPTIONS(self) -> None:
            origin = (self.headers.get("Origin") or "").strip()
            self.send_response(HTTPStatus.NO_CONTENT)
            if origin and self._is_trusted_origin():
                self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Moneymaker-Token")
            self.end_headers()

        def do_POST(self) -> None:
            allowed, why = self._post_allowed()
            if not allowed:
                self.send_error(HTTPStatus.FORBIDDEN, why)
                return
            if self.path.startswith("/api/settings"):
                try:
                    updated = self.bot_controller.save_settings(self._read_json_body())
                    self._send_json(HTTPStatus.OK, updated)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if self.path.startswith("/api/bot/start"):
                body = self._read_json_body()
                try:
                    st = self.bot_controller.start_bot(confirm_mainnet=bool(body.get("confirm_mainnet", False)))
                    self._send_json(HTTPStatus.OK, st)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if self.path.startswith("/api/bot/stop"):
                self._send_json(HTTPStatus.OK, self.bot_controller.stop_bot())
                return

            if self.path.startswith("/api/bot/reset_cooldown"):
                try:
                    self._send_json(HTTPStatus.OK, self.bot_controller.reset_cooldown())
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if self.path.startswith("/api/bot/close_position"):
                try:
                    res = close_bot_position(root, self.bot_controller, self._read_json_body())
                    self._send_json(HTTPStatus.OK, res)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if self.path.startswith("/api/bot/test_connection"):
                try:
                    res = test_bybit_connection(root, self.bot_controller, self._read_json_body())
                    self._send_json(HTTPStatus.OK, res)
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "message": str(exc)})
                return

            if self.path.startswith("/api/reset_history"):
                try:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    body_raw = self.rfile.read(length) if length > 0 else b"{}"
                    body_json = json.loads(body_raw.decode("utf-8") or "{}")
                except Exception:
                    body_json = {}
                clear_logs = bool(body_json.get("clear_logs", False))
                result = reset_trade_history(root, clear_logs=clear_logs)
                payload = json.dumps(result, ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path.startswith("/api/drawings"):
                try:
                    length = int(self.headers.get("Content-Length", "0") or 0)
                    raw_body = self.rfile.read(length) if length > 0 else b"{}"
                    body = json.loads(raw_body.decode("utf-8"))
                    drawings = body.get("drawings") if isinstance(body, dict) and isinstance(body.get("drawings"), dict) else body
                    if not isinstance(drawings, dict):
                        raise ValueError("Invalid drawings payload")
                    save_chart_drawings(root, drawings)
                    payload = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except Exception as exc:
                    err = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(HTTPStatus.BAD_REQUEST)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                return

            if self.path.startswith("/api/ai/ask"):
                try:
                    length = int(self.headers.get("Content-Length", "0") or 0)
                    raw_body = self.rfile.read(length) if length > 0 else b"{}"
                    body = json.loads(raw_body.decode("utf-8"))
                    prompt = str(body.get("prompt") or "").strip() or "현재 차트 상태 종합 분석해줘"
                    context = body.get("context") if isinstance(body.get("context"), dict) else {}
                    ref = load_reflection(root)
                    ref_text = ref.prompt_injection if ref is not None else ""
                    result = ask_chart_ai(prompt, context, reflection_text=ref_text)
                    payload = json.dumps(result, ensure_ascii=False).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    return
                except Exception as exc:
                    err = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(HTTPStatus.BAD_REQUEST)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                return

            if self.path.startswith("/api/reflect"):
                try:
                    bot_state = load_latest_bot_state(root)
                    report = ReflectAgent().reflect(root, bot_state=bot_state, use_llm=True)
                    payload = json.dumps({"ok": True, "report": report.model_dump()}, ensure_ascii=False).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except Exception as exc:
                    err = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(HTTPStatus.BAD_REQUEST)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                return

            if self.path.startswith("/api/optimize"):
                try:
                    length = int(self.headers.get("Content-Length", "0") or 0)
                    raw_body = self.rfile.read(length) if length > 0 else b"{}"
                    body = json.loads(raw_body.decode("utf-8"))
                    sym = str(body.get("symbol") or "BTCUSDT").strip().upper() or "BTCUSDT"
                    mode = str(body.get("mode") or "presets").strip().lower()
                    days = max(1, min(OPTIMIZE_MAX_DAYS, int(body.get("days") or OPTIMIZE_DEFAULT_DAYS)))
                    # Real Bybit 1m candles only. The old path silently optimized on one
                    # day of synthetic random-walk data, which said nothing about the market.
                    candles_1m = fetch_recent_1m_candles(sym, days)
                    if len(candles_1m) < 1440:
                        raise ValueError(
                            f"{sym} 실제 1분봉을 충분히 받지 못했습니다 ({len(candles_1m)}개). "
                            "인터넷 연결을 확인하세요. 합성 데이터로는 최적화하지 않습니다."
                        )
                    base_cfg = AppConfig.from_yaml(root / DEFAULT_PRESET_PATH)
                    opt = AlphaOptimizer()
                    if mode == "optuna":
                        n_trials = max(4, min(20, int(body.get("n_trials") or 8)))
                        results = opt.optimize_optuna(
                            symbol=sym,
                            candles_1m=candles_1m,
                            start_price=candles_1m[-1].close,
                            n_trials=n_trials,
                            base_config=base_cfg,
                        )
                    else:
                        results = opt.optimize(
                            symbol=sym,
                            candles_1m=candles_1m,
                            start_price=candles_1m[-1].close,
                            base_config=base_cfg,
                        )
                    payload = json.dumps(
                        {
                            "ok": True,
                            "symbol": sym,
                            "mode": mode,
                            "data": {
                                "source": "bybit_1m",
                                "days": days,
                                "candles": len(candles_1m),
                                "start_ms": candles_1m[0].timestamp,
                                "end_ms": candles_1m[-1].timestamp,
                                "fill_model": base_cfg.backtest.fill_model,
                            },
                            "candidates": [r.model_dump() for r in results],
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except Exception as exc:
                    err = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(HTTPStatus.BAD_REQUEST)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_GET(self) -> None:
            # When a token is configured, remote (non-loopback) clients must present it
            # for every API read too; pages themselves stay public so the token can be
            # supplied with ?token=... on first load.
            if (
                self.path.startswith("/api/")
                and os.getenv("MONEYMAKER_CHART_TOKEN", "").strip()
                and not self._client_is_loopback()
                and not self._token_ok()
            ):
                self.send_error(HTTPStatus.UNAUTHORIZED, "MONEYMAKER_CHART_TOKEN required")
                return
            if self.path.startswith("/api/reflect"):
                ref = load_reflection(root)
                if ref is None:
                    ref = ReflectAgent().reflect(root, bot_state=load_latest_bot_state(root), use_llm=False)
                payload = json.dumps({"ok": True, "report": ref.model_dump()}, ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path.startswith("/api/drawings"):
                payload = json.dumps(load_chart_drawings(root), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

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

            if self.path.startswith("/api/daily_pnl"):
                payload = json.dumps(load_daily_pnl(root), ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path.startswith("/api/settings"):
                self._send_json(HTTPStatus.OK, self.bot_controller.get_settings())
                return

            if self.path.startswith("/api/bot/status"):
                self._send_json(HTTPStatus.OK, self.bot_controller.get_status())
                return

            if self.path.startswith("/api/topdown_scan"):
                from src.analysis.topdown import scan_topdown_universe

                try:
                    rows = scan_topdown_universe()
                    self._send_json(HTTPStatus.OK, {"ok": True, "results": rows})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            if self.path.startswith("/api/market_intel"):
                qs = parse_qs(urlparse(self.path).query)
                sym = (qs.get("symbol") or ["BTCUSDT"])[0].strip().upper() or "BTCUSDT"
                try:
                    self._send_json(HTTPStatus.OK, fetch_market_microstructure(sym))
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc), "symbol": sym})
                return

            if self.path.startswith("/api/oi_flow"):
                try:
                    self._send_json(HTTPStatus.OK, fetch_oi_flow_table())
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            if self.path.startswith("/api/macro_hud"):
                try:
                    self._send_json(HTTPStatus.OK, fetch_macro_hud())
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            if self.path.startswith("/api/whale_radar"):
                qs = parse_qs(urlparse(self.path).query)
                sym = (qs.get("symbol") or ["BTCUSDT"])[0].strip().upper() or "BTCUSDT"
                try:
                    self._send_json(HTTPStatus.OK, fetch_whale_radar(sym))
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc), "symbol": sym})
                return

            if self.path.startswith("/api/topdown"):
                from src.analysis.topdown import fetch_topdown_analysis

                qs = parse_qs(urlparse(self.path).query)
                sym = (qs.get("symbol") or ["BTCUSDT"])[0].strip().upper() or "BTCUSDT"
                try:
                    result = fetch_topdown_analysis(sym)
                    self._send_json(HTTPStatus.OK, result)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc), "symbol": sym})
                return

            if self.path.startswith("/api/logs"):
                payload = json.dumps(load_recent_logs(root), ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path in ("/control", "/settings", "/gui", "/control_panel.html"):
                ctrl_path = root / "web" / "control_panel.html"
                if not ctrl_path.exists():
                    ctrl_path = html_path.parent / "control_panel.html"
                if not ctrl_path.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "Control panel HTML not found")
                    return
                body = ctrl_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path in ("/mobile", "/m", "/mobile_monitor.html"):
                mobile_path = root / "web" / "mobile_monitor.html"
                if not mobile_path.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "Mobile HTML not found")
                    return
                body = mobile_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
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
