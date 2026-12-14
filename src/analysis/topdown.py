"""Top-Down Multi-Timeframe Break & Retest Analyzer (Weekly -> Daily -> 4H -> 1H).

Implements the exact 4-step price-action workflow:
  1. Weekly (W): Primary macro trend (HH/HL uptrend vs LH/LL downtrend) & key S/R zone.
  2. Daily (D): Pullback / internal trend into the weekly broken zone.
  3. 4-Hour (4H): Structural break / alignment with Weekly + Daily direction.
  4. Sub-4H (1H): Retest entry candle confirmation with tight SL & 1:3 R:R target.
"""

from __future__ import annotations

from typing import Any

import httpx


def _find_swings(bars: list[dict[str, float]], left: int = 2, right: int = 2) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Return (swing_highs, swing_lows) as lists of (index, price)."""
    highs: list[tuple[int, float]] = []
    lows: list[tuple[int, float]] = []
    n = len(bars)
    if n < left + right + 1:
        return highs, lows
    for i in range(left, n - right):
        hi = bars[i]["high"]
        lo = bars[i]["low"]
        if all(hi >= bars[j]["high"] for j in range(i - left, i + right + 1) if j != i):
            highs.append((i, hi))
        if all(lo <= bars[j]["low"] for j in range(i - left, i + right + 1) if j != i):
            lows.append((i, lo))
    return highs, lows


def _ema(values: list[float], period: int) -> float:
    if not values:
        return 0.0
    k = 2.0 / (period + 1.0)
    e = values[0]
    for v in values[1:]:
        e = v * k + e * (1.0 - k)
    return e


def _analyze_tf(bars: list[dict[str, float]], label: str) -> dict[str, Any]:
    """Analyze a single timeframe for trend direction, key S/R zone, break & retest, and entry candle."""
    if len(bars) < 12:
        return {
            "label": label,
            "trend": "RANGE",
            "trend_kr": "데이터 부족",
            "color": "gray",
            "close": 0.0,
            "zone_low": 0.0,
            "zone_high": 0.0,
            "break_retest": "NONE",
            "note": "캔들 데이터 부족",
        }

    closes = [b["close"] for b in bars]
    last = bars[-1]
    close = last["close"]
    ema20 = _ema(closes[-40:], 20)
    ema50 = _ema(closes[-80:], 50)
    sh, sl = _find_swings(bars, left=2, right=2)

    # Trend via swing structure + EMA confirmation
    struct_score = 0
    if len(sh) >= 2:
        struct_score += 1 if sh[-1][1] > sh[-2][1] else -1
    if len(sl) >= 2:
        struct_score += 1 if sl[-1][1] > sl[-2][1] else -1
    if len(sh) < 2 or len(sl) < 2:
        ref_idx = max(0, len(bars) - 20)
        if close > bars[ref_idx]["close"] * 1.01:
            struct_score += 1
        elif close < bars[ref_idx]["close"] * 0.99:
            struct_score -= 1
    if close > ema20 and ema20 >= ema50 * 0.995:
        struct_score += 1
    elif close < ema20 and ema20 <= ema50 * 1.005:
        struct_score -= 1

    if struct_score >= 2:
        trend = "UPTREND"
        trend_kr = "상승 추세 (업 트렌드)"
        color = "blue"
    elif struct_score <= -2:
        trend = "DOWNTREND"
        trend_kr = "하락 추세 (다운 트렌드)"
        color = "red"
    else:
        trend = "RANGE"
        trend_kr = "횡보 / 전환 중"
        color = "gray"

    # Key broken S/R zone from recent swings
    prev_res = sh[-2][1] if len(sh) >= 2 else max(b["high"] for b in bars[-20:-1])
    prev_sup = sl[-2][1] if len(sl) >= 2 else min(b["low"] for b in bars[-20:-1])
    tol = max(close * 0.008, (last["high"] - last["low"]) * 0.6)

    break_retest = "NONE"
    zone_mid = prev_res if trend == "UPTREND" else prev_sup
    if trend == "UPTREND":
        # Broke above prev_res recently, now pulling back near prev_res
        recent_high = max(b["high"] for b in bars[-8:])
        if recent_high > prev_res and abs(close - prev_res) <= tol * 1.8 and close >= prev_res - tol:
            break_retest = "BULL_RETEST"
            zone_mid = prev_res
    elif trend == "DOWNTREND":
        # Broke below prev_sup recently, now bouncing back near prev_sup
        recent_low = min(b["low"] for b in bars[-8:])
        if recent_low < prev_sup and abs(close - prev_sup) <= tol * 1.8 and close <= prev_sup + tol:
            break_retest = "BEAR_RETEST"
            zone_mid = prev_sup

    # Entry candle check (for 1H / sub-4H)
    body = last["close"] - last["open"]
    rng = max(last["high"] - last["low"], 1e-12)
    upper_wick = last["high"] - max(last["open"], last["close"])
    lower_wick = min(last["open"], last["close"]) - last["low"]
    candle_signal = "NEUTRAL"
    if body > 0 and (body / rng >= 0.45 or lower_wick / rng >= 0.45):
        candle_signal = "BULL_CANDLE"
    elif body < 0 and (abs(body) / rng >= 0.45 or upper_wick / rng >= 0.45):
        candle_signal = "BEAR_CANDLE"

    note_map = {
        "BULL_RETEST": "저항 돌파 후 지지 리테스트 구간",
        "BEAR_RETEST": "지지 이탈 후 저항 리테스트 구간",
        "NONE": "추세 진행 중 (돌파·되돌림 대기)",
    }
    return {
        "label": label,
        "trend": trend,
        "trend_kr": trend_kr,
        "color": color,
        "close": round(close, 6),
        "zone_low": round(zone_mid - tol * 0.4, 6),
        "zone_high": round(zone_mid + tol * 0.4, 6),
        "swing_high": round(sh[-1][1], 6) if sh else round(prev_res, 6),
        "swing_low": round(sl[-1][1], 6) if sl else round(prev_sup, 6),
        "break_retest": break_retest,
        "candle_signal": candle_signal,
        "note": note_map[break_retest],
    }


def analyze_topdown_candles(
    symbol: str,
    w_bars: list[dict[str, float]],
    d_bars: list[dict[str, float]],
    h4_bars: list[dict[str, float]],
    h1_bars: list[dict[str, float]],
) -> dict[str, Any]:
    """Evaluate Top-Down alignment across Weekly, Daily, 4H, and 1H candles."""
    w = _analyze_tf(w_bars, "주간 (Weekly)")
    d = _analyze_tf(d_bars, "일간 (Daily)")
    h4 = _analyze_tf(h4_bars, "4시간 (4H)")
    h1 = _analyze_tf(h1_bars, "4H 이하 (1H)")

    higher_trends = (w["trend"], d["trend"], h4["trend"])
    if higher_trends == ("UPTREND", "UPTREND", "UPTREND"):
        aligned = "LONG"
        verdict = "주간·일간·4H 상승 일치 (매수/롱 유리)"
    elif higher_trends == ("DOWNTREND", "DOWNTREND", "DOWNTREND"):
        aligned = "SHORT"
        verdict = "주간·일간·4H 하락 일치 (매도/숏 유리)"
    elif w["trend"] == d["trend"] and w["trend"] in ("UPTREND", "DOWNTREND"):
        aligned = f"WATCH_{'LONG' if w['trend'] == 'UPTREND' else 'SHORT'}"
        verdict = f"주간·일간 {w['trend_kr']} 일치 · 4H 방향 전환 대기"
    else:
        aligned = "NONE"
        verdict = "주간·일간·4H 방향 불일치 — 성급한 진입 자제 (관망)"

    # Build actionable R:R setup + explicit entry/exit timing when aligned or watching
    setup: dict[str, Any] | None = None
    px = h1["close"] or h4["close"]
    if px > 0 and aligned in ("LONG", "SHORT", "WATCH_LONG", "WATCH_SHORT"):
        side = "LONG" if aligned in ("LONG", "WATCH_LONG") else "SHORT"
        is_full_align = aligned in ("LONG", "SHORT")
        if side == "LONG":
            sl_px = min(h4["swing_low"], h1["swing_low"]) * 0.997
            risk = max(px - sl_px, px * 0.005)
            tp2_px = px + risk * 2.0
            tp3_px = px + risk * 3.0
            candle_ok = h1["candle_signal"] == "BULL_CANDLE"
            zone_lo, zone_hi = h4["zone_low"], h4["zone_high"]
            rev_word = "양봉 반전 캔들"
            break_exit = f"4H 스윙 저점({round(h4['swing_low'], 4)}) 하향 이탈 시 조기 청산"
        else:
            sl_px = max(h4["swing_high"], h1["swing_high"]) * 1.003
            risk = max(sl_px - px, px * 0.005)
            tp2_px = px - risk * 2.0
            tp3_px = px - risk * 3.0
            candle_ok = h1["candle_signal"] == "BEAR_CANDLE"
            zone_lo, zone_hi = h4["zone_low"], h4["zone_high"]
            rev_word = "음봉 반전 캔들"
            break_exit = f"4H 스윙 고점({round(h4['swing_high'], 4)}) 상향 돌파 시 조기 청산"

        retest_ok = h4["break_retest"] != "NONE" or d["break_retest"] != "NONE"
        if is_full_align and retest_ok and candle_ok:
            entry_status = "READY_NOW"
            when_to_enter = f"지금 진입 조건 충족! ({zone_lo}~{zone_hi} 매물대 리테스트 + 1H {rev_word} 확인)"
        elif is_full_align and retest_ok:
            entry_status = "WAIT_CANDLE"
            when_to_enter = f"리테스트 존({zone_lo}~{zone_hi}) 도달 — 1H {rev_word} 마감 확인 후 진입"
        elif is_full_align:
            entry_status = "WAIT_RETEST"
            when_to_enter = f"주간·일간·4H 방향 일치 완료 — 매물대({zone_lo}~{zone_hi}) 되돌림 + 1H {rev_word} 시 진입"
        else:
            entry_status = "WAIT_4H"
            when_to_enter = f"4H가 {'상승' if side == 'LONG' else '하락'} 전환·돌파한 뒤, 매물대({zone_lo}~{zone_hi}) 되돌림 시 진입"

        when_to_exit = (
            f"1차 익절(1:2): {round(tp2_px, 4)} (50% 청산·본절 이동) / "
            f"최종 익절(1:3): {round(tp3_px, 4)} / "
            f"손절: {round(sl_px, 4)} (-{round((risk / px) * 100.0, 2)}%) / {break_exit}"
        )

        setup = {
            "side": side,
            "is_full_align": is_full_align,
            "entry": round(px, 6),
            "entry_zone_low": round(zone_lo, 6),
            "entry_zone_high": round(zone_hi, 6),
            "stop_loss": round(sl_px, 6),
            "take_profit_2r": round(tp2_px, 6),
            "take_profit_3r": round(tp3_px, 6),
            "risk_pct": round((risk / px) * 100.0, 2),
            "entry_candle_confirmed": candle_ok,
            "retest_confirmed": retest_ok,
            "entry_status": entry_status,
            "when_to_enter": when_to_enter,
            "when_to_exit": when_to_exit,
            "structure_exit_rule": break_exit,
        }

    return {
        "symbol": symbol,
        "aligned": aligned,
        "verdict": verdict,
        "setup": setup,
        "timeframes": {"W": w, "D": d, "4H": h4, "1H": h1},
    }


def fetch_topdown_analysis(symbol: str = "BTCUSDT") -> dict[str, Any]:
    """Fetch Weekly, Daily, 4H, and 1H klines from Bybit public V5 API and run Top-Down analysis."""
    sym = symbol.upper().strip() or "BTCUSDT"
    specs = (("W", "60"), ("D", "90"), ("240", "120"), ("60", "120"))
    buckets: dict[str, list[dict[str, float]]] = {}
    with httpx.Client(base_url="https://api.bybit.com", timeout=8.0) as client:
        for interval, limit in specs:
            resp = client.get(
                "/v5/market/kline",
                params={"category": "linear", "symbol": sym, "interval": interval, "limit": limit},
            )
            rows = resp.json().get("result", {}).get("list", [])
            # Bybit returns newest first -> reverse to chronological
            bars = [
                {
                    "ts": float(r[0]),
                    "open": float(r[1]),
                    "high": float(r[2]),
                    "low": float(r[3]),
                    "close": float(r[4]),
                }
                for r in reversed(rows)
            ]
            buckets[interval] = bars
    return analyze_topdown_candles(sym, buckets["W"], buckets["D"], buckets["240"], buckets["60"])


TOPDOWN_SCAN_UNIVERSE: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "XRPUSDT",
    "SOLUSDT",
    "DOGEUSDT",
    "BNBUSDT",
    "ADAUSDT",
    "LINKUSDT",
    "AVAXUSDT",
    "LTCUSDT",
    "DOTUSDT",
    "UNIUSDT",
)


def scan_topdown_universe(
    symbols: tuple[str, ...] = TOPDOWN_SCAN_UNIVERSE,
) -> list[dict[str, Any]]:
    """Concurrently scan major coins and rank by Top-Down alignment & entry readiness."""
    from concurrent.futures import ThreadPoolExecutor

    rank_order = {
        "READY_NOW": 0,
        "WAIT_CANDLE": 1,
        "WAIT_RETEST": 2,
        "WAIT_4H": 3,
    }

    def _one(sym: str) -> dict[str, Any]:
        try:
            res = fetch_topdown_analysis(sym)
            setup = res.get("setup") or {}
            status = setup.get("entry_status") or "NONE"
            return {
                "symbol": sym,
                "aligned": res.get("aligned", "NONE"),
                "entry_status": status,
                "verdict": res.get("verdict", ""),
                "side": setup.get("side"),
                "entry": setup.get("entry"),
                "stop_loss": setup.get("stop_loss"),
                "take_profit_3r": setup.get("take_profit_3r"),
                "rank": rank_order.get(status, 4),
            }
        except Exception as exc:
            return {
                "symbol": sym,
                "aligned": "NONE",
                "entry_status": "ERROR",
                "verdict": str(exc),
                "rank": 9,
            }

    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(_one, symbols))
    rows.sort(key=lambda r: (r["rank"], r["symbol"]))
    return rows
