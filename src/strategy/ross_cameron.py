"""Ross Cameron auto-trading strategies:
1. ``1h_ema200``: 1H RSI(14) + Bollinger(20,2) 4-step Double Bottom/Top + EMA200 trend filter (1:3 RR, 12 major coins)
2. ``scanner_15m``: In-Play volume-surge scanner (2.5x+ volume, top movers) + 15m pullback/bull-flag & 4-step entry (1:2.5 RR)
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from src.analysis.topdown import TOPDOWN_SCAN_UNIVERSE
from src.models import AppConfig, Candle, OrderAction, OrderIntent, Side, SymbolConfig, utc_now_ms

logger = logging.getLogger(__name__)


@dataclass
class RossSignal:
    symbol: str
    side: str  # "LONG" | "SHORT"
    entry: float
    sl: float
    tp: float
    reason: str
    timestamp_ms: int


def _compute_rsi(closes: list[float], period: int = 14) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    if n <= period:
        return out
    avg_g = sum(max(0.0, closes[i] - closes[i - 1]) for i in range(1, period + 1)) / period
    avg_l = sum(max(0.0, closes[i - 1] - closes[i]) for i in range(1, period + 1)) / period
    out[period] = 100.0 if avg_l == 0.0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(period + 1, n):
        d = closes[i] - closes[i - 1]
        avg_g = (avg_g * (period - 1) + max(0.0, d)) / period
        avg_l = (avg_l * (period - 1) + max(0.0, -d)) / period
        out[i] = 100.0 if avg_l == 0.0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return out


def _compute_ema(values: list[float], period: int) -> list[float | None]:
    n = len(values)
    out: list[float | None] = [None] * n
    if n < period:
        return out
    k = 2.0 / (period + 1.0)
    e = values[0]
    for i, v in enumerate(values):
        e = v * k + e * (1.0 - k)
        if i >= period - 1:
            out[i] = e
    return out


def _compute_bb(closes: list[float], period: int = 20, mult: float = 2.0) -> tuple[list[float | None], list[float | None]]:
    n = len(closes)
    up: list[float | None] = [None] * n
    lo: list[float | None] = [None] * n
    for i in range(period - 1, n):
        win = closes[i - period + 1 : i + 1]
        mean = sum(win) / period
        sd = math.sqrt(sum((x - mean) ** 2 for x in win) / period)
        up[i] = mean + mult * sd
        lo[i] = mean - mult * sd
    return up, lo


def detect_ross_4step_signal(
    symbol: str,
    candles: list[Candle],
    *,
    rr_target: float = 3.0,
    ema200_filter: bool = True,
    fresh_bars: int = 2,
) -> RossSignal | None:
    """Detect a fresh Ross Cameron 4-step RSI(14)+BB(20,2)+Engulfing signal on the latest closed candles."""
    n = len(candles)
    if n < 25:
        return None
    closes = [c.close for c in candles]
    rsi = _compute_rsi(closes, 14)
    bb_up, bb_lo = _compute_bb(closes, 20, 2.0)
    ema200 = _compute_ema(closes, 200) if n >= 200 else _compute_ema(closes, min(50, max(20, n // 2)))

    l_state: dict[str, Any] | None = None
    s_state: dict[str, Any] | None = None
    latest_sig: tuple[int, RossSignal] | None = None

    for i in range(20, n):
        c = candles[i]
        p = candles[i - 1]
        r = rsi[i]
        up = bb_up[i]
        lo = bb_lo[i]
        e200 = ema200[i]
        if r is None or up is None or lo is None:
            continue

        # LONG 4-step
        if l_state and i - l_state["idx1"] > 45:
            l_state = None
        if c.low < lo and r <= 30.0:
            if not l_state or l_state["step"] == 1:
                if not l_state or c.low <= l_state["low1"]:
                    l_state = {"step": 1, "idx1": i, "low1": c.low, "rsi1": r, "low2": None}
        elif l_state and l_state["step"] == 1 and c.close > lo and c.close > c.open:
            l_state["step"] = 2
        elif l_state and l_state["step"] in (2, 3):
            inside = c.close >= lo and c.low >= lo * 0.9985
            pullback = c.low <= max(l_state["low1"] * 1.012, lo * 1.008) and r > l_state["rsi1"] and r <= 52.0
            if inside and pullback:
                l_state["step"] = 3
                l_state["low2"] = c.low if l_state["low2"] is None else min(l_state["low2"], c.low)
            is_bull_engulf = p.close <= p.open and c.close > c.open and c.close >= p.open and c.open <= p.close * 1.0015
            if l_state["step"] == 3 and is_bull_engulf and c.close >= lo:
                trend_ok = (not ema200_filter) or (e200 is not None and c.close > e200)
                if trend_ok:
                    entry = c.close
                    sl = min(c.low, p.low, l_state["low2"] or c.low) * 0.999
                    risk = max(entry - sl, entry * 0.0015)
                    latest_sig = (
                        i,
                        RossSignal(
                            symbol=symbol,
                            side="LONG",
                            entry=entry,
                            sl=sl,
                            tp=entry + risk * rr_target,
                            reason=f"ROSS_4STEP_LONG(RSI {l_state['rsi1']:.1f}->{r:.1f}, RR 1:{rr_target:g})",
                            timestamp_ms=c.timestamp,
                        ),
                    )
                l_state = None

        # SHORT 4-step
        if s_state and i - s_state["idx1"] > 45:
            s_state = None
        if c.high > up and r >= 70.0:
            if not s_state or s_state["step"] == 1:
                if not s_state or c.high >= s_state["high1"]:
                    s_state = {"step": 1, "idx1": i, "high1": c.high, "rsi1": r, "high2": None}
        elif s_state and s_state["step"] == 1 and c.close < up and c.close < c.open:
            s_state["step"] = 2
        elif s_state and s_state["step"] in (2, 3):
            inside = c.close <= up and c.high <= up * 1.0015
            bounce = c.high >= min(s_state["high1"] * 0.988, up * 0.992) and r < s_state["rsi1"] and r >= 48.0
            if inside and bounce:
                s_state["step"] = 3
                s_state["high2"] = c.high if s_state["high2"] is None else max(s_state["high2"], c.high)
            is_bear_engulf = p.close >= p.open and c.close < c.open and c.close <= p.open and c.open >= p.close * 0.9985
            if s_state["step"] == 3 and is_bear_engulf and c.close <= up:
                trend_ok = (not ema200_filter) or (e200 is not None and c.close < e200)
                if trend_ok:
                    entry = c.close
                    sl = max(c.high, p.high, s_state["high2"] or c.high) * 1.001
                    risk = max(sl - entry, entry * 0.0015)
                    latest_sig = (
                        i,
                        RossSignal(
                            symbol=symbol,
                            side="SHORT",
                            entry=entry,
                            sl=sl,
                            tp=entry - risk * rr_target,
                            reason=f"ROSS_4STEP_SHORT(RSI {s_state['rsi1']:.1f}->{r:.1f}, RR 1:{rr_target:g})",
                            timestamp_ms=c.timestamp,
                        ),
                    )
                s_state = None

    if latest_sig is not None and (n - 1 - latest_sig[0]) <= fresh_bars:
        return latest_sig[1]
    return None


def detect_momentum_pullback_signal(
    symbol: str,
    candles: list[Candle],
    *,
    rr_target: float = 2.5,
    vol_surge_mult: float = 2.5,
) -> RossSignal | None:
    """In-Play Scanner 15m strategy: volume surge >= 2.5x + EMA20 pullback bull/bear flag engulfing."""
    n = len(candles)
    if n < 55:
        return None
    closes = [c.close for c in candles]
    ema20 = _compute_ema(closes, 20)
    ema50 = _compute_ema(closes, 50)
    rsi = _compute_rsi(closes, 14)

    # Check if there was a recent volume surge in the last 6 bars (excluding current bar)
    vols = [c.volume for c in candles]
    base_vol = sum(vols[-26:-6]) / 20.0
    if base_vol <= 0.0:
        return None
    recent_peak_vol = max(vols[-6:])
    vol_ratio = recent_peak_vol / base_vol
    if vol_ratio < vol_surge_mult:
        return None

    c = candles[-1]
    p = candles[-2]
    e20 = ema20[-1]
    e50 = ema50[-1]
    r = rsi[-1]
    if e20 is None or e50 is None or r is None:
        return None

    # Bull flag / pullback engulfing on In-Play gainer
    is_bull_engulf = p.close <= p.open and c.close > c.open and c.close >= p.open
    if e20 > e50 and c.close > e20 and min(p.low, c.low) <= e20 * 1.006 and is_bull_engulf and 42.0 <= r <= 68.0:
        entry = c.close
        sl = min(c.low, p.low) * 0.9985
        risk = max(entry - sl, entry * 0.002)
        return RossSignal(
            symbol=symbol,
            side="LONG",
            entry=entry,
            sl=sl,
            tp=entry + risk * rr_target,
            reason=f"ROSS_SCANNER_BULLFLAG(Vol {vol_ratio:.1f}x, RSI {r:.1f}, RR 1:{rr_target:g})",
            timestamp_ms=c.timestamp,
        )

    # Bear flag / pullback engulfing on In-Play loser
    is_bear_engulf = p.close >= p.open and c.close < c.open and c.close <= p.open
    if e20 < e50 and c.close < e20 and max(p.high, c.high) >= e20 * 0.994 and is_bear_engulf and 32.0 <= r <= 58.0:
        entry = c.close
        sl = max(c.high, p.high) * 1.0015
        risk = max(sl - entry, entry * 0.002)
        return RossSignal(
            symbol=symbol,
            side="SHORT",
            entry=entry,
            sl=sl,
            tp=entry - risk * rr_target,
            reason=f"ROSS_SCANNER_BEARFLAG(Vol {vol_ratio:.1f}x, RSI {r:.1f}, RR 1:{rr_target:g})",
            timestamp_ms=c.timestamp,
        )

    # Fallback: also accept a valid 4-step RSI Double Bottom/Top on an In-Play volume-surge coin
    return detect_ross_4step_signal(symbol, candles, rr_target=rr_target, ema200_filter=False, fresh_bars=1)


def scan_in_play_bybit_symbols(top_n: int = 12) -> list[str]:
    """Scan Bybit linear USDT perpetuals for liquid high-momentum In-Play movers."""
    try:
        with httpx.Client(base_url="https://api.bybit.com", timeout=6.0) as client:
            resp = client.get("/v5/market/tickers", params={"category": "linear"})
            resp.raise_for_status()
            rows = (resp.json().get("result") or {}).get("list") or []
        scored: list[tuple[float, str]] = []
        for r in rows:
            sym = str(r.get("symbol") or "").upper()
            if not sym.endswith("USDT"):
                continue
            turnover = float(r.get("turnover24h") or 0.0)
            chg_pct = abs(float(r.get("price24hPcnt") or 0.0) * 100.0)
            if turnover >= 20_000_000.0 and chg_pct >= 2.5:
                scored.append((chg_pct * math.log10(max(10.0, turnover)), sym))
        scored.sort(reverse=True)
        picked = [sym for _, sym in scored[:top_n]]
        if picked:
            return picked
    except Exception as exc:
        logger.warning("In-play scanner fallback to default universe: %s", exc)
    return list(TOPDOWN_SCAN_UNIVERSE[:top_n])


def fetch_bybit_klines_simple(symbol: str, interval: str, limit: int = 220) -> list[Candle]:
    """Fetch chronological Bybit linear klines (`60` for 1H, `15` for 15m)."""
    with httpx.Client(base_url="https://api.bybit.com", timeout=8.0) as client:
        resp = client.get(
            "/v5/market/kline",
            params={"category": "linear", "symbol": symbol, "interval": interval, "limit": str(limit)},
        )
        resp.raise_for_status()
        rows = (resp.json().get("result") or {}).get("list") or []
    return [
        Candle(
            timestamp=int(r[0]),
            open=float(r[1]),
            high=float(r[2]),
            low=float(r[3]),
            close=float(r[4]),
            volume=float(r[5]),
        )
        for r in reversed(rows)
    ]


class RossCameronPortfolioEngine:
    """Manages Ross Cameron positions, risk-based sizing, SL/TP exits, and dashboard-compatible JSON state."""

    def __init__(
        self,
        *,
        variant: str,
        mode: str,
        state_path: Path,
        initial_capital: float = 10000.0,
        risk_pct: float = 0.02,
        max_open_positions: int = 3,
        max_leverage: float = 5.0,
    ) -> None:
        self.variant = variant
        self.mode = mode
        self.state_path = Path(state_path)
        self.cash = float(initial_capital)
        self.initial_capital = float(initial_capital)
        self.risk_pct = float(risk_pct)
        self.max_open_positions = int(max_open_positions)
        self.max_leverage = float(max_leverage)
        self.positions: dict[str, dict[str, Any]] = {}
        self.mark_prices: dict[str, float] = {}
        self.trades: list[dict[str, Any]] = []
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.cash = float(raw.get("cash", self.cash))
            self.trades = list(raw.get("trades") or [])[-200:]
            self.mark_prices = {k: float(v) for k, v in (raw.get("mark_prices") or {}).items()}
            for sym, pos in (raw.get("positions") or {}).items():
                for leg_key, s_label in (("long_leg", "LONG"), ("short_leg", "SHORT")):
                    leg = pos.get(leg_key) or {}
                    if float(leg.get("qty") or 0.0) > 0.0:
                        self.positions[sym] = {
                            "symbol": sym,
                            "side": s_label,
                            "qty": float(leg["qty"]),
                            "entry": float(leg.get("avg_price") or 0.0),
                            "sl": float(leg.get("sl_price") or 0.0),
                            "tp": float(leg.get("tp_price") or 0.0),
                            "entry_time_ms": int(leg.get("first_entry_time_ms") or utc_now_ms()),
                        }
        except Exception as exc:
            logger.warning("Could not load Ross Cameron state from %s: %s", self.state_path, exc)

    def compute_position_qty(self, entry: float, sl: float) -> float:
        stop_dist = abs(entry - sl)
        if entry <= 0.0 or stop_dist <= 0.0:
            return 0.0
        risk_usd = max(5.0, self.cash * self.risk_pct)
        raw_qty = risk_usd / stop_dist
        max_qty = (self.cash * self.max_leverage) / entry
        qty = min(raw_qty, max_qty)
        if entry >= 1000.0:
            return round(qty, 3)
        if entry >= 10.0:
            return round(qty, 2)
        return round(qty, 1)

    def open_position(self, sig: RossSignal) -> dict[str, Any] | None:
        if sig.symbol in self.positions or len(self.positions) >= self.max_open_positions:
            return None
        qty = self.compute_position_qty(sig.entry, sig.sl)
        if qty <= 0.0:
            return None
        now_ms = utc_now_ms()
        pos = {
            "symbol": sig.symbol,
            "side": sig.side,
            "qty": qty,
            "entry": sig.entry,
            "sl": sig.sl,
            "tp": sig.tp,
            "entry_time_ms": now_ms,
        }
        self.positions[sig.symbol] = pos
        self.mark_prices[sig.symbol] = sig.entry
        self.trades.append(
            {
                "timestamp_ms": now_ms,
                "symbol": sig.symbol,
                "side": sig.side,
                "action": "OPEN_LAYER",
                "layer": 1,
                "qty": qty,
                "price": sig.entry,
                "realized_pnl": 0.0,
                "fee": round(qty * sig.entry * 0.0005, 4),
                "reason": sig.reason,
            }
        )
        return pos

    def check_exits(self, prices: dict[str, float]) -> list[dict[str, Any]]:
        closed: list[dict[str, Any]] = []
        now_ms = utc_now_ms()
        for sym in list(self.positions.keys()):
            px = float(prices.get(sym) or 0.0)
            if px <= 0.0:
                continue
            self.mark_prices[sym] = px
            pos = self.positions[sym]
            hit_reason = ""
            if pos["side"] == "LONG":
                if pos["sl"] > 0.0 and px <= pos["sl"]:
                    hit_reason = "CLOSE_SL"
                elif pos["tp"] > 0.0 and px >= pos["tp"]:
                    hit_reason = "CLOSE_TP"
            else:
                if pos["sl"] > 0.0 and px >= pos["sl"]:
                    hit_reason = "CLOSE_SL"
                elif pos["tp"] > 0.0 and px <= pos["tp"]:
                    hit_reason = "CLOSE_TP"

            if hit_reason:
                qty = pos["qty"]
                entry = pos["entry"]
                raw_pnl = (px - entry) * qty if pos["side"] == "LONG" else (entry - px) * qty
                fee = qty * px * 0.0005 + qty * entry * 0.0005
                net_pnl = raw_pnl - fee
                self.cash += net_pnl
                tr = {
                    "timestamp_ms": now_ms,
                    "symbol": sym,
                    "side": pos["side"],
                    "action": hit_reason,
                    "layer": 1,
                    "qty": qty,
                    "price": px,
                    "realized_pnl": round(net_pnl, 4),
                    "fee": round(fee, 4),
                    "reason": f"ROSS_{hit_reason}",
                }
                self.trades.append(tr)
                closed.append(tr)
                del self.positions[sym]
        return closed

    def save_state(self) -> None:
        positions_out: dict[str, Any] = {}
        total_upnl = 0.0
        for sym, pos in self.positions.items():
            px = float(self.mark_prices.get(sym) or pos["entry"])
            upnl = (px - pos["entry"]) * pos["qty"] if pos["side"] == "LONG" else (pos["entry"] - px) * pos["qty"]
            total_upnl += upnl
            leg_data = {
                "side": pos["side"],
                "qty": pos["qty"],
                "avg_price": pos["entry"],
                "layers": 1,
                "first_entry_time_ms": pos["entry_time_ms"],
                "unrealized_pnl": round(upnl, 4),
                "sl_price": pos["sl"],
                "tp_price": pos["tp"],
            }
            empty_long = {"side": "LONG", "qty": 0.0, "avg_price": 0.0, "layers": 0, "unrealized_pnl": 0.0}
            empty_short = {"side": "SHORT", "qty": 0.0, "avg_price": 0.0, "layers": 0, "unrealized_pnl": 0.0}
            positions_out[sym] = {
                "long_leg": leg_data if pos["side"] == "LONG" else empty_long,
                "short_leg": leg_data if pos["side"] == "SHORT" else empty_short,
            }

        payload = {
            "mode": f"ross_{self.variant}_{self.mode}",
            "updated_at_ms": utc_now_ms(),
            "cash": round(self.cash, 2),
            "total_equity": round(self.cash + total_upnl, 2),
            "unrealized_pnl": round(total_upnl, 4),
            "mark_prices": self.mark_prices,
            "positions": positions_out,
            "open_orders": [],
            "trades": self.trades[-200:],
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError as exc:
            logger.warning("Could not write Ross Cameron state: %s", exc)


async def run_ross_cameron_loop(
    *,
    variant: str = "1h_ema200",
    mode: str = "paper",
    state_path: str | None = None,
    initial_capital: float = 10000.0,
    mainnet: bool = False,
    poll_seconds: float = 60.0,
) -> int:
    """Run live/paper auto-trading loop for Ross Cameron 1H EMA200 or 15m In-Play Scanner."""
    from src.execution.bybit_broker import BybitLiveBroker

    resolved_state = Path(
        state_path
        or (
            "logs/ross_1h_state.json"
            if variant == "1h_ema200"
            else "logs/ross_scanner_state.json"
        )
    )
    broker: BybitLiveBroker | None = None
    if mode == "live":
        api_key = os.getenv("BYBIT_API_KEY", "").strip()
        api_secret = os.getenv("BYBIT_API_SECRET", "").strip()
        if not api_key or not api_secret:
            logger.error("BYBIT_API_KEY and BYBIT_API_SECRET are required for live/demo Ross Cameron mode.")
            return 1
        base_url = os.getenv("BYBIT_BASE_URL", "").strip() or None
        testnet = (not mainnet) and (base_url is None or "testnet" in (base_url or "").lower())
        cfg = AppConfig()
        broker = BybitLiveBroker(cfg, api_key=api_key, api_secret=api_secret, testnet=testnet, base_url=base_url)
        try:
            bal = await broker.get_wallet_balance()
            acct = ((bal.get("list") or [{}])[0]) if isinstance(bal.get("list"), list) else {}
            eq = float(acct.get("totalEquity") or 0.0)
            if eq > 0.0:
                initial_capital = eq
        except Exception as exc:
            logger.warning("Could not fetch initial Bybit balance: %s", exc)

    engine = RossCameronPortfolioEngine(
        variant=variant,
        mode=mode,
        state_path=resolved_state,
        initial_capital=initial_capital,
    )
    interval = "60" if variant == "1h_ema200" else "15"
    logger.info(
        "Started Ross Cameron Bot | variant=%s mode=%s interval=%sm state=%s equity=$%.2f",
        variant,
        mode,
        interval,
        resolved_state,
        engine.cash,
    )
    engine.save_state()

    try:
        while True:
            symbols = (
                list(TOPDOWN_SCAN_UNIVERSE)
                if variant == "1h_ema200"
                else scan_in_play_bybit_symbols(top_n=12)
            )
            # Always include symbols with currently open positions so SL/TP is monitored
            for open_sym in list(engine.positions.keys()):
                if open_sym not in symbols:
                    symbols.append(open_sym)

            prices: dict[str, float] = {}
            for sym in symbols:
                try:
                    candles = fetch_bybit_klines_simple(sym, interval, limit=220)
                except Exception as exc:
                    logger.warning("Kline fetch failed for %s: %s", sym, exc)
                    await asyncio.sleep(0.3)
                    continue
                if not candles:
                    continue
                prices[sym] = candles[-1].close

                if sym not in engine.positions and len(engine.positions) < engine.max_open_positions:
                    sig = (
                        detect_ross_4step_signal(sym, candles, rr_target=3.0, ema200_filter=True)
                        if variant == "1h_ema200"
                        else detect_momentum_pullback_signal(sym, candles, rr_target=2.5, vol_surge_mult=2.5)
                    )
                    if sig is not None:
                        pos = engine.open_position(sig)
                        if pos is not None:
                            logger.info(
                                "[ROSS ENTRY] %s %s qty=%s entry=%.4f sl=%.4f tp=%.4f (%s)",
                                sig.symbol,
                                sig.side,
                                pos["qty"],
                                sig.entry,
                                sig.sl,
                                sig.tp,
                                sig.reason,
                            )
                            if broker is not None:
                                try:
                                    if sig.symbol not in broker.config.symbols:
                                        broker.config.symbols[sig.symbol] = SymbolConfig(symbol=sig.symbol)
                                    await broker.place_order(
                                        OrderIntent(
                                            symbol=sig.symbol,
                                            side=Side.LONG if sig.side == "LONG" else Side.SHORT,
                                            action=OrderAction.OPEN_LAYER,
                                            qty=pos["qty"],
                                            is_maker=False,
                                            reason=sig.reason,
                                        ),
                                        reduce_only=False,
                                    )
                                except Exception as exc:
                                    logger.error("Bybit entry order failed for %s: %s", sig.symbol, exc)
                await asyncio.sleep(0.25)

            closed = engine.check_exits(prices)
            for tr in closed:
                logger.info(
                    "[ROSS EXIT] %s %s %s qty=%s px=%.4f pnl=$%+.2f",
                    tr["symbol"],
                    tr["side"],
                    tr["action"],
                    tr["qty"],
                    tr["price"],
                    tr["realized_pnl"],
                )
                if broker is not None:
                    try:
                        if tr["symbol"] not in broker.config.symbols:
                            broker.config.symbols[tr["symbol"]] = SymbolConfig(symbol=tr["symbol"])
                        await broker.place_order(
                            OrderIntent(
                                symbol=tr["symbol"],
                                side=Side.LONG if tr["side"] == "LONG" else Side.SHORT,
                                action=OrderAction.CLOSE_TP,
                                qty=tr["qty"],
                                is_maker=False,
                                reason=tr["reason"],
                            ),
                            reduce_only=True,
                        )
                    except Exception as exc:
                        logger.error("Bybit exit order failed for %s: %s", tr["symbol"], exc)

            engine.save_state()
            await asyncio.sleep(poll_seconds)
    finally:
        if broker is not None:
            await broker.close()
    return 0
