"""Edge measurement for the hedge-martingale strategy.

A martingale ladder with a take-profit near the average price wins ~99% of
cycles on ANY price path, including a pure random walk with zero edge. Its
win rate and in-sample return therefore say nothing about whether it has an
edge. This tool measures the edge directly, before any parameter is changed:

1. ``variance_ratios``: Lo-MacKinlay variance ratio per horizon. VR < 1 means
   mean reversion (what a DCA ladder needs), VR > 1 means trending.
2. ``signal_study``: for every Layer-1 trigger, does price reach the TP before
   falling D% more often than a random entry at a random bar of the same
   period? Also the max-adverse-excursion (MAE) distribution that decides how
   deep the ladder / stop must be.
3. ``null_model_test``: runs the real backtest engine on the real data and on
   sign-flipped surrogates (same volatility and volatility clustering, no
   drift and no autocorrelation). Edge = real result minus the null spread.
   With ``block_minutes`` > 1 the flip is done per block, which keeps the
   structure inside a block and removes only longer-horizon drift.
4. ``ev_decomposition``: where a backtest's P&L comes from (TP by layer,
   partial unwinds, liquidations / circuit breaker, fees, funding).

Usage (needs exchange access, so run it on your own PC)::

    python -m src.analysis.edge --config config/settings_sweep_aggressive.yaml \\
        --fetch --days 365 --null-runs 4 --output reports/edge_365d.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.backtest.engine import HedgeBacktestEngine, _precompute_tf, _regime_at_1h_index
from src.data.synthetic import resample_candles
from src.models import AppConfig, BacktestResult, Candle, MarketRegime, OrderAction

logger = logging.getLogger(__name__)

MINUTE_MS = 60_000
DAY_MS = 86_400_000


# ---------------------------------------------------------------------------
# 1. Variance ratio
# ---------------------------------------------------------------------------
def variance_ratio(log_prices: np.ndarray, q: int) -> tuple[float, float]:
    """Lo-MacKinlay (1988) overlapping variance ratio and its heteroskedasticity-robust z.

    Returns (VR, z). VR = 1 for a random walk, < 1 for mean reversion.
    """
    p = np.asarray(log_prices, dtype=np.float64)
    r = np.diff(p)
    n = len(r)
    if q < 2 or n <= 2 * q:
        return float("nan"), float("nan")
    mu = r.mean()
    dev = r - mu
    ss = float(np.sum(dev**2))
    if ss <= 0.0:
        return float("nan"), float("nan")
    var1 = ss / (n - 1)
    rq = p[q:] - p[:-q]
    m = q * (n - q + 1) * (1.0 - q / n)
    varq = float(np.sum((rq - q * mu) ** 2)) / m
    vr = varq / var1
    d2 = dev**2
    theta = 0.0
    for j in range(1, q):
        delta = n * float(np.sum(d2[j:] * d2[:-j])) / (ss**2)
        theta += (2.0 * (q - j) / q) ** 2 * delta
    z = math.sqrt(n) * (vr - 1.0) / math.sqrt(theta) if theta > 0 else float("nan")
    return float(vr), float(z)


def variance_ratios(
    candles_1m: list[Candle],
    base_minutes: int = 5,
    horizons_minutes: tuple[int, ...] = (15, 60, 240, 1440),
) -> dict[str, Any]:
    """Variance ratios of ``base_minutes`` returns over several horizons, whole period and monthly."""
    bars = resample_candles(candles_1m, base_minutes)
    if len(bars) < 10:
        return {}
    lp = np.log(np.array([b.close for b in bars], dtype=np.float64))
    ts = np.array([b.timestamp for b in bars], dtype=np.int64)
    out: dict[str, Any] = {"base_minutes": base_minutes, "whole": {}, "monthly": []}
    for h in horizons_minutes:
        q = max(2, h // base_minutes)
        vr, z = variance_ratio(lp, q)
        out["whole"][f"{h}m"] = {"vr": vr, "z": z}
    month = 30 * DAY_MS
    start = int(ts[0])
    while start < ts[-1]:
        lo, hi = np.searchsorted(ts, [start, start + month])
        row: dict[str, Any] = {"start_ms": start}
        for h in horizons_minutes:
            if h > 240:
                continue
            q = max(2, h // base_minutes)
            vr, z = variance_ratio(lp[lo:hi], q)
            row[f"{h}m"] = {"vr": vr, "z": z}
        out["monthly"].append(row)
        start += month
    return out


# ---------------------------------------------------------------------------
# 2. Layer-1 signal study
# ---------------------------------------------------------------------------
def _l1_signals(candles_1m: list[Candle], cfg: AppConfig) -> list[tuple[int, str, float]]:
    """Every 5m bar close where the strategy's Layer-1 rule fires: (close_ms, side, price).

    Mirrors AdaptiveHedgeMartingaleStrategy's L1 trigger and the 1h regime filter
    (structure / squeeze / vol filters are ignored: they only scale size or are off).
    """
    p = cfg.strategy
    tf5 = _precompute_tf(resample_candles(candles_1m, 5), 5, p)
    tf1h = _precompute_tf(resample_candles(candles_1m, 60), 60, p)
    out: list[tuple[int, str, float]] = []
    for i, snap in enumerate(tf5.snapshots):
        if snap is None or snap.atr <= 0.0:
            continue
        t = tf5.close_times[i]
        j = bisect.bisect_right(tf1h.close_times, t) - 1
        regime = _regime_at_1h_index(tf1h, j, p)
        close = tf5.candles[i].close
        if regime != MarketRegime.DOWNTREND:
            if close <= snap.ema_fast - p.entry_atr_mult * snap.atr and snap.rsi <= p.rsi_oversold:
                out.append((t, "LONG", close))
        if regime != MarketRegime.UPTREND:
            if close >= snap.ema_fast + p.entry_atr_mult * snap.atr and snap.rsi >= p.rsi_overbought:
                out.append((t, "SHORT", close))
    return out


def _excursions(
    ts: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    t0: int,
    side: str,
    entry: float,
    tp_pct: float,
    max_bars: int,
) -> tuple[bool, float, int]:
    """(tp_hit, MAE before TP or window end as a fraction, index where the cycle ends)."""
    start = int(np.searchsorted(ts, t0, side="right"))
    end = min(start + max_bars, len(ts))
    if start >= end:
        return False, 0.0, start
    if side == "LONG":
        target = entry * (1.0 + tp_pct)
        hits = np.nonzero(hi[start:end] >= target)[0]
        stop = start + int(hits[0]) if len(hits) else end
        worst = float(lo[start : stop + 1 if len(hits) else end].min())
        mae = max(0.0, (entry - worst) / entry)
    else:
        target = entry * (1.0 - tp_pct)
        hits = np.nonzero(lo[start:end] <= target)[0]
        stop = start + int(hits[0]) if len(hits) else end
        worst = float(hi[start : stop + 1 if len(hits) else end].max())
        mae = max(0.0, (worst - entry) / entry)
    return bool(len(hits)), mae, stop


def _tp_before_drawdown(rows: list[tuple[bool, float]], d: float) -> tuple[float, int]:
    """Share of cycles that reach the TP without first falling ``d``."""
    n = len(rows)
    if n == 0:
        return float("nan"), 0
    ok = sum(1 for hit, mae in rows if hit and mae < d)
    return ok / n, n


def signal_study(
    candles_1m: list[Candle],
    cfg: AppConfig,
    drawdowns: tuple[float, ...] = (0.005, 0.01, 0.02, 0.035, 0.05, 0.08),
    max_hold_days: float = 7.0,
    random_mult: int = 3,
    seed: int = 7,
) -> dict[str, Any]:
    """Compare the L1 signal against random entries on the same data.

    For each drawdown D it reports P(TP reached before an adverse move of D):
    for the signal, for random entries, and the driftless random-walk value
    D / (D + TP). Cycles do not overlap per side (a new one starts only after the
    previous reached its TP or timed out), like the live leg.
    """
    tp = float(cfg.strategy.tp_light_maker_pct)
    ordered = resample_candles(candles_1m, 1)
    ts = np.array([c.timestamp for c in ordered], dtype=np.int64)
    hi = np.array([c.high for c in ordered], dtype=np.float64)
    lo = np.array([c.low for c in ordered], dtype=np.float64)
    cl = np.array([c.close for c in ordered], dtype=np.float64)
    max_bars = int(max_hold_days * 1440)

    def run(entries: list[tuple[int, str, float]]) -> dict[str, list[tuple[bool, float]]]:
        res: dict[str, list[tuple[bool, float]]] = {"LONG": [], "SHORT": []}
        busy_until = {"LONG": -1, "SHORT": -1}
        for t0, side, px in entries:
            if t0 <= busy_until[side]:
                continue
            hit, mae, stop = _excursions(ts, hi, lo, t0, side, px, tp, max_bars)
            res[side].append((hit, mae))
            busy_until[side] = int(ts[min(stop, len(ts) - 1)])
        return res

    signals = _l1_signals(candles_1m, cfg)
    sig = run(signals)

    rng = np.random.default_rng(seed)
    warm = min(len(ts) - 1, 300 * 5)
    n_rand = max(50, random_mult * len(signals))
    idx = np.sort(rng.integers(warm, max(warm + 1, len(ts) - 1), size=n_rand))
    rand_entries = [
        (int(ts[i]), "LONG" if rng.random() < 0.5 else "SHORT", float(cl[i])) for i in idx
    ]
    rnd = run(rand_entries)

    out: dict[str, Any] = {"tp_pct": tp, "max_hold_days": max_hold_days, "sides": {}}
    for side in ("LONG", "SHORT"):
        s_rows, r_rows = sig[side], rnd[side]
        table = []
        for d in drawdowns:
            ps, n_s = _tp_before_drawdown(s_rows, d)
            pr, n_r = _tp_before_drawdown(r_rows, d)
            se = math.sqrt(max(pr * (1 - pr), 1e-12) * (1.0 / max(n_s, 1) + 1.0 / max(n_r, 1)))
            table.append(
                {
                    "drawdown": d,
                    "signal": ps,
                    "random_entry": pr,
                    "random_walk": d / (d + tp),
                    "z_signal_vs_random": (ps - pr) / se if n_s and n_r else float("nan"),
                }
            )
        maes = np.array([m for _, m in s_rows]) if s_rows else np.zeros(0)
        out["sides"][side] = {
            "cycles": len(s_rows),
            "random_cycles": len(r_rows),
            "tp_hit_rate": float(np.mean([h for h, _ in s_rows])) if s_rows else float("nan"),
            "tp_before_drawdown": table,
            "mae_quantiles": {
                f"p{int(q * 1000) / 10:g}": float(np.quantile(maes, q)) if len(maes) else float("nan")
                for q in (0.5, 0.9, 0.95, 0.99, 0.995, 0.999)
            },
        }
    return out


# ---------------------------------------------------------------------------
# 3. Null model (sign-flipped surrogates through the real engine)
# ---------------------------------------------------------------------------
def sign_flip_surrogates(
    candles_by_symbol: dict[str, list[Candle]],
    seed: int,
    block_minutes: int = 1,
) -> dict[str, list[Candle]]:
    """Flip the sign of log returns per block, using the same signs for every symbol.

    Keeps each bar's range and the volatility clustering and the cross-symbol
    correlation; removes drift (and, for block_minutes=1, all autocorrelation).
    """
    rng = np.random.default_rng(seed)
    block_ms = max(1, block_minutes) * MINUTE_MS
    signs: dict[int, float] = {}
    out: dict[str, list[Candle]] = {}
    for sym, raw in candles_by_symbol.items():
        bars = resample_candles(raw, 1)
        if not bars:
            out[sym] = []
            continue
        new: list[Candle] = []
        prev_real_close = bars[0].open
        prev_new_close = bars[0].open
        for b in bars:
            key = b.timestamp // block_ms
            s = signs.get(key)
            if s is None:
                s = 1.0 if rng.random() < 0.5 else -1.0
                signs[key] = s
            o = prev_new_close * math.exp(s * math.log(b.open / prev_real_close))
            if s > 0:
                h = o * b.high / b.open
                lw = o * b.low / b.open
            else:
                h = o * b.open / b.low
                lw = o * b.open / b.high
            c = o * math.exp(s * math.log(b.close / b.open))
            new.append(Candle(timestamp=b.timestamp, open=o, high=h, low=lw, close=c, volume=b.volume))
            prev_real_close = b.close
            prev_new_close = c
        out[sym] = new
    return out


def _summary(res: BacktestResult) -> dict[str, float]:
    injected = res.total_capital_injected or res.initial_capital
    profit = res.final_equity + res.vault_swept_total - injected
    return {
        "return_pct": res.total_return_pct,
        "profit_vs_injected": profit,
        "mdd_pct": res.max_drawdown_pct,
        "blowups": float(res.blowup_count),
        "liquidations": float(res.liquidations),
        "circuit_breakers": float(res.circuit_breakers),
        "closing_trades": float(res.closing_trades),
        "fees": res.total_fees_paid,
        "funding": res.total_funding_paid,
    }


def null_model_test(
    cfg: AppConfig,
    candles: dict[str, list[Candle]],
    funding: dict[str, list[dict[str, Any]]] | None,
    n_null: int = 4,
    block_minutes: int = 1,
    seed: int = 11,
    real: BacktestResult | None = None,
) -> dict[str, Any]:
    """Backtest real data and ``n_null`` surrogates; return both and the real result's rank."""
    engine = HedgeBacktestEngine(cfg)
    if real is None:
        real = engine.run(candles, funding)
    nulls = []
    for k in range(n_null):
        surrogate = sign_flip_surrogates(candles, seed + k, block_minutes)
        nulls.append(_summary(HedgeBacktestEngine(cfg).run(surrogate, funding)))
    real_s = _summary(real)
    null_profits = np.array([n["profit_vs_injected"] for n in nulls]) if nulls else np.zeros(0)
    return {
        "block_minutes": block_minutes,
        "real": real_s,
        "null": nulls,
        "null_profit_mean": float(null_profits.mean()) if len(null_profits) else float("nan"),
        "null_profit_std": float(null_profits.std(ddof=1)) if len(null_profits) > 1 else float("nan"),
        "real_beats_null_share": float(np.mean(real_s["profit_vs_injected"] > null_profits))
        if len(null_profits)
        else float("nan"),
    }


# ---------------------------------------------------------------------------
# 4. EV decomposition
# ---------------------------------------------------------------------------
def ev_decomposition(res: BacktestResult) -> dict[str, Any]:
    """Split realized P&L by exit type and TP layer; fees and funding separately."""
    by_action: dict[str, dict[str, float]] = {}
    tp_by_layer: dict[int, dict[str, float]] = {}
    for t in res.trades:
        if t.action == OrderAction.OPEN_LAYER:
            continue
        a = by_action.setdefault(t.action.value, {"count": 0.0, "pnl": 0.0, "fees": 0.0})
        a["count"] += 1
        a["pnl"] += t.realized_pnl
        a["fees"] += t.fee
        if t.action == OrderAction.CLOSE_TP:
            row = tp_by_layer.setdefault(t.layer, {"count": 0.0, "pnl": 0.0})
            row["count"] += 1
            row["pnl"] += t.realized_pnl
    open_fees = sum(t.fee for t in res.trades if t.action == OrderAction.OPEN_LAYER)
    return {
        "by_exit": by_action,
        "tp_by_layer": {str(k): v for k, v in sorted(tp_by_layer.items())},
        "entry_fees": open_fees,
        "total_fees": res.total_fees_paid,
        "total_funding": res.total_funding_paid,
        "note": "realized_pnl is gross of fees; funding is booked separately",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _load_or_fetch(args: argparse.Namespace, symbols: list[str]) -> tuple[dict, dict]:
    from src.data.bybit_fetcher import BybitDataFetcher

    candles: dict[str, list[Candle]] = {}
    funding: dict[str, list[dict[str, Any]]] = {}
    if args.csv:
        with BybitDataFetcher(testnet=False) as loader:
            for spec in args.csv:
                sym, _, path = spec.partition("=")
                candles[sym.strip()] = loader.load_candles_csv(sym.strip(), "1m", path=path.strip())
        for spec in args.funding_json or []:
            sym, _, path = spec.partition("=")
            funding[sym.strip()] = json.loads(Path(path.strip()).read_text(encoding="utf-8"))
        return candles, funding
    if not args.fetch:
        raise SystemExit("Give --fetch --days N, or --csv SYMBOL=path")
    from src.models import utc_now_ms

    end_ms = utc_now_ms()
    start_ms = end_ms - int(args.days * DAY_MS)
    cache = Path("data_cache")
    cache.mkdir(exist_ok=True)
    with BybitDataFetcher(testnet=False, graceful_fallback=False) as fetcher:
        for sym in symbols:
            candles[sym] = [
                c for c in fetcher.fetch_klines(sym, "1m", start_ms, end_ms, use_cache=True)
                if start_ms <= c.timestamp <= end_ms
            ]
            funding[sym] = fetcher.fetch_funding_history(sym, start_ms, end_ms)
            (cache / f"{sym}_funding.json").write_text(json.dumps(funding[sym]), encoding="utf-8")
    return candles, funding


def main() -> None:  # pragma: no cover - CLI glue
    ap = argparse.ArgumentParser(description="Measure the strategy's edge against null models")
    ap.add_argument("--config", default="config/settings_sweep_aggressive.yaml")
    ap.add_argument("--csv", action="append", help="SYMBOL=path to 1m OHLCV CSV (repeatable)")
    ap.add_argument("--funding-json", action="append", help="SYMBOL=path to funding JSON")
    ap.add_argument("--fetch", action="store_true", help="Download 1m history + funding from Bybit")
    ap.add_argument("--days", type=float, default=365.0)
    ap.add_argument("--null-runs", type=int, default=4, help="Surrogate backtests per null model")
    ap.add_argument("--skip-null", action="store_true", help="Skip the (slow) null-model backtests")
    ap.add_argument("--output", default="reports/edge.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = AppConfig.from_yaml(args.config)
    symbols = list(cfg.symbols)
    candles, funding = _load_or_fetch(args, symbols)
    report: dict[str, Any] = {"config": args.config, "symbols": {}}
    for sym in symbols:
        if not candles.get(sym):
            continue
        logger.info("%s: %d 1m bars, measuring variance ratios and L1 signal", sym, len(candles[sym]))
        report["symbols"][sym] = {
            "bars_1m": len(candles[sym]),
            "variance_ratio": variance_ratios(candles[sym]),
            "signal": signal_study(candles[sym], cfg),
        }

    logger.info("Backtesting real data (fill_model=%s)", cfg.backtest.fill_model)
    real = HedgeBacktestEngine(cfg).run(candles, funding)
    report["backtest_real"] = _summary(real)
    report["ev_decomposition"] = ev_decomposition(real)
    if not args.skip_null:
        for block in (1, 1440):
            logger.info("Null model: %d surrogates, sign-flip block %d min", args.null_runs, block)
            report[f"null_block_{block}m"] = null_model_test(
                cfg, candles, funding, args.null_runs, block, real=real
            )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    logger.info("Wrote %s", out)


if __name__ == "__main__":  # pragma: no cover
    main()
