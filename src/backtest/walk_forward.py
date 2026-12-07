"""Walk-forward (out-of-sample) validation for strategy presets.

The presets in ``config/`` were tuned and scored on the same one-year window,
so their headline numbers are in-sample. This tool answers the question that
matters for live money: if we had picked the best preset using only the data
available at the time, how would it have done on the NEXT, unseen window?

For every fold it
1. backtests each candidate config on the training window,
2. picks the best by a risk-adjusted score (return / max drawdown),
3. runs only that winner on the following test window (with warm indicators).

The out-of-sample (OOS) results are chained together and compared with the
in-sample numbers, so the size of the overfitting gap is visible.

Usage::

    python -m src.backtest.walk_forward \\
        --config config/settings_5m_active.yaml --config config/settings_sweep_active.yaml \\
        --fetch --days 365 --train-days 90 --test-days 30
    # or with your own 1m CSVs (timestamp,open,high,low,close,volume):
    python -m src.backtest.walk_forward --config config/settings_5m_active.yaml \\
        --csv BTCUSDT=data/BTCUSDT_1m.csv --csv ETHUSDT=data/ETHUSDT_1m.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.backtest.engine import HedgeBacktestEngine
from src.models import AppConfig, BacktestResult, Candle

logger = logging.getLogger(__name__)

DAY_MS = 86_400_000


@dataclass
class Fold:
    train_start: int
    train_end: int
    test_start: int
    test_end: int


@dataclass
class FoldResult:
    fold: int
    test_start: int
    test_end: int
    chosen: str
    in_sample_return_pct: float
    in_sample_mdd_pct: float
    oos_return_pct: float
    oos_mdd_pct: float
    oos_win_rate_pct: float
    oos_circuit_breakers: int
    oos_liquidations: int
    all_oos_returns: dict[str, float] = field(default_factory=dict)


@dataclass
class WalkForwardReport:
    folds: list[FoldResult]
    oos_compounded_return_pct: float
    oos_worst_mdd_pct: float
    in_sample_avg_return_pct: float
    oos_avg_return_pct: float
    fill_model: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_folds(
    start_ms: int,
    end_ms: int,
    train_days: float,
    test_days: float,
    step_days: float | None = None,
) -> list[Fold]:
    """Rolling train/test windows. Each test window directly follows its train window."""
    if train_days <= 0 or test_days <= 0:
        raise ValueError("train_days and test_days must be positive")
    train_ms = int(train_days * DAY_MS)
    test_ms = int(test_days * DAY_MS)
    step_ms = int((step_days if step_days is not None else test_days) * DAY_MS)
    folds: list[Fold] = []
    t = start_ms
    while t + train_ms + test_ms <= end_ms:
        folds.append(Fold(t, t + train_ms, t + train_ms, t + train_ms + test_ms))
        t += step_ms
    return folds


def _slice(
    candles_by_symbol: dict[str, list[Candle]],
    funding_by_symbol: dict[str, list[dict[str, Any]]] | None,
    start_ms: int,
    end_ms: int,
) -> tuple[dict[str, list[Candle]], dict[str, list[dict[str, Any]]]]:
    candles = {
        s: [c for c in cs if start_ms <= c.timestamp < end_ms] for s, cs in candles_by_symbol.items()
    }
    funding = {
        s: [f for f in fs if start_ms <= int(f["timestamp_ms"]) < end_ms]
        for s, fs in (funding_by_symbol or {}).items()
    }
    return {s: cs for s, cs in candles.items() if cs}, funding


def score(result: BacktestResult) -> float:
    """Risk-adjusted selection score: return% / max(drawdown%, 1)."""
    return result.total_return_pct / max(result.max_drawdown_pct, 1.0)


def _run(
    config: AppConfig,
    candles: dict[str, list[Candle]],
    funding: dict[str, list[dict[str, Any]]],
    trade_start_ms: int | None = None,
) -> BacktestResult:
    usable = {s: cs for s, cs in candles.items() if s in config.symbols}
    return HedgeBacktestEngine(config).run(usable, funding_by_symbol=funding, trade_start_ms=trade_start_ms)


def run_walk_forward(
    candidates: dict[str, AppConfig],
    candles_by_symbol: dict[str, list[Candle]],
    funding_by_symbol: dict[str, list[dict[str, Any]]] | None = None,
    train_days: float = 90.0,
    test_days: float = 30.0,
    warmup_days: float = 10.0,
    step_days: float | None = None,
) -> WalkForwardReport:
    """Select on each train window, evaluate the pick on the next unseen window."""
    if not candidates:
        raise ValueError("at least one candidate config is required")
    all_ts = [c.timestamp for cs in candles_by_symbol.values() for c in cs]
    if not all_ts:
        raise ValueError("no candles")
    folds = make_folds(min(all_ts), max(all_ts) + 1, train_days, test_days, step_days)
    if not folds:
        raise ValueError("not enough data for one train+test fold")

    warmup_ms = int(warmup_days * DAY_MS)
    results: list[FoldResult] = []
    for i, fold in enumerate(folds, start=1):
        train_c, train_f = _slice(candles_by_symbol, funding_by_symbol, fold.train_start, fold.train_end)
        in_sample = {name: _run(cfg, train_c, train_f) for name, cfg in candidates.items()}
        chosen = max(in_sample, key=lambda n: score(in_sample[n]))

        test_c, test_f = _slice(
            candles_by_symbol, funding_by_symbol, fold.test_start - warmup_ms, fold.test_end
        )
        oos_all = {name: _run(cfg, test_c, test_f, trade_start_ms=fold.test_start) for name, cfg in candidates.items()}
        oos = oos_all[chosen]
        results.append(
            FoldResult(
                fold=i,
                test_start=fold.test_start,
                test_end=fold.test_end,
                chosen=chosen,
                in_sample_return_pct=in_sample[chosen].total_return_pct,
                in_sample_mdd_pct=in_sample[chosen].max_drawdown_pct,
                oos_return_pct=oos.total_return_pct,
                oos_mdd_pct=oos.max_drawdown_pct,
                oos_win_rate_pct=oos.win_rate_pct,
                oos_circuit_breakers=oos.circuit_breakers,
                oos_liquidations=oos.liquidations,
                all_oos_returns={n: r.total_return_pct for n, r in oos_all.items()},
            )
        )
        logger.info(
            "Fold %d: chose %s | IS %+.2f%% (MDD %.2f%%) -> OOS %+.2f%% (MDD %.2f%%)",
            i, chosen, results[-1].in_sample_return_pct, results[-1].in_sample_mdd_pct,
            oos.total_return_pct, oos.max_drawdown_pct,
        )

    growth = 1.0
    for r in results:
        growth *= 1.0 + r.oos_return_pct / 100.0
    fill_models = {cfg.backtest.fill_model for cfg in candidates.values()}
    return WalkForwardReport(
        folds=results,
        oos_compounded_return_pct=(growth - 1.0) * 100.0,
        oos_worst_mdd_pct=max(r.oos_mdd_pct for r in results),
        in_sample_avg_return_pct=sum(r.in_sample_return_pct for r in results) / len(results),
        oos_avg_return_pct=sum(r.oos_return_pct for r in results) / len(results),
        fill_model="/".join(sorted(fill_models)),
    )


def format_walk_forward(report: WalkForwardReport, train_days: float, test_days: float) -> str:
    from datetime import datetime, timezone

    def d(ms: int) -> str:
        return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")

    lines = [
        f"Walk-forward: train {train_days:g}d -> test {test_days:g}d, fill model={report.fill_model}",
        f"{'#':>3} {'test window':<23} {'chosen':<28} {'IS ret':>8} {'OOS ret':>8} {'OOS MDD':>8} {'CB':>3}",
    ]
    for r in report.folds:
        lines.append(
            f"{r.fold:>3} {d(r.test_start)}~{d(r.test_end):<12} {r.chosen[:28]:<28} "
            f"{r.in_sample_return_pct:>+7.2f}% {r.oos_return_pct:>+7.2f}% {r.oos_mdd_pct:>7.2f}% {r.oos_circuit_breakers:>3}"
        )
    lines += [
        f"In-sample avg return / fold : {report.in_sample_avg_return_pct:+.2f}%",
        f"Out-of-sample avg / fold    : {report.oos_avg_return_pct:+.2f}%",
        f"OOS compounded return       : {report.oos_compounded_return_pct:+.2f}%",
        f"Worst OOS max drawdown      : {report.oos_worst_mdd_pct:.2f}%",
    ]
    return "\n".join(lines)


def _load_inputs(args: argparse.Namespace, symbols: list[str]) -> tuple[dict, dict]:
    candles: dict[str, list[Candle]] = {}
    funding: dict[str, list[dict[str, Any]]] = {}
    if args.csv:
        from src.data.bybit_fetcher import BybitDataFetcher

        loader = BybitDataFetcher(testnet=False)
        try:
            for spec in args.csv:
                sym, _, path = spec.partition("=")
                candles[sym.strip()] = loader.load_candles_csv(sym.strip(), "1m", path=path.strip())
        finally:
            loader.close()
        for spec in args.funding_csv or []:
            sym, _, path = spec.partition("=")
            rows = json.loads(Path(path.strip()).read_text(encoding="utf-8"))
            funding[sym.strip()] = rows
        return candles, funding

    if args.fetch:
        from src.data.bybit_fetcher import BybitDataFetcher
        from src.models import utc_now_ms

        end_ms = utc_now_ms()
        start_ms = end_ms - int(args.days * DAY_MS)
        with BybitDataFetcher(testnet=False, graceful_fallback=True) as fetcher:
            for sym in symbols:
                candles[sym] = fetcher.fetch_klines(sym, "1m", start_ms, end_ms, use_cache=True)
                funding[sym] = fetcher.fetch_funding_history(sym, start_ms, end_ms)
        return candles, funding

    raise SystemExit("Give --csv SYMBOL=path (repeatable) or --fetch --days N")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Walk-forward out-of-sample validation")
    parser.add_argument("--config", action="append", required=True, help="Candidate YAML (repeatable)")
    parser.add_argument("--csv", action="append", help="SYMBOL=path to 1m OHLCV CSV (repeatable)")
    parser.add_argument("--funding-csv", action="append", help="SYMBOL=path to funding JSON list")
    parser.add_argument("--fetch", action="store_true", help="Download 1m history from Bybit (cached)")
    parser.add_argument("--days", type=float, default=365.0)
    parser.add_argument("--train-days", type=float, default=90.0)
    parser.add_argument("--test-days", type=float, default=30.0)
    parser.add_argument("--step-days", type=float, default=None)
    parser.add_argument("--warmup-days", type=float, default=10.0)
    parser.add_argument(
        "--fill-model", choices=["conservative", "optimistic"], default=None,
        help="Override backtest.fill_model for every candidate",
    )
    parser.add_argument("--output", type=str, default=None, help="Write JSON report here")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    candidates: dict[str, AppConfig] = {}
    for path in args.config:
        cfg = AppConfig.from_yaml(path)
        if args.fill_model:
            cfg.backtest.fill_model = args.fill_model
        candidates[Path(path).stem] = cfg
    symbols = sorted({s for c in candidates.values() for s in c.symbols})
    candles, funding = _load_inputs(args, symbols)

    report = run_walk_forward(
        candidates, candles, funding,
        train_days=args.train_days, test_days=args.test_days,
        warmup_days=args.warmup_days, step_days=args.step_days,
    )
    print(format_walk_forward(report, args.train_days, args.test_days))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
