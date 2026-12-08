"""Year-by-year paired comparison of config variants, on real data and on null surrogates.

Question it answers: does a config change (e.g. a lower sweep target) improve
results because it exploits something real in prices, or does it only reshape
risk? Each calendar year is an independent fresh start ($1,000 bullet). Every
variant runs on the real year and on sign-flipped surrogates of that year
(same volatility, no drift / autocorrelation). If the variant's gain over the
baseline is the same on the surrogates, it is a risk/sizing effect, not an edge.

Usage::

    python -m src.analysis.compare_variants --output reports/variants.json
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.analysis.edge import sign_flip_surrogates
from src.analysis.edge_search import DATA_START, HOLDOUT_END, SYMBOLS, load_1m
from src.backtest.engine import HedgeBacktestEngine
from src.data.binance_vision import BASE as BV_BASE
from src.data.binance_vision import _download_zip_csv, months, parse_funding
from src.models import AppConfig, Candle

logger = logging.getLogger(__name__)


def _set(path: str, value: Any) -> Callable[[AppConfig], None]:
    def apply(cfg: AppConfig) -> None:
        obj: Any = cfg
        parts = path.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        setattr(obj, parts[-1], value)

    return apply


VARIANTS: dict[str, list[Callable[[AppConfig], None]]] = {
    "baseline": [],
    "sweep_1300": [_set("risk.profit_sweep.sweep_target", 1300.0)],
    "unwind_from_L2": [_set("strategy.partial_unwind_min_opp_layer", 2)],
}


def load_funding(symbol: str, start: str, end: str, cache_dir: Path) -> list[dict[str, Any]]:
    path = cache_dir / f"{symbol}_{start}_{end}_funding.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows: dict[int, dict[str, Any]] = {}
    for ym in months(start, end):
        url = f"{BV_BASE}/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
        try:
            for f in parse_funding(_download_zip_csv(url), symbol):
                rows[f["timestamp_ms"]] = f
        except Exception as exc:  # pragma: no cover - network
            logger.warning("no funding %s %s: %s", symbol, ym, exc)
    out = [rows[t] for t in sorted(rows)]
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


def to_candles(df: pd.DataFrame) -> list[Candle]:
    ts = pd.DatetimeIndex(df.index).as_unit("ms").asi8
    o, h, lo, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    return [
        Candle(timestamp=int(ts[i]), open=float(o[i]), high=float(h[i]), low=float(lo[i]), close=float(c[i]), volume=0.0)
        for i in range(len(ts))
    ]


def run_one(cfg: AppConfig, candles: dict[str, list[Candle]], funding: dict[str, list[dict]]) -> dict[str, float]:
    res = HedgeBacktestEngine(cfg).run(candles, funding)
    return {
        "profit": res.final_equity - res.initial_capital,
        "mdd_pct": res.max_drawdown_pct,
        "blowups": float(res.blowup_count),
        "fees": res.total_fees_paid,
        "vault": res.vault_swept_total,
    }


def paired(rows: list[dict[str, Any]], variant: str, key: str) -> dict[str, float]:
    d = np.array([r[variant][key] - r["baseline"][key] for r in rows])
    if len(d) < 2:
        return {"mean_diff": float(d.mean()) if len(d) else float("nan"), "t": float("nan"), "n": len(d)}
    sd = d.std(ddof=1)
    return {"mean_diff": float(d.mean()), "t": float(d.mean() / (sd / math.sqrt(len(d)))) if sd > 0 else float("nan"), "n": len(d)}


def main() -> None:  # pragma: no cover - CLI glue
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config/settings_sweep_aggressive.yaml")
    ap.add_argument("--cache-dir", default="data_cache/binance")
    ap.add_argument("--null-runs", type=int, default=2)
    ap.add_argument("--output", default="reports/variants.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    base_cfg = AppConfig.from_yaml(args.config)
    cache = Path(args.cache_dir)
    frames = {s: load_1m(s, DATA_START, HOLDOUT_END, cache) for s in SYMBOLS}
    funding_all = {s: load_funding(s, DATA_START, HOLDOUT_END, cache) for s in SYMBOLS}
    years = sorted(set(frames[SYMBOLS[0]].index.year))

    real_rows, null_rows = [], []
    for y in years:
        lo = pd.Timestamp(f"{y}-01-01", tz="UTC")
        hi = pd.Timestamp(f"{y + 1}-01-01", tz="UTC")
        candles = {s: to_candles(f[(f.index >= lo) & (f.index < hi)]) for s, f in frames.items()}
        lo_ms, hi_ms = int(lo.timestamp() * 1000), int(hi.timestamp() * 1000)
        funding = {s: [r for r in v if lo_ms <= r["timestamp_ms"] < hi_ms] for s, v in funding_all.items()}
        surrogates = [sign_flip_surrogates(candles, seed=100 * y + k) for k in range(args.null_runs)]
        row: dict[str, Any] = {"year": y}
        nrows: list[dict[str, Any]] = [{"year": y, "seed": k} for k in range(args.null_runs)]
        for name, edits in VARIANTS.items():
            cfg = copy.deepcopy(base_cfg)
            for e in edits:
                e(cfg)
            row[name] = run_one(cfg, candles, funding)
            for k, sur in enumerate(surrogates):
                nrows[k][name] = run_one(cfg, sur, funding)
            logger.info("%d %s real profit %.0f", y, name, row[name]["profit"])
        real_rows.append(row)
        null_rows.extend(nrows)

    summary = {}
    for name in VARIANTS:
        if name == "baseline":
            continue
        summary[name] = {
            "real": {k: paired(real_rows, name, k) for k in ("profit", "mdd_pct", "blowups")},
            "null": {k: paired(null_rows, name, k) for k in ("profit", "mdd_pct", "blowups")},
        }
    report = {"config": args.config, "variants": list(VARIANTS), "summary": summary, "real": real_rows, "null": null_rows}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    logger.info("Wrote %s", out)


if __name__ == "__main__":  # pragma: no cover
    main()
