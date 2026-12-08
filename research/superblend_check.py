"""Independent reproduction of another model's "SuperBlend" claim (verification only, not for merge).

Our reading of the description, FIXED before running (no tuning after results):

* Sleeves (daily, decided at close t, earn day t+1), weights 30 / 25 / 45:
  - squeeze (30%): among coins with 7-day return > 0, long the 3 with the most
    negative 7-day mean funding (crowded shorts in an up-move), equal weight.
  - trend (25%): per coin sign of 20-day return (long/short), vol-targeted to
    40%/yr per coin (cap 2x), equal split over eligible coins.
  - divergence (45%): 14-day return r and 14-day mean funding f. Long if r > 0
    and f < 0, short if r < 0 and f > 0, equal weight over signals (gross 1).
    BTC regime tilt: when BTC is below its 50-day mean, longs are halved; when
    above, shorts are halved.
* Leverage: 1x fixed, and vol-target overlay L = min(Lmax, target / realised
  20-day vol of the 1x blend), targets 60% (Lmax 4) and 80% (Lmax 5), using vol
  known at t-1.
* Costs: 0.055% per unit turnover plus funding (longs pay). Also a 3x cost run.
* Universes:
  - ``survivors12``: 12 large coins that exist today (what the claim used).
  - ``top20_2020``: 20 large perps as of early 2020, including later delisted
    ones (positions end when data ends) -> survivorship check.
* Periods: 2020-01..2024-12 and 2025-01..2026-11 (the claim's "out-of-sample").
* Nulls on the 1x blend (survivors12), 20 runs each:
  - sign_flip: flip each coin-day return sign (same sign across coins), funding kept.
  - funding_shuffle: keep prices, shift each coin's funding series by a random
    circular offset (breaks the funding-price relation, keeps funding levels).
* Intraday risk: per day, worst-case portfolio loss using lows for longs and
  highs for shorts (an upper bound), times the day's leverage.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.binance_vision import _download_zip_csv, months, parse_funding

logger = logging.getLogger("superblend_check")

KL = "https://data.binance.vision/data/futures/um/monthly/klines"
FR = "https://data.binance.vision/data/futures/um/monthly/fundingRate"
START, END = "2020-01", "2026-11"
SURVIVORS12 = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT", "BNBUSDT", "DOGEUSDT",
               "ADAUSDT", "LTCUSDT", "LINKUSDT", "TRXUSDT", "AVAXUSDT", "DOTUSDT"]
TOP20_2020 = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "BCHUSDT", "LTCUSDT", "EOSUSDT", "BNBUSDT",
              "XTZUSDT", "LINKUSDT", "ADAUSDT", "XLMUSDT", "TRXUSDT", "ETCUSDT", "DASHUSDT",
              "XMRUSDT", "NEOUSDT", "ATOMUSDT", "VETUSDT", "ONTUSDT", "IOTAUSDT"]
FEE = 0.00055
MIN_HISTORY = 60
SPLIT = pd.Timestamp("2025-01-01")


def load(symbols: list[str], cache: Path) -> dict[str, pd.DataFrame]:
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ("open", "high", "low", "close", "funding"):
        p = cache / f"{name}.csv"
        if p.exists():
            out[name] = pd.read_csv(p, index_col=0, parse_dates=True)
    if out and all(s in out["close"].columns for s in symbols):
        return {k: v[symbols] for k, v in out.items()}
    data: dict[str, dict[str, pd.Series]] = {k: {} for k in ("open", "high", "low", "close", "funding")}
    for sym in symbols:
        rows: dict[int, list[float]] = {}
        fund: dict[int, float] = {}
        for ym in months(START, END):
            try:
                for r in _download_zip_csv(f"{KL}/{sym}/1d/{sym}-1d-{ym}.zip"):
                    if r[0].strip().isdigit():
                        ts = int(r[0]); ts = ts // 1000 if ts > 10**14 else ts
                        rows[ts] = [float(r[1]), float(r[2]), float(r[3]), float(r[4])]
            except Exception:
                pass
            try:
                for f in parse_funding(_download_zip_csv(f"{FR}/{sym}/{sym}-fundingRate-{ym}.zip"), sym):
                    fund[f["timestamp_ms"]] = fund.get(f["timestamp_ms"], 0.0) + f["funding_rate"]
            except Exception:
                pass
        idx = pd.to_datetime(sorted(rows), unit="ms").normalize()
        arr = np.array([rows[t] for t in sorted(rows)]) if rows else np.zeros((0, 4))
        for j, k in enumerate(("open", "high", "low", "close")):
            data[k][sym] = pd.Series(arr[:, j] if len(arr) else [], index=idx, dtype="float64")
        fs = pd.Series(fund, dtype="float64")
        fs.index = pd.to_datetime(fs.index, unit="ms").floor("D")
        data["funding"][sym] = fs.groupby(level=0).sum()
        logger.info("%s: %d days (%s .. %s)", sym, len(idx), idx.min() if len(idx) else None, idx.max() if len(idx) else None)
    close = pd.DataFrame(data["close"]).sort_index()
    frames = {k: pd.DataFrame(v).reindex(close.index) for k, v in data.items()}
    frames["funding"] = frames["funding"].fillna(0.0)
    for k, v in frames.items():
        prev = out.get(k)
        merged = v if prev is None else prev.combine_first(v)
        merged.to_csv(cache / f"{k}.csv")
    return {k: v[symbols] for k, v in frames.items()}


# --------------------------------------------------------------------------- sleeves
def _eligible(close: pd.DataFrame) -> pd.DataFrame:
    alive = close.notna()
    return (alive.cumsum() >= MIN_HISTORY) & alive


def w_squeeze(close, funding, k=3):
    r7 = close / close.shift(7) - 1
    f7 = funding.rolling(7).mean()
    el = _eligible(close)
    w = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for d in close.index:
        cand = f7.loc[d][(r7.loc[d] > 0) & el.loc[d]].dropna()
        if len(cand):
            pick = cand.sort_values().index[:k]
            w.loc[d, pick] = 1.0 / len(pick)
    return w


def w_trend(close, lookback=20):
    ret = close.pct_change(fill_method=None)
    sig = np.sign(close / close.shift(lookback) - 1)
    vol = ret.rolling(20, min_periods=20).std() * math.sqrt(365)
    size = (0.40 / vol).clip(upper=2.0)
    el = _eligible(close)
    pos = (sig * size).where(el).fillna(0.0)
    n = el.sum(axis=1).replace(0, np.nan)
    return pos.div(n, axis=0).fillna(0.0)


def w_divergence(close, funding):
    r14 = close / close.shift(14) - 1
    f14 = funding.rolling(14).mean()
    el = _eligible(close)
    sig = ((r14 > 0) & (f14 < 0)).astype(float) - ((r14 < 0) & (f14 > 0)).astype(float)
    sig = sig.where(el).fillna(0.0)
    btc = close["BTCUSDT"]
    bull = (btc > btc.rolling(50).mean()).reindex(close.index).fillna(False)
    sig = sig.where(~((sig > 0) & ~bull.values[:, None]), sig * 0.5)
    sig = sig.where(~((sig < 0) & bull.values[:, None]), sig * 0.5)
    gross = sig.abs().sum(axis=1).replace(0, np.nan)
    return sig.div(gross, axis=0).fillna(0.0)


def blend_weights(close, funding):
    return 0.30 * w_squeeze(close, funding) + 0.25 * w_trend(close) + 0.45 * w_divergence(close, funding)


def run(close, funding, high, low, w, cost_mult=1.0, target=None, lmax=1.0):
    ret = close.pct_change(fill_method=None).fillna(0.0)
    wp = w.shift(1).fillna(0.0)
    base = (wp * ret).sum(axis=1) - (wp * funding).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0.0) * FEE * cost_mult
    if target is None:
        lev = pd.Series(1.0, index=close.index)
    else:
        vol = base.rolling(20, min_periods=20).std().shift(1) * math.sqrt(365)
        lev = (target / vol).clip(upper=lmax).fillna(1.0)
    r = lev * base - (lev.diff().abs().fillna(0.0) * wp.abs().sum(axis=1) * FEE * cost_mult)
    # intraday worst case (upper bound): longs at the low, shorts at the high
    prev = close.shift(1)
    worst_long = (low / prev - 1).fillna(0.0)
    worst_short = (high / prev - 1).fillna(0.0)
    intraday = (wp.clip(lower=0) * worst_long).sum(axis=1) - (wp.clip(upper=0).abs() * worst_short).sum(axis=1)
    return r.clip(lower=-1.0), (lev * intraday), lev


def metrics(r: pd.Series) -> dict[str, Any]:
    r = r.dropna()
    r = r[r.ne(0).cumsum() > 0]
    if len(r) < 30:
        return {"days": len(r)}
    eq = (1 + r).cumprod()
    vol = r.std(ddof=1) * math.sqrt(365)
    return {
        "cagr": float(eq.iloc[-1] ** (365 / len(r)) - 1),
        "sharpe": float(r.mean() * 365 / vol) if vol > 0 else float("nan"),
        "mdd": float((1 - eq / eq.cummax()).max()),
        "years": {str(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)},
    }


def periods(r: pd.Series) -> dict[str, Any]:
    return {"all": metrics(r), "2020-2024": metrics(r[r.index < SPLIT]), "2025-2026": metrics(r[r.index >= SPLIT])}


def main() -> None:  # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data_cache/superblend")
    ap.add_argument("--output", default="reports/superblend_check.json")
    ap.add_argument("--nulls", type=int, default=20)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    allsyms = sorted(set(SURVIVORS12) | set(TOP20_2020))
    data = load(allsyms, Path(a.cache))
    report: dict[str, Any] = {"spec": __doc__}
    for uni_name, uni in (("survivors12", SURVIVORS12), ("top20_2020", TOP20_2020)):
        c, f, h, lo = (data[k][uni] for k in ("close", "funding", "high", "low"))
        w = blend_weights(c, f)
        sleeves = {"squeeze": w_squeeze(c, f), "trend": w_trend(c), "divergence": w_divergence(c, f)}
        u: dict[str, Any] = {"sleeves_1x": {k: periods(run(c, f, h, lo, v)[0]) for k, v in sleeves.items()}}
        for label, kw in (("1x", {}), ("1x_cost3", {"cost_mult": 3.0}),
                          ("vt60_max4", {"target": 0.60, "lmax": 4.0}), ("vt80_max5", {"target": 0.80, "lmax": 5.0})):
            r, intra, lev = run(c, f, h, lo, w, **kw)
            u[label] = periods(r)
            u[label]["intraday_worst"] = float(intra.min())
            u[label]["days_intraday_loss_over_30pct"] = int((intra < -0.30).sum())
            u[label]["avg_leverage"] = float(lev.mean())
        report[uni_name] = u
        logger.info("%s done", uni_name)

    c, f, h, lo = (data[k][SURVIVORS12] for k in ("close", "funding", "high", "low"))
    real = metrics(run(c, f, h, lo, blend_weights(c, f))[0])["sharpe"]
    rng = np.random.default_rng(7)
    flips, shuffles = [], []
    for k in range(a.nulls):
        s = pd.Series(rng.choice([-1.0, 1.0], size=len(c)), index=c.index)
        lr = np.log(c / c.shift(1)).fillna(0.0).mul(s, axis=0)
        first = c.bfill().iloc[0]
        cf = np.exp(lr.cumsum()) * first
        cf = cf.where(c.notna())
        flips.append(metrics(run(cf, f, cf, cf, blend_weights(cf, f))[0]).get("sharpe", float("nan")))
        fsh = f.copy()
        for col in f.columns:
            fsh[col] = np.roll(f[col].to_numpy(), int(rng.integers(60, len(f) - 60)))
        shuffles.append(metrics(run(c, fsh, h, lo, blend_weights(c, fsh))[0]).get("sharpe", float("nan")))
        logger.info("null %d: flip %.2f shuffle %.2f", k, flips[-1], shuffles[-1])
    report["nulls_survivors12_1x"] = {
        "real_sharpe": real,
        "sign_flip": {"mean": float(np.nanmean(flips)), "max": float(np.nanmax(flips)), "beats": int(sum(real > x for x in flips))},
        "funding_shuffle": {"mean": float(np.nanmean(shuffles)), "max": float(np.nanmax(shuffles)), "beats": int(sum(real > x for x in shuffles))},
        "n": a.nulls,
    }
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover
    main()
