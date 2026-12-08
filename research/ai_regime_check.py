"""Independent check of the v2.9.1 "AI regime switching" A-Plan (verification only, not for merge).

Runs the SHIPPED function ``src.strategy.ai_regime_switcher.compute_regime_and_weights``
unchanged, walk-forward, on Binance USDT-M daily data. Fixed before running:

* Each day t (after the close) the function gets the trailing 320 daily closes
  (the live loop fetches limit=320) and daily funding sums, for every coin with
  >= 100 days of history. Rebalance every 3 days (72h), hold otherwise;
  weights drift with prices between rebalances.
* P&L from close t to close t+1, funding paid by longs / earned by shorts,
  costs per unit turnover: 0.075% (taker 0.055% + 2bp slippage) and the
  report's 0.10%.
* The LLM (B-Plan) is not backtestable: these runs are "LLM off" (BYPASS),
  which is what the code does with MONEYMAKER_AI_MODE=off.
* Variants:
  - shipped12: DEFAULT_UNIVERSE fixed (what the code actually trades)
  - shipped12_fee10: same, 0.10% costs
  - shipped12_ddbrake: --dd-brake (vol target 60%, max 2.5x, DD brake), as coded
  - shipped12_nofeatures: ridge_lambda=1e12 -> only the intercept survives, i.e.
    the selector ignores the 9 regime features and just picks the specialists
    with the best trailing 240d score. Tests whether the features add anything.
  - pit27: the report's 27 coins, each rebalance the 12 with the highest
    trailing 30d quote volume among those with >= 100 days; a delisted coin's
    position is closed at its last available close.
  - hold_eq12 / hold_btc: buy-and-hold comparators.
* Null (shipped12, 20 runs): flip the sign of all coins' daily returns together
  in random 30-day blocks (keeps volatility, correlation and funding; removes
  trend direction), rebuild prices, rerun the shipped function.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.binance_vision import _download_zip_csv, months, parse_funding
from src.strategy.ai_regime_switcher import DEFAULT_UNIVERSE, compute_regime_and_weights

logger = logging.getLogger("ai_regime_check")
KL = "https://data.binance.vision/data/futures/um/monthly/klines"
FR = "https://data.binance.vision/data/futures/um/monthly/fundingRate"
START, END = "2020-01", "2026-11"
SHIPPED = list(DEFAULT_UNIVERSE)
EXTRA15 = ["LUNAUSDT", "FTTUSDT", "EOSUSDT", "FILUSDT", "ICPUSDT", "AXSUSDT", "SANDUSDT", "ALGOUSDT",
           "ETCUSDT", "BCHUSDT", "ATOMUSDT", "SUSHIUSDT", "CRVUSDT", "APEUSDT", "WAVESUSDT"]
WINDOW, STEP, MIN_DAYS = 320, 3, 100


def load(symbols, cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / "daily.pkl"
    if p.exists():
        return pd.read_pickle(p)
    close, qvol, fund = {}, {}, {}
    for sym in symbols:
        rows, fr = {}, {}
        for ym in months(START, END):
            try:
                for r in _download_zip_csv(f"{KL}/{sym}/1d/{sym}-1d-{ym}.zip"):
                    if r[0].strip().isdigit():
                        ts = int(r[0]); ts = ts // 1000 if ts > 10**14 else ts
                        rows[ts] = (float(r[4]), float(r[7]))
            except Exception:
                pass
            try:
                for f in parse_funding(_download_zip_csv(f"{FR}/{sym}/{sym}-fundingRate-{ym}.zip"), sym):
                    fr[f["timestamp_ms"]] = f["funding_rate"]
            except Exception:
                pass
        idx = pd.to_datetime(sorted(rows), unit="ms").as_unit("ns").normalize()
        close[sym] = pd.Series([rows[t][0] for t in sorted(rows)], index=idx, dtype="float64")
        qvol[sym] = pd.Series([rows[t][1] for t in sorted(rows)], index=idx, dtype="float64")
        fs = pd.Series(fr, dtype="float64")
        fs.index = pd.to_datetime(fs.index, unit="ms").as_unit("ns").floor("D")
        fund[sym] = fs.groupby(level=0).sum()
        logger.info("%s: %d days", sym, len(idx))
    c = pd.DataFrame(close).sort_index()
    d = {"close": c, "qvol": pd.DataFrame(qvol).reindex(c.index),
         "funding": pd.DataFrame(fund).reindex(c.index).fillna(0.0)}
    pd.to_pickle(d, p)
    return d


def run(close: pd.DataFrame, funding: pd.DataFrame, qvol: pd.DataFrame | None = None, fee=0.00075,
        dd_brake=False, ridge_lambda=80.0, pit=False):
    C = close.to_numpy(); F = funding.to_numpy(); syms = list(close.columns)
    n, k = C.shape
    eq, peak = 1.0, 1.0
    w = np.zeros(k); curve = []; dates = []; fees = 0.0; gross = []; picks = {}
    first = None
    for t in range(n - 1):
        if t % STEP == 0:
            lo = max(0, t - WINDOW + 1)
            alive = [i for i in range(k) if np.isfinite(C[t, i]) and np.isfinite(C[lo:t + 1, i]).sum() >= MIN_DAYS]
            if pit and qvol is not None:
                q = qvol.to_numpy()[max(0, t - 29):t + 1]
                alive = sorted(alive, key=lambda i: -np.nansum(q[:, i]))[:12]
            dc = {syms[i]: C[lo:t + 1, i][np.isfinite(C[lo:t + 1, i])] for i in alive}
            df = {syms[i]: F[lo:t + 1, i][np.isfinite(C[lo:t + 1, i])] for i in alive}
            if "BTCUSDT" in dc and len(dc) >= 6:
                top, _, _, wd, _ = compute_regime_and_weights(dc, df, ridge_lambda=ridge_lambda)
                if first is None and wd:
                    first = t
                picks[top] = picks.get(top, 0) + 1
            else:
                wd = {}
            nw = np.array([wd.get(s, 0.0) for s in syms])
            if dd_brake and "BTCUSDT" in dc and len(dc["BTCUSDT"]) >= 22:
                b = dc["BTCUSDT"]; r20 = b[-20:] / b[-21:-1] - 1
                rv = float(np.std(r20, ddof=1)) * math.sqrt(365)
                lev = min(2.5, max(0.4, 0.60 / rv)) if rv > 0.05 else 1.0
                dd = (peak - eq) / peak
                lev *= 0.40 if dd > 0.25 else (0.65 if dd > 0.15 else 1.0)
                nw = nw * lev
            cost = fee * np.abs(nw - w).sum()
            eq *= 1 - cost; fees += cost * eq
            w = nw
        r = C[t + 1] / C[t] - 1
        dead = ~np.isfinite(r)
        r = np.where(dead, 0.0, r)
        pr = float(w @ r) - float(w @ np.nan_to_num(F[t + 1]))
        eq = max(eq * (1 + pr), 0.0)
        peak = max(peak, eq)
        if first is not None:
            curve.append(eq); dates.append(close.index[t + 1]); gross.append(np.abs(w).sum())
        den = 1 + float(w @ r)
        w = np.where(dead, 0.0, w * (1 + r) / den if den > 1e-9 else 0.0)
    s = pd.Series(curve, index=pd.DatetimeIndex(dates))
    return s, {"fees_frac_of_final": fees, "avg_gross": float(np.mean(gross)) if gross else 0.0, "top_picks": picks}


def stats(s: pd.Series):
    if len(s) < 30 or s.iloc[0] <= 0:
        return {}
    r = s.pct_change().dropna()
    yrs = len(r) / 365
    out = {"start": str(s.index[0].date()), "cagr": (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1 if s.iloc[-1] > 0 else -1.0,
           "sharpe": float(r.mean() / r.std() * math.sqrt(365)) if r.std() > 0 else 0.0,
           "mdd": float((1 - s / s.cummax()).max()), "worst_day": float(r.min())}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def report(s: pd.Series, extra=None):
    out = {"all": stats(s)}
    for name, a, b in (("2021_26", "2021-01-01", None), ("2022_26", "2022-01-01", None), ("2025_26", "2025-01-01", None)):
        p = s.loc[a:]
        out[name] = stats(p / p.iloc[0]) if len(p) else {}
    yearly = {}
    for y in range(2020, 2027):
        p = s[s.index.year == y]
        if len(p) > 20:
            prev = s[s.index.year < y]
            base = prev.iloc[-1] if len(prev) else p.iloc[0]
            yearly[y] = round(float(p.iloc[-1] / base - 1), 4)
    out["yearly"] = yearly
    if extra:
        out.update(extra)
    return out


def flip_prices(close: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lr = np.log(close / close.shift(1))
    signs = np.repeat(rng.choice([-1.0, 1.0], size=len(lr) // 30 + 1), 30)[: len(lr)]
    lr = lr.mul(signs, axis=0)
    lp = lr.fillna(0.0).cumsum()
    out = np.exp(lp) * close.bfill().iloc[0]
    return out.where(close.notna())


def _null(args):
    close, funding, seed = args
    s, _ = run(flip_prices(close, seed), funding)
    p = s.loc["2022-01-01":]
    return seed, stats(s), (stats(p / p.iloc[0]) if len(p) else {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="reports/ai_regime_check.json")
    ap.add_argument("--cache", default="data_cache/ai_regime")
    ap.add_argument("--nulls", type=int, default=20)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    d = load(SHIPPED + EXTRA15, Path(a.cache))
    c12, f12 = d["close"][SHIPPED], d["funding"][SHIPPED]
    res = {}
    for name, kw in (("shipped12", {}), ("shipped12_fee10", {"fee": 0.0010}),
                     ("shipped12_ddbrake", {"dd_brake": True}), ("shipped12_nofeatures", {"ridge_lambda": 1e12})):
        s, ex = run(c12, f12, **kw); res[name] = report(s, ex); logger.info("%s %s", name, res[name]["all"])
    s, ex = run(d["close"], d["funding"], d["qvol"], pit=True); res["pit27"] = report(s, ex)
    logger.info("pit27 %s", res["pit27"]["all"])
    st = res["shipped12"]["all"]["start"]
    eqw = (c12.loc[st:].pct_change().mean(axis=1).fillna(0) + 1).cumprod()
    res["hold_eq12"] = report(eqw)
    res["hold_btc"] = report(c12["BTCUSDT"].loc[st:] / c12["BTCUSDT"].loc[st:].iloc[0])
    with ProcessPoolExecutor() as ex:
        nulls = list(ex.map(_null, [(c12, f12, i) for i in range(a.nulls)]))
    real = res["shipped12"]
    res["null_signflip30"] = {
        "runs": [{"seed": sd, "all": x, "2022_26": y} for sd, x, y in nulls],
        "real_sharpe_beats": sum(real["all"]["sharpe"] > x.get("sharpe", -9) for _, x, _ in nulls),
        "null_mean_sharpe": round(float(np.mean([x.get("sharpe", 0) for _, x, _ in nulls])), 3),
        "null_mean_cagr_2022_26": round(float(np.mean([y.get("cagr", 0) for _, _, y in nulls])), 4),
    }
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    logger.info("wrote %s", a.output)


if __name__ == "__main__":
    main()
