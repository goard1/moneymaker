"""Pre-registered test of well-documented crypto return sources on daily data.

Protocol (fixed in code before any result is seen):

* Universe: 10 liquid Binance USDT-M perpetuals (``UNIVERSE``); a coin enters
  the portfolio only once it has ``MIN_HISTORY`` days of history.
* Data: daily klines + 8h funding from data.binance.vision, 2020-01 .. 2026-11.
* Discovery: 2020-01 .. 2024-11. Holdout: 2024-12 .. 2026-11.
* Candidates (13):
    carry_btc_always       short BTC perp + long spot, always on
    carry_all_always       same, equal weight over the universe
    carry_all_pos3d        per coin, on only while 3-day mean funding > 0
    carry_all_pos7d_11apr  per coin, on only while 7-day mean funding > 0.01%/8h
    tsmom_{20,60,120}_ls   per coin sign of past L-day return, long/short, vol-targeted
    tsmom_{20,60,120}_lo   same, long or flat
    xsmom_{7,30,90}        weekly: long top third / short bottom third by past L-day return
* Costs: perp taker 0.055%, spot taker 0.1% per unit of turnover; funding is
  paid by longs and received by shorts. Carry ignores basis P&L (spot vs perp
  price gap), which is small on average but adds noise.
* Selection (discovery only): Sharpe >= SELECT_SHARPE (about a Bonferroni
  bound for 13 tests over 5 years) AND positive return in >= 4 of 5 years.
* Holdout (reported for selected rules): annualised return, Sharpe, MDD.

Usage::

    python -m src.analysis.strategy_search --output reports/strategy_search.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.data.binance_vision import _download_zip_csv, months, parse_funding

logger = logging.getLogger(__name__)

UNIVERSE = (
    "BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT", "BNBUSDT",
    "DOGEUSDT", "ADAUSDT", "LTCUSDT", "LINKUSDT", "TRXUSDT",
)
START, DISC_END, END = "2020-01", "2024-11", "2026-11"
PERP_FEE = 0.00055
SPOT_FEE = 0.001
TARGET_VOL = 0.40          # per-coin annualised vol target for trend sleeves
MAX_LEV_PER_COIN = 2.0
MIN_HISTORY = 130
SELECT_SHARPE = 1.2
MIN_POSITIVE_YEARS = 4
KLINE_BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
FUND_BASE = "https://data.binance.vision/data/futures/um/monthly/fundingRate"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_daily(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(close, daily_funding_sum) frames indexed by UTC date, one column per coin."""
    cache.mkdir(parents=True, exist_ok=True)
    cpath, fpath = cache / "daily_close.csv", cache / "daily_funding.csv"
    if cpath.exists() and fpath.exists():
        c = pd.read_csv(cpath, index_col=0, parse_dates=True)
        f = pd.read_csv(fpath, index_col=0, parse_dates=True)
        return c, f
    closes, funds = {}, {}
    for sym in UNIVERSE:
        rows: dict[int, float] = {}
        frows: dict[int, float] = {}
        for ym in months(START, END):
            try:
                for r in _download_zip_csv(f"{KLINE_BASE}/{sym}/1d/{sym}-1d-{ym}.zip"):
                    if r[0].strip().isdigit():
                        ts = int(r[0])
                        ts = ts // 1000 if ts > 10**14 else ts
                        rows[ts] = float(r[4])
            except Exception as exc:  # pragma: no cover - network / not listed yet
                logger.info("no klines %s %s (%s)", sym, ym, type(exc).__name__)
            try:
                for f in parse_funding(_download_zip_csv(f"{FUND_BASE}/{sym}/{sym}-fundingRate-{ym}.zip"), sym):
                    frows[f["timestamp_ms"]] = f["funding_rate"]
            except Exception as exc:  # pragma: no cover
                logger.info("no funding %s %s (%s)", sym, ym, type(exc).__name__)
        s = pd.Series(rows, dtype="float64")
        s.index = pd.to_datetime(s.index, unit="ms", utc=True).tz_convert(None).normalize()
        closes[sym] = s.sort_index()
        fs = pd.Series(frows, dtype="float64")
        fs.index = pd.to_datetime(fs.index, unit="ms", utc=True).tz_convert(None).floor("D")
        funds[sym] = fs.groupby(level=0).sum()
        logger.info("%s: %d days, %d funding days", sym, len(s), len(funds[sym]))
    c = pd.DataFrame(closes).sort_index()
    f = pd.DataFrame(funds).reindex(c.index).fillna(0.0)
    c.to_csv(cpath)
    f.to_csv(fpath)
    return c, f


# ---------------------------------------------------------------------------
# Strategy return streams (daily, per unit of capital)
# ---------------------------------------------------------------------------
def _eligible(close: pd.DataFrame) -> pd.DataFrame:
    return close.notna().cumsum() >= MIN_HISTORY


def carry_returns(funding: pd.DataFrame, active: pd.DataFrame) -> pd.Series:
    """Delta-neutral carry: equal weight over active coins; funding received minus switch costs.

    ``active`` holds booleans known at the END of day t-1 (applied to day t).
    Capital per unit notional is 1 (spot) + margin; we report per unit notional.
    """
    act = active.astype(float)
    n = act.sum(axis=1).replace(0, np.nan)
    w = act.div(n, axis=0).fillna(0.0)
    carry = (w * funding).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    cost = turnover * (PERP_FEE + SPOT_FEE)
    return carry - cost


def tsmom_returns(close: pd.DataFrame, funding: pd.DataFrame, lookback: int, long_only: bool) -> pd.Series:
    ret = close.pct_change(fill_method=None)
    signal = np.sign(close / close.shift(lookback) - 1.0)
    if long_only:
        signal = signal.clip(lower=0.0)
    vol = ret.rolling(20, min_periods=20).std() * math.sqrt(365)
    size = (TARGET_VOL / vol).clip(upper=MAX_LEV_PER_COIN)
    elig = _eligible(close)
    pos = (signal * size).where(elig).fillna(0.0)
    n = elig.sum(axis=1).replace(0, np.nan)
    w = pos.div(n, axis=0).fillna(0.0)          # equal risk budget per eligible coin
    w_prev = w.shift(1).fillna(0.0)             # decided at close t-1, earns day t
    pnl = (w_prev * ret.fillna(0.0)).sum(axis=1) - (w_prev * funding).sum(axis=1)
    cost = w.diff().abs().sum(axis=1).fillna(0.0) * PERP_FEE
    return pnl - cost


def xsmom_returns(close: pd.DataFrame, funding: pd.DataFrame, lookback: int, rebalance_days: int = 7) -> pd.Series:
    ret = close.pct_change(fill_method=None)
    past = close / close.shift(lookback) - 1.0
    elig = _eligible(close)
    w = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    current = pd.Series(0.0, index=close.columns)
    for i, day in enumerate(close.index):
        if i % rebalance_days == 0:
            p = past.loc[day].where(elig.loc[day]).dropna()
            current = pd.Series(0.0, index=close.columns)
            if len(p) >= 6:
                k = len(p) // 3
                ranked = p.sort_values()
                current[ranked.index[-k:]] = 0.5 / k
                current[ranked.index[:k]] = -0.5 / k
        w.loc[day] = current
    w_prev = w.shift(1).fillna(0.0)
    pnl = (w_prev * ret.fillna(0.0)).sum(axis=1) - (w_prev * funding).sum(axis=1)
    cost = w.diff().abs().sum(axis=1).fillna(0.0) * PERP_FEE
    return pnl - cost


def candidates(close: pd.DataFrame, funding: pd.DataFrame) -> dict[str, pd.Series]:
    elig = _eligible(close)
    # funding information is known after the day closes -> shift by one day
    f3 = funding.rolling(3).mean().shift(1)
    f7 = funding.rolling(7).mean().shift(1)
    btc_only = pd.DataFrame(False, index=close.index, columns=close.columns)
    btc_only["BTCUSDT"] = elig["BTCUSDT"]
    out: dict[str, Callable[[], pd.Series]] = {
        "carry_btc_always": lambda: carry_returns(funding, btc_only),
        "carry_all_always": lambda: carry_returns(funding, elig),
        "carry_all_pos3d": lambda: carry_returns(funding, elig & (f3 > 0)),
        # 0.01%/8h = 0.03%/day
        "carry_all_pos7d_11apr": lambda: carry_returns(funding, elig & (f7 > 0.0003)),
    }
    for lb in (20, 60, 120):
        out[f"tsmom_{lb}_ls"] = lambda lb=lb: tsmom_returns(close, funding, lb, long_only=False)
        out[f"tsmom_{lb}_lo"] = lambda lb=lb: tsmom_returns(close, funding, lb, long_only=True)
    for lb in (7, 30, 90):
        out[f"xsmom_{lb}"] = lambda lb=lb: xsmom_returns(close, funding, lb)
    return {k: f() for k, f in out.items()}


# ---------------------------------------------------------------------------
# Metrics and protocol
# ---------------------------------------------------------------------------
def metrics(r: pd.Series) -> dict[str, Any]:
    r = r.dropna()
    if len(r) < 30:
        return {"days": len(r)}
    eq = (1 + r).cumprod()
    mdd = float((1 - eq / eq.cummax()).max())
    ann_ret = float(eq.iloc[-1] ** (365 / len(r)) - 1)
    vol = float(r.std(ddof=1) * math.sqrt(365))
    sharpe = float(r.mean() * 365 / vol) if vol > 0 else float("nan")
    years = {str(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)}
    months_pos = float(((1 + r).groupby([r.index.year, r.index.month]).prod() - 1 > 0).mean())
    return {
        "days": len(r), "ann_return": ann_ret, "ann_vol": vol, "sharpe": sharpe,
        "max_drawdown": mdd, "positive_months_share": months_pos, "years": years,
    }


def run_protocol(streams: dict[str, pd.Series]) -> dict[str, Any]:
    split = pd.Timestamp(DISC_END + "-01") + pd.offsets.MonthBegin(1)
    rows = {}
    for name, r in streams.items():
        live = r[r.ne(0).cumsum() > 0]  # drop the warm-up before the first position
        disc = metrics(live[live.index < split])
        hold = metrics(live[live.index >= split])
        pos_years = sum(1 for v in disc.get("years", {}).values() if v > 0)
        selected = (
            disc.get("sharpe", float("nan")) >= SELECT_SHARPE and pos_years >= MIN_POSITIVE_YEARS
        )
        rows[name] = {"discovery": disc, "holdout": hold, "positive_years": pos_years, "selected": bool(selected)}
    return rows


def leverage_table(r: pd.Series, levels: tuple[float, ...] = (1, 2, 3, 4, 5, 6, 8)) -> dict[str, Any]:
    """Metrics of ``L * r`` per period; ``ruined`` = some day lost >= 100% of equity."""
    split = pd.Timestamp(DISC_END + "-01") + pd.offsets.MonthBegin(1)
    live = r[r.ne(0).cumsum() > 0]
    out: dict[str, Any] = {}
    for lev in levels:
        lr = (lev * live).clip(lower=-1.0)
        row = {}
        for name, part in (("all", lr), ("discovery", lr[lr.index < split]), ("holdout", lr[lr.index >= split])):
            m = metrics(part)
            m["ruined"] = bool((part <= -1.0).any())
            m["worst_day"] = float(part.min()) if len(part) else float("nan")
            row[name] = m
        out[f"{lev:g}x"] = row
    return out


def main() -> None:  # pragma: no cover - CLI glue
    ap = argparse.ArgumentParser(description="Pre-registered daily strategy search")
    ap.add_argument("--cache-dir", default="data_cache/daily")
    ap.add_argument("--output", default="reports/strategy_search.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    close, funding = load_daily(Path(args.cache_dir))
    streams = candidates(close, funding)
    report = {
        "protocol": {
            "universe": UNIVERSE, "discovery": f"{START}..{DISC_END}", "holdout": f"..{END}",
            "select_sharpe": SELECT_SHARPE, "min_positive_years": MIN_POSITIVE_YEARS,
            "perp_fee": PERP_FEE, "spot_fee": SPOT_FEE, "target_vol": TARGET_VOL,
        },
        "results": run_protocol(streams),
        # Post-selection, informational: equal-weight blends of carry with the
        # trend sleeves that passed discovery (daily rebalanced, half capital each).
        "blends": run_protocol({
            f"blend_carry_btc+{t}": 0.5 * streams["carry_btc_always"].fillna(0.0) + 0.5 * streams[t].fillna(0.0)
            for t in ("tsmom_20_lo", "tsmom_60_lo", "tsmom_120_lo")
        }),
        # Informational: the 50/50 carry + 60d trend blend scaled by leverage L
        # (daily-rebalanced, financing ignored). Shows the return/drawdown trade-off.
        "leverage_table": leverage_table(
            0.5 * streams["carry_btc_always"].fillna(0.0) + 0.5 * streams["tsmom_60_lo"].fillna(0.0)
        ),
        "funding_apr_by_year": {
            str(y): {c: float(g[c].sum()) for c in funding.columns}
            for y, g in funding.groupby(funding.index.year)
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    logger.info("Wrote %s", out)


if __name__ == "__main__":  # pragma: no cover
    main()
