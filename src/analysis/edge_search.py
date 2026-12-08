"""Pre-registered search for a mean-reversion edge on multi-year data.

Protocol (fixed in code BEFORE looking at any result, so the holdout stays clean):

* Data: Binance USDT-M perpetual 1m klines (data.binance.vision), BTCUSDT and XRPUSDT.
* Discovery window: 2020-01 .. 2024-11. Holdout window: 2024-12 .. 2026-11.
* Candidate rules (``candidate_rules``):
    - ``zdev``: on {15m, 1h} bars, z = log(close/EMA_N) / rolling std of that
      deviation over 5N bars. Long when z <= -k, short when z >= k.
      N in {20, 50}, k in {1.5, 2.0, 2.5, 3.0}, hold H in {1h, 4h, 12h}.
    - ``l1_current``: the live strategy's 5m Layer-1 trigger
      (close vs EMA20 -/+ 0.6 ATR14 and RSI14 <= 38 / >= 62), H in {1h, 4h, 12h}.
  Each rule enters at the signal bar close and exits at the close H minutes
  later. Trades of one rule and side never overlap.
* Cost per trade: 0.075% (maker entry 0.02% + taker exit 0.055%).
* Selection on discovery only: net mean > 0 with t >= SELECT_T (about a
  Bonferroni bound for ~200 one-sided tests) AND a positive net mean in at least
  4 of the 5 discovery calendar years.
* Holdout: only selected rules are evaluated; a rule passes if its holdout net
  mean is positive and its one-sided p-value survives Holm correction at 5%
  across the number of selected rules.

The top rules by discovery t are also listed for information, but only rules
that pass selection may be used for strategy changes.

Usage::

    python -m src.analysis.edge_search --output reports/edge_search.json
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.edge import variance_ratio
from src.data.binance_vision import months

logger = logging.getLogger(__name__)

SYMBOLS = ("BTCUSDT", "XRPUSDT")
DATA_START, DISCOVERY_END, HOLDOUT_END = "2020-01", "2024-11", "2026-11"
COST = 0.00075
SELECT_T = 3.5
MIN_POSITIVE_YEARS = 4
ALPHA = 0.05
BASE = "https://data.binance.vision/data/futures/um/monthly/klines"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _month_frame(symbol: str, ym: str) -> pd.DataFrame | None:
    url = f"{BASE}/{symbol}/1m/{symbol}-1m-{ym}.zip"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                raw = resp.read()
            break
        except Exception as exc:  # pragma: no cover - network
            if "404" in str(exc) or attempt == 3:
                logger.warning("skip %s: %s", url, exc)
                return None
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        text = zf.read(zf.namelist()[0]).decode("utf-8")
    df = pd.read_csv(io.StringIO(text), header=None, usecols=[0, 1, 2, 3, 4])
    df = df[pd.to_numeric(df[0], errors="coerce").notna()].astype("float64")
    df.columns = ["ts", "open", "high", "low", "close"]
    df["ts"] = df["ts"].astype("int64")
    df.loc[df["ts"] > 10**14, "ts"] //= 1000
    return df


def load_1m(symbol: str, start: str, end: str, cache_dir: Path) -> pd.DataFrame:
    """1m OHLC indexed by UTC minute, cached as parquet-free .npz."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{symbol}_{start}_{end}_1m.npz"
    if path.exists():
        z = np.load(path)
        df = pd.DataFrame({k: z[k] for k in ("open", "high", "low", "close")}, index=z["ts"])
    else:
        parts = []
        for ym in months(start, end):
            logger.info("download %s %s", symbol, ym)
            f = _month_frame(symbol, ym)
            if f is not None:
                parts.append(f)
        all_ = pd.concat(parts).drop_duplicates("ts").sort_values("ts")
        np.savez(path, ts=all_["ts"].to_numpy(), **{k: all_[k].to_numpy() for k in ("open", "high", "low", "close")})
        df = all_.set_index("ts")[["open", "high", "low", "close"]]
    df.index = pd.to_datetime(df.index, unit="ms", utc=True)
    return df


def resample(df1m: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """OHLC bars labelled by their CLOSE time (so a value at t is known at t)."""
    r = df1m.resample(f"{minutes}min", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    return r.dropna()


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    family: str
    tf: int
    n: int
    k: float
    hold: int
    side: str

    @property
    def name(self) -> str:
        if self.family == "l1_current":
            return f"l1_current|5m|H{self.hold}|{self.side}"
        return f"zdev|{self.tf}m|N{self.n}|k{self.k}|H{self.hold}|{self.side}"


def candidate_rules() -> list[Rule]:
    rules = []
    for tf in (15, 60):
        for n in (20, 50):
            for k in (1.5, 2.0, 2.5, 3.0):
                for hold in (60, 240, 720):
                    for side in ("LONG", "SHORT"):
                        rules.append(Rule("zdev", tf, n, k, hold, side))
    for hold in (60, 240, 720):
        for side in ("LONG", "SHORT"):
            rules.append(Rule("l1_current", 5, 20, 0.6, hold, side))
    return rules


def zdev_signal(bars: pd.DataFrame, n: int) -> pd.Series:
    ema = bars["close"].ewm(span=n, adjust=False).mean()
    dev = np.log(bars["close"] / ema)
    sd = dev.rolling(5 * n, min_periods=5 * n).std()
    return dev / sd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def l1_signal(bars5: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    c = bars5["close"]
    ema = c.ewm(span=20, adjust=False).mean()
    tr = pd.concat(
        [bars5["high"] - bars5["low"], (bars5["high"] - c.shift()).abs(), (bars5["low"] - c.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    rsi = _rsi(c)
    return (c <= ema - 0.6 * atr) & (rsi <= 38), (c >= ema + 0.6 * atr) & (rsi >= 62)


def trades_for(times: np.ndarray, close_1m: pd.Series, hold: int, side: str) -> pd.DataFrame:
    """Non-overlapping trades: enter at signal time's 1m close, exit ``hold`` minutes later."""
    if len(times) == 0:
        return pd.DataFrame(columns=["t", "ret"])
    idx = pd.DatetimeIndex(close_1m.index).as_unit("ns").asi8
    px = close_1m.to_numpy()
    hold_ns = hold * 60 * 10**9
    out_t, out_r = [], []
    busy_until = -1
    t_ns = pd.DatetimeIndex(times).as_unit("ns").asi8
    # a 1m bar labelled by open time t closes at t+1m: price known at time T is the bar opened at T-1m
    for t in t_ns:
        if t < busy_until:
            continue
        i0 = np.searchsorted(idx, t - 60 * 10**9, side="right") - 1
        i1 = np.searchsorted(idx, t + hold_ns - 60 * 10**9, side="right") - 1
        if i0 < 0 or i1 >= len(px) or i1 <= i0:
            continue
        if idx[i1] < t + hold_ns - 61 * 10**9:  # data gap at exit
            continue
        r = math.log(px[i1] / px[i0])
        out_t.append(t)
        out_r.append(r if side == "LONG" else -r)
        busy_until = t + hold_ns
    return pd.DataFrame({"t": pd.to_datetime(out_t, utc=True), "ret": out_r})


def stats(tr: pd.DataFrame) -> dict[str, Any]:
    if len(tr) < 2:
        return {"n": int(len(tr)), "mean_net": float("nan"), "t": float("nan"), "years": {}}
    net = tr["ret"].to_numpy() - COST
    sd = net.std(ddof=1)
    t = net.mean() / (sd / math.sqrt(len(net))) if sd > 0 else float("nan")
    years = tr.assign(net=net).groupby(tr["t"].dt.year)["net"].agg(["mean", "count"])
    return {
        "n": int(len(net)),
        "mean_net": float(net.mean()),
        "mean_gross": float(tr["ret"].mean()),
        "t": float(t),
        "years": {str(y): {"mean_net": float(r["mean"]), "n": int(r["count"])} for y, r in years.iterrows()},
    }


def holm(pvals: list[float], alpha: float = ALPHA) -> list[bool]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    passed = [False] * len(pvals)
    m = len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            passed[i] = True
        else:
            break
    return passed


def _one_sided_p(t: float) -> float:
    if not math.isfinite(t):
        return 1.0
    return 0.5 * math.erfc(t / math.sqrt(2))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def evaluate_symbol(df1m: pd.DataFrame, rules: list[Rule], split: pd.Timestamp) -> dict[str, dict[str, Any]]:
    close = df1m["close"]
    out: dict[str, dict[str, Any]] = {}
    cache: dict[tuple, pd.Series] = {}
    bars5 = resample(df1m, 5)
    l1_long, l1_short = l1_signal(bars5)
    for rule in rules:
        if rule.family == "l1_current":
            mask = l1_long if rule.side == "LONG" else l1_short
        else:
            key = (rule.tf, rule.n)
            if key not in cache:
                cache[key] = zdev_signal(resample(df1m, rule.tf), rule.n)
            z = cache[key]
            mask = z <= -rule.k if rule.side == "LONG" else z >= rule.k
        times = mask[mask.fillna(False)].index.to_numpy()
        tr = trades_for(times, close, rule.hold, rule.side)
        disc = tr[tr["t"] < split] if len(tr) else tr
        hold_ = tr[tr["t"] >= split] if len(tr) else tr
        out[rule.name] = {"discovery": stats(disc), "holdout": stats(hold_)}
    return out


def select_and_validate(results: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    flat = []
    for sym, rules in results.items():
        for name, r in rules.items():
            d = r["discovery"]
            pos_years = sum(1 for y in d["years"].values() if y["mean_net"] > 0)
            flat.append((sym, name, d, r["holdout"], pos_years))
    selected = [
        f for f in flat
        if math.isfinite(f[2]["t"]) and f[2]["t"] >= SELECT_T and f[2]["mean_net"] > 0
        and f[4] >= MIN_POSITIVE_YEARS
    ]
    pvals = [_one_sided_p(f[3]["t"]) if f[3]["mean_net"] > 0 else 1.0 for f in selected]
    passed = holm(pvals) if selected else []
    top = sorted(flat, key=lambda f: -(f[2]["t"] if math.isfinite(f[2]["t"]) else -1e9))[:15]
    row = lambda f: {  # noqa: E731
        "symbol": f[0], "rule": f[1], "disc_n": f[2]["n"], "disc_mean_net_bp": f[2]["mean_net"] * 1e4,
        "disc_t": f[2]["t"], "disc_positive_years": f[4],
        "hold_n": f[3]["n"], "hold_mean_net_bp": f[3]["mean_net"] * 1e4, "hold_t": f[3]["t"],
    }
    return {
        "n_tests": len(flat),
        "selected": [dict(row(f), holdout_p=p, holdout_pass=ok) for f, p, ok in zip(selected, pvals, passed)],
        "top_by_discovery_t_informational": [row(f) for f in top],
    }


def yearly_variance_ratios(df1m: pd.DataFrame) -> dict[str, dict[str, Any]]:
    bars = resample(df1m, 5)
    lp = np.log(bars["close"].to_numpy())
    years = bars.index.year.to_numpy()
    out = {}
    for y in np.unique(years):
        sel = lp[years == y]
        out[str(y)] = {
            f"{h}m": dict(zip(("vr", "z"), variance_ratio(sel, max(2, h // 5)))) for h in (15, 60, 240, 1440)
        }
    return out


def main() -> None:  # pragma: no cover - CLI glue
    ap = argparse.ArgumentParser(description="Pre-registered multi-year edge search")
    ap.add_argument("--cache-dir", default="data_cache/binance")
    ap.add_argument("--output", default="reports/edge_search.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    rules = candidate_rules()
    split = pd.Timestamp(DISCOVERY_END + "-01", tz="UTC") + pd.offsets.MonthBegin(1)
    results: dict[str, Any] = {}
    vrs: dict[str, Any] = {}
    for sym in SYMBOLS:
        df = load_1m(sym, DATA_START, HOLDOUT_END, Path(args.cache_dir))
        logger.info("%s: %d 1m bars %s .. %s", sym, len(df), df.index[0], df.index[-1])
        vrs[sym] = yearly_variance_ratios(df)
        results[sym] = evaluate_symbol(df, rules, split)
    report = {
        "protocol": {
            "discovery": f"{DATA_START}..{DISCOVERY_END}", "holdout": f"..{HOLDOUT_END}",
            "cost": COST, "select_t": SELECT_T, "min_positive_years": MIN_POSITIVE_YEARS, "alpha": ALPHA,
        },
        "variance_ratio_by_year": vrs,
        "summary": select_and_validate(results),
        "rules": results,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    logger.info("Wrote %s", out)


if __name__ == "__main__":  # pragma: no cover
    main()
