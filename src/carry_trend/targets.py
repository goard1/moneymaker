"""Target weights for the carry + trend portfolio (shared by backtest and live)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

DEFAULT_UNIVERSE = [
    "BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT", "BNBUSDT",
    "DOGEUSDT", "ADAUSDT", "LTCUSDT", "LINKUSDT", "TRXUSDT",
]


class CarryTrendParams(BaseModel):
    universe: list[str] = Field(default_factory=lambda: list(DEFAULT_UNIVERSE))
    carry_symbol: str = "BTCUSDT"
    carry_share: float = 0.5          # share of (levered) capital in the carry sleeve
    trend_share: float = 0.5          # share in the trend sleeve
    leverage: float = 3.0             # applied to both sleeves (GK chose 3x, 2026-12-08)
    max_spot_frac: float = 0.95       # spot BTC cannot exceed this share of equity (no spot borrowing)
    trend_lookback: int = 60          # days; validated: 20 and 60 (long/cash)
    vol_window: int = 20
    target_vol: float = 0.40          # per-coin annualised vol target
    max_lev_per_coin: float = 2.0
    min_history: int = 130            # days of data before a coin is eligible
    rebalance_band: float = 0.01      # skip a leg change smaller than this share of equity
    min_order_usdt: float = 10.0
    perp_fee: float = 0.00055
    spot_fee: float = 0.001


def trend_weights(
    close: pd.DataFrame,
    lookback: int,
    vol_window: int = 20,
    target_vol: float = 0.40,
    max_lev: float = 2.0,
    min_history: int = 130,
    long_only: bool = True,
) -> pd.DataFrame:
    """Per-coin weight of the trend sleeve, decided at each day's close (row t uses data <= t).

    Weight = sign(past ``lookback``-day return) * min(target_vol / realised vol, max_lev),
    equally split across coins with ``min_history`` days of data. Sums of |w| can exceed 1
    when coins are calm (vol targeting), exactly as in the validated backtest.
    """
    ret = close.pct_change(fill_method=None)
    signal = np.sign(close / close.shift(lookback) - 1.0)
    if long_only:
        signal = signal.clip(lower=0.0)
    vol = ret.rolling(vol_window, min_periods=vol_window).std() * math.sqrt(365)
    size = (target_vol / vol).clip(upper=max_lev)
    eligible = close.notna().cumsum() >= min_history
    pos = (signal * size).where(eligible).fillna(0.0)
    n = eligible.sum(axis=1).replace(0, np.nan)
    return pos.div(n, axis=0).fillna(0.0)


def target_book(close: pd.DataFrame, params: CarryTrendParams) -> dict[str, dict[str, float]]:
    """Target exposure as fractions of account equity from the LAST row of ``close``.

    Returns {"perp": {symbol: signed weight}, "spot": {symbol: weight}}. The carry sleeve
    is long spot + short perp of ``carry_symbol``; perp legs are netted per symbol.
    """
    cols = [c for c in params.universe if c in close.columns]
    w = trend_weights(
        close[cols], params.trend_lookback, params.vol_window, params.target_vol,
        params.max_lev_per_coin, params.min_history,
    ).iloc[-1]
    lev = params.leverage
    perp = {sym: float(w.get(sym, 0.0)) * params.trend_share * lev for sym in cols}
    # The carry sleeve is capped by the cash that can buy spot (no spot margin borrowing).
    carry = min(params.carry_share * lev, params.max_spot_frac)
    perp[params.carry_symbol] = perp.get(params.carry_symbol, 0.0) - carry
    return {"perp": perp, "spot": {params.carry_symbol: carry}}
