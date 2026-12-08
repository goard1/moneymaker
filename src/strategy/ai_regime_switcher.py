"""A+B Hybrid AI Regime-Switching Portfolio Engine (Paper Verification Mode).

Architecture:
  - A-Plan (Quantitative ML Regime Switcher, verified p=0.030 OOS on 27-coin PIT data):
      Tracks a liquid 12-coin USDT-M perpetual universe, extracts 9 strictly causal daily
      market-regime features, builds 5 specialist strategy weight vectors
      (BULL_TREND, BEAR_SHORT, CS_MOM, MEAN_REV, CASH), and fits a Rolling-240d
      L2-regularized Vol-Normalized Ridge Regression (7-day purged) to select the optimal
      specialist blend for the current regime.
  - B-Plan (Live LLM Market Orchestrator):
      Fetches live crypto news headlines + Fear & Greed Index, passes the A-Plan summary
      and macro/news context to the configured AI reviewer (Gemini/OpenAI/Claude), and
      applies its verdict:
        * EXTREME_RISK / REJECT -> 0.0x (100% USDT Cash veto)
        * REDUCE                -> scales A-Plan weights by size_multiplier
        * APPROVE               -> applies A-Plan target weights (1.0x)
  - Paper Portfolio Engine:
      Simulates realistic mark-to-market equity, 0.10% one-way fee+slippage on rebalances,
      peak/MDD tracking, and JSON state persistence (`logs/ai_regime_paper_state.json`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from src.ai.base import BaseAIReviewer
from src.ai.providers import create_ai_reviewer
from src.data.news_fetcher import NewsFetcher
from src.models import (
    AIDecision,
    AIDecisionType,
    AIGateConfig,
    MarketContext,
    MarketRegime,
    utc_now_ms,
)

logger = logging.getLogger(__name__)

DEFAULT_UNIVERSE: tuple[str, ...] = (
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

SPECIALIST_NAMES: tuple[str, ...] = (
    "BULL_TREND",
    "BEAR_SHORT",
    "CS_MOM",
    "BTC_DOM",
    "LOW_VOL",
    "CASH",
)

FEATURE_NAMES: tuple[str, ...] = (
    "btc_ma50",
    "btc_ma20",
    "btc_ret14",
    "breadth_20",
    "breadth_50",
    "vol_ratio_7_30",
    "avg_fund_3d",
    "cs_dispersion",
    "btc_autocorr20",
)


@dataclass
class RegimeDecision:
    """Combined A-Plan (ML) + B-Plan (LLM) regime allocation verdict."""

    timestamp_ms: int
    top_specialist: str
    specialist_scores: dict[str, float]
    specialist_alloc: dict[str, float]
    raw_weights: dict[str, float]
    final_weights: dict[str, float]
    features: dict[str, float]
    fear_greed_value: int | None = None
    fear_greed_label: str = "unknown"
    news_headlines: list[str] = field(default_factory=list)
    llm_decision: str = "BYPASS"
    llm_regime: str = "RANGE"
    llm_multiplier: float = 1.0
    llm_reason: str = ""


def compute_regime_and_weights(
    daily_closes: dict[str, np.ndarray],
    daily_funding: dict[str, np.ndarray] | None = None,
    ridge_lambda: float = 80.0,
    train_window: int = 240,
    fee_one_way: float = 0.0010,
) -> tuple[str, dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """Run strictly causal A-Plan Rolling-240d Vol-Normalized Ridge ML regime switching.

    Uses the Walk-Forward verified 6-weapon suite (27-coin PIT EX-2021 +28.1%/yr, p=0.020):
      BULL_TREND, BEAR_SHORT, CS_MOM, BTC_DOM, LOW_VOL, CASH.
    """
    syms = [s for s in daily_closes if len(daily_closes[s]) >= 100]
    if "BTCUSDT" not in syms or len(syms) < 6:
        return "CASH", {n: 0.0 for n in SPECIALIST_NAMES}, {"CASH": 1.0}, {}, {}

    n_days = min(len(daily_closes[s]) for s in syms)
    n_syms = len(syms)
    s2i = {s: i for i, s in enumerate(syms)}

    closes = np.column_stack([daily_closes[s][-n_days:] for s in syms]).astype(np.float64)
    if daily_funding:
        fund = np.column_stack([
            daily_funding[s][-n_days:] if s in daily_funding and len(daily_funding[s]) >= n_days else np.zeros(n_days)
            for s in syms
        ]).astype(np.float64)
    else:
        fund = np.zeros((n_days, n_syms), dtype=np.float64)

    # Daily simple return matrix
    price_ret = np.zeros_like(closes)
    price_ret[1:] = closes[1:] / np.maximum(closes[:-1], 1e-12) - 1.0

    # Build 6 specialists & 9 causal features
    w_bull = np.zeros((n_days, n_syms))
    w_bear = np.zeros((n_days, n_syms))
    w_csmom = np.zeros((n_days, n_syms))
    w_btcdom = np.zeros((n_days, n_syms))
    w_lowvol = np.zeros((n_days, n_syms))
    w_cash = np.zeros((n_days, n_syms))
    feats = np.zeros((n_days, len(FEATURE_NAMES)), dtype=np.float64)

    btc_i = s2i["BTCUSDT"]
    cur_bull = np.zeros(n_syms)
    cur_bear = np.zeros(n_syms)
    cur_mom = np.zeros(n_syms)
    cur_dom = np.zeros(n_syms)
    cur_lv = np.zeros(n_syms)

    for di in range(55, n_days):
        bc = closes[: di + 1, btc_i]
        btc_ma50 = float(bc[-1] / bc[-50:].mean() - 1.0)
        btc_ma20 = float(bc[-1] / bc[-20:].mean() - 1.0)
        btc_ret14 = float(bc[-1] / bc[-15] - 1.0)
        r1 = bc[-31:] / np.maximum(bc[-32:-1], 1e-12) - 1.0
        vol7 = float(np.std(r1[-7:]))
        vol30 = float(np.std(r1[-30:]))
        vol_ratio = vol7 / max(vol30, 1e-4)
        r20 = r1[-20:]
        if np.std(r20[:-1]) > 1e-6 and np.std(r20[1:]) > 1e-6:
            ac = float(np.corrcoef(r20[:-1], r20[1:])[0, 1])
            if math.isnan(ac):
                ac = 0.0
        else:
            ac = 0.0

        c_now = closes[di]
        ma20 = closes[di - 19 : di + 1].mean(axis=0)
        ma50 = closes[di - 49 : di + 1].mean(axis=0)
        r14 = c_now / np.maximum(closes[di - 14], 1e-12) - 1.0
        f3 = fund[max(0, di - 2) : di + 1].mean(axis=0)

        b20 = float(np.mean(c_now > ma20))
        b50 = float(np.mean(c_now > ma50))
        disp = float(np.std(r14))
        afund = float(np.mean(f3)) * 1000.0
        feats[di] = [btc_ma50, btc_ma20, btc_ret14, b20, b50, vol_ratio, afund, disp, ac]

        if di % 3 == 0 or di == n_days - 1:
            bull_cands = sorted(
                [(float(r14[i]), i) for i in range(n_syms) if c_now[i] > ma20[i] and c_now[i] > ma50[i]],
                reverse=True,
            )
            bear_cands = sorted(
                [(float(r14[i]), i) for i in range(n_syms) if c_now[i] < ma20[i] and c_now[i] < ma50[i]]
            )
            mom_cands = sorted([(float(r14[i]), i) for i in range(n_syms)], reverse=True)

            # BTC dominance rotation & Low-vol defensive majors
            alt_r14 = sorted([(float(r14[i]), i) for i in range(n_syms) if i != btc_i])
            r_mat20 = closes[di - 19 : di + 1] / np.maximum(closes[di - 20 : di], 1e-12) - 1.0
            v20 = np.std(r_mat20, axis=0)
            lv_cands = sorted([(float(v20[i]), i) for i in range(n_syms) if c_now[i] > ma50[i]])

            cur_bull = np.zeros(n_syms)
            if bull_cands:
                picks = bull_cands[:6]
                for _, i in picks:
                    cur_bull[i] = 1.0 / max(len(picks), 3)

            cur_bear = np.zeros(n_syms)
            if bear_cands:
                picks = bear_cands[:6]
                for _, i in picks:
                    cur_bear[i] = -1.0 / max(len(picks), 3)

            cur_mom = np.zeros(n_syms)
            for _, i in mom_cands[:3]:
                cur_mom[i] = 0.5 / 3.0
            for _, i in mom_cands[-3:]:
                cur_mom[i] = -0.5 / 3.0

            cur_dom = np.zeros(n_syms)
            if len(alt_r14) >= 4:
                med_alt = float(np.median([x[0] for x in alt_r14]))
                if float(r14[btc_i]) >= med_alt:
                    cur_dom[btc_i] = 0.50
                    for _, i in alt_r14[:4]:
                        cur_dom[i] = -0.50 / 4.0
                else:
                    cur_dom[btc_i] = -0.50
                    for _, i in alt_r14[-4:]:
                        cur_dom[i] = 0.50 / 4.0

            cur_lv = np.zeros(n_syms)
            if lv_cands:
                for _, i in lv_cands[:3]:
                    cur_lv[i] = 1.0 / 3.0

        w_bull[di] = cur_bull
        w_bear[di] = cur_bear
        w_csmom[di] = cur_mom
        w_btcdom[di] = cur_dom
        w_lowvol[di] = cur_lv

    spec_weights = [w_bull, w_bear, w_csmom, w_btcdom, w_lowvol, w_cash]
    n_spec = len(spec_weights)

    # Compute realized net daily return of each specialist
    spec_rets = []
    for w_mat in spec_weights:
        w_prev = np.vstack([np.zeros((1, n_syms)), w_mat[:-1]])
        w_prev2 = np.vstack([np.zeros((2, n_syms)), w_mat[:-2]])
        turnover = np.sum(np.abs(w_prev - w_prev2), axis=1)
        net = np.sum(w_prev * price_ret, axis=1) + np.sum(-w_prev * fund, axis=1) - turnover * fee_one_way
        spec_rets.append(np.clip(net, -0.99, 5.0))

    # 7-day forward vol-normalized target (strictly purged by 8 days before today!)
    fwd7 = np.zeros((n_days, n_spec))
    for k in range(n_spec):
        r = spec_rets[k]
        for di in range(55, n_days - 7):
            win = r[di + 1 : di + 8]
            cum = float(np.prod(1.0 + win) - 1.0)
            sd = float(np.std(win)) + 0.005
            fwd7[di, k] = np.clip(cum / (sd * math.sqrt(7)), -3.0, 3.0)

    tr_end = n_days - 8
    tr_start = max(55, tr_end - train_window)
    if tr_end - tr_start < 40:
        latest_feat_dict = {FEATURE_NAMES[j]: round(float(feats[-1, j]), 5) for j in range(len(FEATURE_NAMES))}
        return "CASH", {n: 0.0 for n in SPECIALIST_NAMES}, {"CASH": 1.0}, {}, latest_feat_dict

    X_tr = feats[tr_start:tr_end]
    Y_tr = fwd7[tr_start:tr_end]
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-6)
    Z_tr = np.clip((X_tr - mu) / sd, -3.5, 3.5)
    Xb = np.hstack([np.ones((len(Z_tr), 1)), Z_tr])
    reg = ridge_lambda * np.eye(Xb.shape[1])
    reg[0, 0] = 0.0
    B = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y_tr)

    z_now = np.clip((feats[-1] - mu) / sd, -3.5, 3.5)
    pred = np.hstack([[1.0], z_now]) @ B

    scores = {SPECIALIST_NAMES[k]: round(float(pred[k]), 4) for k in range(n_spec)}
    pos = np.maximum(0.0, pred[:-1] - 0.05)
    if pos.sum() > 1e-6:
        alloc_arr = pos / pos.sum()
        alloc = {SPECIALIST_NAMES[k]: round(float(alloc_arr[k]), 4) for k in range(n_spec - 1) if alloc_arr[k] > 0.01}
        top_spec = SPECIALIST_NAMES[int(np.argmax(alloc_arr))]
        comb_w = sum(alloc_arr[k] * spec_weights[k][-1] for k in range(n_spec - 1))
        weights = {syms[i]: round(float(comb_w[i]), 4) for i in range(n_syms) if abs(comb_w[i]) > 0.01}
    else:
        alloc = {"CASH": 1.0}
        top_spec = "CASH"
        weights = {}

    latest_feat_dict = {FEATURE_NAMES[j]: round(float(feats[-1, j]), 5) for j in range(len(FEATURE_NAMES))}
    return top_spec, scores, alloc, weights, latest_feat_dict


def fetch_fear_greed() -> tuple[int | None, str]:
    """Fetch latest Crypto Fear & Greed Index (0-100) from alternative.me."""
    try:
        resp = httpx.get("https://api.alternative.me/fng/?limit=1", timeout=5.0)
        if resp.status_code == 200:
            item = resp.json()["data"][0]
            return int(item["value"]), str(item.get("value_classification", "unknown"))
    except Exception as exc:
        logger.debug("Fear & Greed fetch skipped: %s", exc)
    return None, "unknown"


async def fetch_bybit_daily_data(
    symbols: tuple[str, ...] = DEFAULT_UNIVERSE,
    limit: int = 320,
    base_url: str = "https://api.bybit.com",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Fetch daily closes, daily funding sums, and latest prices from Bybit public V5 API."""
    closes: dict[str, np.ndarray] = {}
    funding: dict[str, np.ndarray] = {}
    latest_px: dict[str, float] = {}

    async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
        for sym in symbols:
            try:
                r = await client.get(
                    "/v5/market/kline",
                    params={"category": "linear", "symbol": sym, "interval": "D", "limit": str(limit)},
                )
                payload = r.json()
                rows = payload.get("result", {}).get("list", [])
                if len(rows) < 100:
                    continue
                # Bybit returns newest first -> reverse to chronological order
                rows = list(reversed(rows))
                ts_arr = [int(row[0]) for row in rows]
                c_arr = np.array([float(row[4]) for row in rows], dtype=np.float64)
                closes[sym] = c_arr
                latest_px[sym] = float(c_arr[-1])

                # Optional funding rate history (last 200 8h prints ~ 66 days)
                f_arr = np.zeros(len(rows), dtype=np.float64)
                try:
                    fr = await client.get(
                        "/v5/market/funding/history",
                        params={"category": "linear", "symbol": sym, "limit": "200"},
                    )
                    f_rows = fr.json().get("result", {}).get("list", [])
                    day_idx = {(t // 86_400_000) * 86_400_000: i for i, t in enumerate(ts_arr)}
                    for frow in f_rows:
                        ft = (int(frow["fundingRateTimestamp"]) // 86_400_000) * 86_400_000
                        idx = day_idx.get(ft)
                        if idx is not None:
                            f_arr[idx] += float(frow["fundingRate"])
                except Exception:
                    pass
                funding[sym] = f_arr
            except Exception as exc:
                logger.warning("Failed to fetch daily data for %s: %s", sym, exc)

    return closes, funding, latest_px


async def orchestrate_with_llm(
    reviewer: BaseAIReviewer | None,
    top_specialist: str,
    specialist_scores: dict[str, float],
    raw_weights: dict[str, float],
    features: dict[str, float],
    btc_price: float,
    fear_greed: tuple[int | None, str],
    news_headlines: list[str],
    timeout_seconds: float = 8.0,
) -> tuple[dict[str, float], str, str, float, str]:
    """B-Plan LLM Market Orchestrator: reviews A-Plan weights with live news & Fear/Greed."""
    if reviewer is None:
        return dict(raw_weights), "BYPASS", "RANGE", 1.0, "LLM off/local -> pure A-Plan ML weights"

    fng_val, fng_lbl = fear_greed
    inferred_regime = MarketRegime.RANGE
    if features.get("vol_ratio_7_30", 1.0) > 1.8:
        inferred_regime = MarketRegime.EXTREME_RISK
    elif features.get("btc_ma50", 0.0) > 0.03:
        inferred_regime = MarketRegime.UPTREND
    elif features.get("btc_ma50", 0.0) < -0.03:
        inferred_regime = MarketRegime.DOWNTREND

    ctx = MarketContext(
        symbol="PORTFOLIO_12COIN",
        timestamp_ms=utc_now_ms(),
        current_price=btc_price,
        regime_1h=inferred_regime,
        timeframe_summary={
            "a_plan": {"top_specialist": top_specialist, "scores": specialist_scores},
            "regime_features": features,
            "fear_and_greed": {"value": fng_val, "label": fng_lbl},
        },
        derivatives_data={"avg_funding_bps10": features.get("avg_fund_3d", 0.0)},
        news_headlines=news_headlines,
        proposed_order={"a_plan_target_weights": raw_weights},
    )

    try:
        dec: AIDecision = await asyncio.wait_for(reviewer.assess_regime(ctx), timeout=timeout_seconds)
    except Exception as exc:
        logger.warning("B-Plan LLM orchestrator failed (%s); falling back to A-Plan weights", exc)
        return dict(raw_weights), "FALLBACK", inferred_regime.value, 1.0, f"LLM fallback: {exc}"

    if dec.regime == MarketRegime.EXTREME_RISK or dec.decision == AIDecisionType.REJECT:
        return {}, "REJECT", dec.regime.value, 0.0, dec.reason
    if dec.decision == AIDecisionType.REDUCE:
        mult = max(0.0, min(1.0, float(dec.size_multiplier)))
        scaled = {s: round(w * mult, 4) for s, w in raw_weights.items() if abs(w * mult) > 0.01}
        return scaled, "REDUCE", dec.regime.value, mult, dec.reason
    return dict(raw_weights), "APPROVE", dec.regime.value, 1.0, dec.reason


class AIRegimePaperEngine:
    """Persistent virtual portfolio simulator for A+B Hybrid AI Regime Switching."""

    def __init__(
        self,
        state_path: str | Path = "logs/ai_regime_paper_state.json",
        initial_capital: float = 10_000.0,
        fee_one_way: float = 0.0010,
        rebalance_interval_hours: float = 72.0,
    ) -> None:
        self.state_path = Path(state_path)
        self.initial_capital = float(initial_capital)
        self.fee_one_way = float(fee_one_way)
        self.rebalance_interval_ms = int(rebalance_interval_hours * 3_600_000)

        self.equity: float = self.initial_capital
        self.peak_equity: float = self.initial_capital
        self.max_drawdown_pct: float = 0.0
        self.positions_qty: dict[str, float] = {}
        self.last_prices: dict[str, float] = {}
        self.last_rebalance_ms: int = 0
        self.rebalance_count: int = 0
        self.total_fees_usd: float = 0.0
        self.last_decision: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.equity = float(data.get("equity", self.initial_capital))
            self.peak_equity = float(data.get("peak_equity", self.equity))
            self.max_drawdown_pct = float(data.get("max_drawdown_pct", 0.0))
            self.positions_qty = {k: float(v) for k, v in data.get("positions_qty", {}).items()}
            self.last_prices = {k: float(v) for k, v in data.get("last_prices", {}).items()}
            self.last_rebalance_ms = int(data.get("last_rebalance_ms", 0))
            self.rebalance_count = int(data.get("rebalance_count", 0))
            self.total_fees_usd = float(data.get("total_fees_usd", 0.0))
            self.last_decision = dict(data.get("last_decision", {}))
            self.history = list(data.get("history", []))[-200:]
        except Exception as exc:
            logger.warning("Could not load AI regime paper state: %s", exc)

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": "ai_regime_hybrid_paper",
            "initial_capital": self.initial_capital,
            "equity": round(self.equity, 4),
            "return_pct": round((self.equity / self.initial_capital - 1.0) * 100.0, 2),
            "peak_equity": round(self.peak_equity, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "positions_qty": self.positions_qty,
            "last_prices": self.last_prices,
            "last_rebalance_ms": self.last_rebalance_ms,
            "rebalance_count": self.rebalance_count,
            "total_fees_usd": round(self.total_fees_usd, 4),
            "last_decision": self.last_decision,
            "history": self.history[-200:],
        }
        self.state_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def mark_to_market(self, prices: dict[str, float]) -> float:
        pnl = 0.0
        for sym, qty in self.positions_qty.items():
            px_now = prices.get(sym)
            px_old = self.last_prices.get(sym)
            if px_now is not None and px_old is not None:
                pnl += qty * (px_now - px_old)
            if px_now is not None:
                self.last_prices[sym] = px_now
        self.equity = max(0.0, self.equity + pnl)
        self.peak_equity = max(self.peak_equity, self.equity)
        if self.peak_equity > 0:
            dd = (self.peak_equity - self.equity) / self.peak_equity * 100.0
            self.max_drawdown_pct = max(self.max_drawdown_pct, dd)
        return pnl

    def compute_effective_leverage(
        self,
        realized_ann_vol: float | None = None,
        dd_brake: bool = False,
        vol_target: float = 0.60,
        max_leverage: float = 2.5,
    ) -> float:
        """Compute dynamic leverage multiplier when dd_brake is enabled; 1.0x when disabled."""
        if not dd_brake:
            return 1.0
        lev = 1.0
        if realized_ann_vol is not None and realized_ann_vol > 0.05:
            lev = min(max_leverage, max(0.4, vol_target / realized_ann_vol))
        if self.peak_equity > 0:
            cur_dd = (self.peak_equity - self.equity) / self.peak_equity
            if cur_dd > 0.25:
                lev *= 0.40
            elif cur_dd > 0.15:
                lev *= 0.65
        return round(lev, 4)

    def step(
        self,
        decision: RegimeDecision,
        prices: dict[str, float],
        force_rebalance: bool = False,
        leverage_scale: float = 1.0,
    ) -> bool:
        """Mark to market and rebalance if interval elapsed or EXTREME_RISK cash-out triggered."""
        self.mark_to_market(prices)
        now_ms = decision.timestamp_ms
        is_emergency_cash = decision.llm_decision == "REJECT" and bool(self.positions_qty)
        due = (self.last_rebalance_ms == 0) or ((now_ms - self.last_rebalance_ms) >= self.rebalance_interval_ms)

        scaled_weights = (
            {s: round(w * leverage_scale, 4) for s, w in decision.final_weights.items() if abs(w * leverage_scale) > 1e-4}
            if leverage_scale != 1.0
            else dict(decision.final_weights)
        )

        rebalanced = False
        if force_rebalance or is_emergency_cash or due:
            fee_usd = 0.0
            new_pos: dict[str, float] = {}
            all_syms = set(self.positions_qty.keys()) | set(scaled_weights.keys())
            for sym in all_syms:
                px = prices.get(sym) or self.last_prices.get(sym)
                if not px or px <= 0:
                    continue
                target_w = scaled_weights.get(sym, 0.0)
                target_q = (self.equity * target_w) / px if abs(target_w) > 1e-4 else 0.0
                old_q = self.positions_qty.get(sym, 0.0)
                delta_notional = abs(target_q - old_q) * px
                if delta_notional > 1.0:
                    fee_usd += delta_notional * self.fee_one_way
                if abs(target_q) > 0:
                    new_pos[sym] = target_q
                    self.last_prices[sym] = px

            self.equity = max(0.0, self.equity - fee_usd)
            self.total_fees_usd += fee_usd
            self.positions_qty = new_pos
            self.last_rebalance_ms = now_ms
            self.rebalance_count += 1
            rebalanced = True

        self.last_decision = {
            "timestamp_ms": decision.timestamp_ms,
            "top_specialist": decision.top_specialist,
            "specialist_scores": decision.specialist_scores,
            "specialist_alloc": decision.specialist_alloc,
            "leverage_scale": leverage_scale,
            "final_weights": scaled_weights,
            "fear_greed": f"{decision.fear_greed_value} ({decision.fear_greed_label})",
            "llm_decision": decision.llm_decision,
            "llm_regime": decision.llm_regime,
            "llm_multiplier": decision.llm_multiplier,
            "llm_reason": decision.llm_reason,
        }
        if rebalanced:
            self.history.append({
                "ts": now_ms,
                "equity": round(self.equity, 2),
                "top": decision.top_specialist,
                "llm": decision.llm_decision,
                "lev": leverage_scale,
                "weights": scaled_weights,
            })
        self.save()
        return rebalanced


async def run_ai_regime_paper_loop(
    state_path: str = "logs/ai_regime_paper_state.json",
    initial_capital: float = 10_000.0,
    poll_seconds: int = 300,
    duration: float | None = None,
    ai_config: AIGateConfig | None = None,
    dd_brake: bool = False,
    vol_target: float = 0.60,
    max_leverage: float = 2.5,
) -> int:
    """Run the live A+B Hybrid AI Regime-Switching Paper Trading loop."""
    engine = AIRegimePaperEngine(state_path=state_path, initial_capital=initial_capital)
    news_fetcher = NewsFetcher()

    ai_mode = (os.getenv("MONEYMAKER_AI_MODE") or "gemini").strip().lower()
    reviewer: BaseAIReviewer | None = None
    if ai_mode not in ("off", "local"):
        cfg = ai_config or AIGateConfig(
            enabled=True,
            provider=os.getenv("AI_PROVIDER", "gemini").strip().lower(),  # type: ignore[arg-type]
            model=os.getenv("AI_MODEL", "gemini-flash-lite-latest"),
        )
        try:
            reviewer = create_ai_reviewer(cfg)
        except Exception as exc:
            logger.warning("AI reviewer init skipped (%s); running A-Plan ML mode only.", exc)

    base_url = os.getenv("BYBIT_BASE_URL", "https://api.bybit.com").strip() or "https://api.bybit.com"
    if "demo" in base_url:
        # Public market klines are served cleanly from api.bybit.com
        base_url = "https://api.bybit.com"

    logger.info(
        "Starting A+B Hybrid AI Regime-Switching Paper Engine | equity=$%.2f | dd_brake=%s | state=%s | LLM=%s",
        engine.equity,
        dd_brake,
        state_path,
        reviewer.provider_name if reviewer else "OFF (Pure A-Plan ML)",
    )
    start_t = time.monotonic()
    try:
        while True:
            closes, funding, prices = await fetch_bybit_daily_data(DEFAULT_UNIVERSE, base_url=base_url)
            if len(closes) < 6:
                logger.warning("Insufficient Bybit market data (%d coins); retrying in 30s...", len(closes))
                await asyncio.sleep(30)
                continue

            top_spec, scores, alloc, raw_w, feats = compute_regime_and_weights(closes, funding)
            fng = await asyncio.to_thread(fetch_fear_greed)
            try:
                headlines = await asyncio.to_thread(news_fetcher.fetch_headlines, 6, ["BTC", "ETH"])
            except Exception:
                headlines = []

            final_w, llm_dec, llm_reg, llm_mult, llm_reason = await orchestrate_with_llm(
                reviewer=reviewer,
                top_specialist=top_spec,
                specialist_scores=scores,
                raw_weights=raw_w,
                features=feats,
                btc_price=prices.get("BTCUSDT", 0.0),
                fear_greed=fng,
                news_headlines=headlines,
            )

            btc_c = closes.get("BTCUSDT")
            rv_ann: float | None = None
            if btc_c is not None and len(btc_c) >= 22:
                r20 = btc_c[-20:] / np.maximum(btc_c[-21:-1], 1e-12) - 1.0
                rv_ann = float(np.std(r20, ddof=1)) * math.sqrt(365)
            eff_lev = engine.compute_effective_leverage(
                realized_ann_vol=rv_ann,
                dd_brake=dd_brake,
                vol_target=vol_target,
                max_leverage=max_leverage,
            )

            decision = RegimeDecision(
                timestamp_ms=utc_now_ms(),
                top_specialist=top_spec,
                specialist_scores=scores,
                specialist_alloc=alloc,
                raw_weights=raw_w,
                final_weights=final_w,
                features=feats,
                fear_greed_value=fng[0],
                fear_greed_label=fng[1],
                news_headlines=headlines,
                llm_decision=llm_dec,
                llm_regime=llm_reg,
                llm_multiplier=llm_mult,
                llm_reason=llm_reason,
            )
            rebalanced = engine.step(decision, prices, leverage_scale=eff_lev)
            ret_pct = (engine.equity / engine.initial_capital - 1.0) * 100.0
            logger.info(
                "[AI-REGIME] Equity=$%.2f (%+.2f%%, MDD=%.1f%%) | A-Plan=%s | LLM=%s/%s (%.1fx) | FnG=%s | Rebal=%s | Pos=%d",
                engine.equity,
                ret_pct,
                engine.max_drawdown_pct,
                top_spec,
                llm_dec,
                llm_reg,
                llm_mult,
                f"{fng[0]}({fng[1]})" if fng[0] is not None else "N/A",
                "YES" if rebalanced else "HOLD",
                len(engine.positions_qty),
            )

            if duration is not None and (time.monotonic() - start_t) >= duration:
                break
            await asyncio.sleep(poll_seconds)
    finally:
        news_fetcher.close()
        if reviewer is not None:
            await reviewer.close()
    return 0
