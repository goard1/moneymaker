"""Unit tests for the A+B Hybrid AI Regime-Switching Portfolio Engine."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from src.ai.base import BaseAIReviewer
from src.execution.runner import build_parser
from src.models import AIDecision, AIDecisionType, MarketContext, MarketRegime
from src.strategy.ai_regime_switcher import (
    AIRegimePaperEngine,
    DEFAULT_UNIVERSE,
    RegimeDecision,
    compute_regime_and_weights,
    orchestrate_with_llm,
)


class _DummyReviewer(BaseAIReviewer):
    provider_name = "dummy"

    def __init__(self, decision: AIDecision) -> None:
        self._decision = decision

    async def review_entry(self, context: MarketContext) -> AIDecision:
        return self._decision

    async def assess_regime(self, context: MarketContext) -> AIDecision:
        return self._decision


def _synthetic_daily_closes(n_days: int = 260, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    for i, sym in enumerate(DEFAULT_UNIVERSE):
        drift = 0.0015 if i % 2 == 0 else -0.0005
        rets = rng.normal(drift, 0.03, size=n_days)
        out[sym] = 100.0 * np.cumprod(1.0 + rets)
    return out


def test_compute_regime_and_weights_causal_output() -> None:
    closes = _synthetic_daily_closes(260)
    top, scores, alloc, weights, feats = compute_regime_and_weights(closes)
    assert top in ("BULL_TREND", "BEAR_SHORT", "CS_MOM", "BTC_DOM", "LOW_VOL", "CASH")
    assert set(scores.keys()) == {"BULL_TREND", "BEAR_SHORT", "CS_MOM", "BTC_DOM", "LOW_VOL", "CASH"}
    assert abs(sum(alloc.values()) - 1.0) < 1e-2
    assert len(feats) == 9
    # Gross exposure must be bounded near <= 1.05x
    assert sum(abs(v) for v in weights.values()) <= 1.05


def test_orchestrate_with_llm_approve_reduce_reject() -> None:
    raw_w = {"BTCUSDT": 0.4, "ETHUSDT": -0.3}
    feats = {"btc_ma50": 0.05, "vol_ratio_7_30": 1.0, "avg_fund_3d": 0.0}

    # 1. APPROVE -> unchanged weights
    rev_ok = _DummyReviewer(
        AIDecision(decision=AIDecisionType.APPROVE, size_multiplier=1.0, regime=MarketRegime.UPTREND, reason="Healthy")
    )
    w_ok, dec_ok, reg_ok, mult_ok, _ = asyncio.run(
        orchestrate_with_llm(rev_ok, "BULL_TREND", {"BULL_TREND": 0.4}, raw_w, feats, 90000.0, (62, "Greed"), [])
    )
    assert w_ok == raw_w and dec_ok == "APPROVE" and reg_ok == "UPTREND" and mult_ok == 1.0

    # 2. REDUCE -> scaled weights
    rev_red = _DummyReviewer(
        AIDecision(decision=AIDecisionType.REDUCE, size_multiplier=0.5, regime=MarketRegime.RANGE, reason="Caution")
    )
    w_red, dec_red, _, mult_red, _ = asyncio.run(
        orchestrate_with_llm(rev_red, "CS_MOM", {"CS_MOM": 0.3}, raw_w, feats, 90000.0, (50, "Neutral"), [])
    )
    assert dec_red == "REDUCE" and mult_red == pytest.approx(0.5)
    assert w_red["BTCUSDT"] == pytest.approx(0.2) and w_red["ETHUSDT"] == pytest.approx(-0.15)

    # 3. EXTREME_RISK / REJECT -> 100% CASH
    rev_rej = _DummyReviewer(
        AIDecision(decision=AIDecisionType.REJECT, size_multiplier=0.0, regime=MarketRegime.EXTREME_RISK, reason="Shock")
    )
    w_rej, dec_rej, reg_rej, mult_rej, _ = asyncio.run(
        orchestrate_with_llm(rev_rej, "BULL_TREND", {"BULL_TREND": 0.4}, raw_w, feats, 90000.0, (12, "Extreme Fear"), ["Hack!"])
    )
    assert w_rej == {} and dec_rej == "REJECT" and reg_rej == "EXTREME_RISK" and mult_rej == 0.0

    # 4. Bypass when reviewer is None
    w_bp, dec_bp, _, _, _ = asyncio.run(
        orchestrate_with_llm(None, "CS_MOM", {}, raw_w, feats, 90000.0, (None, "unknown"), [])
    )
    assert w_bp == raw_w and dec_bp == "BYPASS"


def test_paper_engine_rebalance_mtm_emergency_cash_and_reload(tmp_path: Path) -> None:
    state_file = tmp_path / "ai_regime_state.json"
    eng = AIRegimePaperEngine(state_path=state_file, initial_capital=10_000.0, fee_one_way=0.001)

    t0 = 1_700_000_000_000
    d1 = RegimeDecision(
        timestamp_ms=t0,
        top_specialist="BULL_TREND",
        specialist_scores={"BULL_TREND": 0.5},
        specialist_alloc={"BULL_TREND": 1.0},
        raw_weights={"BTCUSDT": 0.5},
        final_weights={"BTCUSDT": 0.5},
        features={},
        llm_decision="APPROVE",
        llm_regime="UPTREND",
        llm_multiplier=1.0,
    )
    assert eng.step(d1, {"BTCUSDT": 50_000.0}) is True
    assert eng.positions_qty["BTCUSDT"] == pytest.approx(0.1)
    assert eng.equity == pytest.approx(9_995.0)  # $5,000 notional * 0.10% fee = $5

    # Price rises +10% to $55,000 -> +$500 PnL, then LLM triggers EXTREME_RISK cash-out before 72h!
    d2 = RegimeDecision(
        timestamp_ms=t0 + 3_600_000,
        top_specialist="CASH",
        specialist_scores={"CASH": 0.0},
        specialist_alloc={"CASH": 1.0},
        raw_weights={},
        final_weights={},
        features={},
        llm_decision="REJECT",
        llm_regime="EXTREME_RISK",
        llm_multiplier=0.0,
        llm_reason="Emergency macro shock",
    )
    assert eng.step(d2, {"BTCUSDT": 55_000.0}) is True
    assert eng.positions_qty == {}
    assert eng.equity > 10_480.0

    # Reload from persisted JSON
    eng2 = AIRegimePaperEngine(state_path=state_file, initial_capital=10_000.0)
    assert eng2.equity == pytest.approx(eng.equity, rel=1e-4)
    assert eng2.rebalance_count == 2


def test_dd_brake_leverage_scaling(tmp_path: Path) -> None:
    eng = AIRegimePaperEngine(state_path=tmp_path / "dd.json", initial_capital=10_000.0)
    # Disabled -> always 1.0
    assert eng.compute_effective_leverage(realized_ann_vol=0.30, dd_brake=False) == 1.0
    # Enabled at peak, vol=0.60 -> 1.0x
    assert eng.compute_effective_leverage(realized_ann_vol=0.60, dd_brake=True, vol_target=0.60, max_leverage=2.5) == 1.0
    # Enabled at -20% drawdown -> 0.65x brake
    eng.peak_equity = 10_000.0
    eng.equity = 8_000.0
    assert eng.compute_effective_leverage(realized_ann_vol=0.60, dd_brake=True, vol_target=0.60, max_leverage=2.5) == pytest.approx(0.65)
    # Enabled at -30% drawdown -> 0.40x brake
    eng.equity = 7_000.0
    assert eng.compute_effective_leverage(realized_ann_vol=0.60, dd_brake=True, vol_target=0.60, max_leverage=2.5) == pytest.approx(0.40)


def test_runner_cli_accepts_ai_regime() -> None:
    parser = build_parser()
    args = parser.parse_args(["ai-regime", "--capital", "5000", "--poll-seconds", "60", "--dd-brake"])
    assert args.command == "ai-regime"
    assert args.capital == 5000.0
    assert args.poll_seconds == 60
    assert args.dd_brake is True
