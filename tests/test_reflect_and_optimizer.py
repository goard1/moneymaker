"""Tests for ReflectAgent (arXiv:2510.08068) and AlphaOptimizer."""

from __future__ import annotations

from pathlib import Path

from src.ai.reflector import ReflectAgent, load_reflection
from src.backtest.optimizer import AlphaOptimizer


def test_reflect_agent_computes_metrics_and_persists(tmp_path: Path) -> None:
    bot_state = {
        "recent_trades": [
            {"symbol": "BTCUSDT", "action": "CLOSE_TP", "pnl": 42.5},
            {"symbol": "BTCUSDT", "action": "CLOSE_TP", "pnl": 18.0},
            {"symbol": "ETHUSDT", "action": "CLOSE_TP", "pnl": 25.0},
            {"symbol": "SOLUSDT", "action": "TIME_EXIT", "pnl": -12.0},
        ],
        "ai_desk": {"recent_tickets": []},
    }
    agent = ReflectAgent()
    rep = agent.reflect(tmp_path, bot_state=bot_state, use_llm=False)

    assert rep.trades_analyzed == 4
    assert rep.win_rate_pct == 75.0
    assert rep.profit_factor > 1.4
    assert rep.risk_multiplier == 1.15
    assert rep.recommended_bias == "OPPORTUNISTIC"
    assert "Reflect 에이전트 매매 복기 요약" in rep.prompt_injection

    loaded = load_reflection(tmp_path)
    assert loaded is not None
    assert loaded.trades_analyzed == 4
    assert loaded.risk_multiplier == 1.15


def test_reflect_agent_defensive_on_losses_and_high_layers(tmp_path: Path) -> None:
    bot_state = {
        "recent_trades": [
            {"symbol": "BTCUSDT", "action": "CLOSE_TP", "pnl": -30.0},
            {"symbol": "BTCUSDT", "action": "CLOSE_TP", "pnl": -25.0},
            {"symbol": "BTCUSDT", "action": "CLOSE_TP", "pnl": 10.0},
        ],
        "ai_desk": {
            "recent_tickets": [
                {"symbol": "BTCUSDT", "layer": 4},
                {"symbol": "BTCUSDT", "layer": 5},
            ]
        },
    }
    rep = ReflectAgent().reflect(tmp_path, bot_state=bot_state, use_llm=False)

    assert rep.recommended_bias == "DEFENSIVE"
    assert rep.risk_multiplier < 0.70
    assert any("L4+" in c for c in rep.verbal_critiques)


def test_alpha_optimizer_ranks_presets() -> None:
    results = AlphaOptimizer().optimize(symbol="BTCUSDT", start_price=60_000.0, num_candles=720)
    assert len(results) == 5
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(r.name for r in results)


def test_alpha_optimizer_optuna_runs() -> None:
    results = AlphaOptimizer().optimize_optuna(
        symbol="BTCUSDT",
        start_price=60_000.0,
        num_candles=720,
        n_trials=4,
    )
    assert len(results) == 4
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(r.name.startswith("Optuna Trial") for r in results)
