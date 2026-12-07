"""Systematic Alpha & Strategy Parameter Optimizer (AlphaAgent / PPO inspired).

Evaluates multiple candidate strategy parameter sets on 1m OHLCV candles using
HedgeBacktestEngine and ranks them by risk-adjusted score (Sharpe proxy + return - MDD penalty).
"""

from __future__ import annotations

from pathlib import Path
import math
from typing import Any

from pydantic import BaseModel, Field

from src.backtest.engine import HedgeBacktestEngine
from src.data.synthetic import generate_synthetic_1m_candles
from src.models import AppConfig, Candle, SymbolConfig


class AlphaCandidateResult(BaseModel):
    """Single evaluated strategy preset result."""

    name: str
    description: str
    params: dict[str, Any] = Field(default_factory=dict)
    total_return_pct: float
    max_drawdown_pct: float
    win_rate_pct: float
    closing_trades: int
    sharpe_proxy: float
    score: float


def _compute_sharpe_proxy(equity_curve: list[tuple[int, float]]) -> float:
    if len(equity_curve) < 5:
        return 0.0
    equities = [float(pt[1]) for pt in equity_curve]
    rets: list[float] = []
    for i in range(1, len(equities)):
        prev = equities[i - 1]
        if prev > 1e-9:
            rets.append((equities[i] - prev) / prev)
    if len(rets) < 2:
        return 0.0
    mean_r = sum(rets) / len(rets)
    var_r = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
    std_r = math.sqrt(var_r)
    if std_r <= 1e-12:
        return 0.0
    # Annualize assuming 15m/60m sampling points in equity curve (~35,000 bars/yr -> sqrt(35000) ~ 187)
    return (mean_r / std_r) * 187.0


DEFAULT_ALPHA_CANDIDATES: list[dict[str, Any]] = [
    {
        "name": "균형 기본형 (Balanced)",
        "description": "RSI 32/68 · 1.5x 마틴 · 트레일링 TP",
        "overrides": {
            "rsi_oversold": 32.0,
            "rsi_overbought": 68.0,
            "martingale_mult": 1.5,
            "max_layers": 6,
            "tp_light_mode": "trailing",
            "structure_filter_enabled": False,
        },
    },
    {
        "name": "구조 필터 추세형 (Struct+Trend)",
        "description": "빗각/박스권 구조 필터 ON · 순방향 가중 1.25x",
        "overrides": {
            "rsi_oversold": 35.0,
            "rsi_overbought": 65.0,
            "martingale_mult": 1.4,
            "max_layers": 5,
            "structure_filter_enabled": True,
            "structure_sizing_enabled": True,
            "tp_light_mode": "trailing",
        },
    },
    {
        "name": "고속 메이커 스캘핑 (Fast Maker)",
        "description": "고정 0.5% 메이커 익절 · 빠른 회전율",
        "overrides": {
            "rsi_oversold": 38.0,
            "rsi_overbought": 62.0,
            "martingale_mult": 1.35,
            "max_layers": 5,
            "tp_light_mode": "maker_fixed",
            "tp_light_maker_pct": 0.005,
            "structure_filter_enabled": False,
        },
    },
    {
        "name": "보수적 방어형 (Low MDD Guard)",
        "description": "역추세 물타기 차단 · 최대 4단 제한",
        "overrides": {
            "rsi_oversold": 28.0,
            "rsi_overbought": 72.0,
            "martingale_mult": 1.25,
            "max_layers": 4,
            "block_countertrend_dca": True,
            "structure_filter_enabled": True,
        },
    },
    {
        "name": "공격적 박스 돌파 (Box Breakout)",
        "description": "강한 모멘텀 진입 · 빠른 트레일링 활성화",
        "overrides": {
            "rsi_oversold": 40.0,
            "rsi_overbought": 60.0,
            "martingale_mult": 1.6,
            "max_layers": 5,
            "tp_light_activation_atr": 0.8,
            "tp_light_trail_atr": 0.25,
        },
    },
]


DEFAULT_PRESET = "config/settings_sweep_aggressive.yaml"


class AlphaOptimizer:
    """Runs fast multi-preset backtests to discover top risk-adjusted setups."""

    def optimize(
        self,
        symbol: str = "BTCUSDT",
        candles_1m: list[Candle] | None = None,
        start_price: float = 60_000.0,
        num_candles: int = 2_880,
        base_config: AppConfig | None = None,
    ) -> list[AlphaCandidateResult]:
        if base_config is not None:
            cfg_base = base_config.model_copy(deep=True)
        elif Path(DEFAULT_PRESET).exists():
            cfg_base = AppConfig.from_yaml(DEFAULT_PRESET)
        else:
            cfg_base = AppConfig()
            cfg_base.risk.initial_capital = max(cfg_base.risk.initial_capital, 10_000.0)
        existing_sym_cfg = cfg_base.symbols.get(symbol)
        if existing_sym_cfg is None:
            tick = 0.1 if start_price >= 1000 else 0.01 if start_price >= 10 else 0.0001
            existing_sym_cfg = SymbolConfig(
                allocation=1.0,
                qty_step=0.001,
                min_qty=0.001,
                tick_size=tick,
            )
        else:
            existing_sym_cfg = existing_sym_cfg.model_copy(update={"allocation": 1.0})
        cfg_base.symbols = {symbol: existing_sym_cfg}

        data_1m = (
            candles_1m
            if candles_1m and len(candles_1m) >= 300
            else generate_synthetic_1m_candles(
                num_candles=num_candles,
                start_price=max(1.0, start_price),
                regime="mixed",
                seed=42,
            )
        )
        candles_by_sym = {symbol: data_1m}

        results: list[AlphaCandidateResult] = []
        for cand in DEFAULT_ALPHA_CANDIDATES:
            cfg = cfg_base.model_copy(deep=True)
            for k, v in cand["overrides"].items():
                if hasattr(cfg.strategy, k):
                    setattr(cfg.strategy, k, v)

            engine = HedgeBacktestEngine(cfg)
            bt = engine.run(candles_by_sym, use_ai_gate=False)
            sharpe = _compute_sharpe_proxy(bt.equity_curve)
            # Risk-adjusted composite score
            score = bt.total_return_pct - 0.65 * bt.max_drawdown_pct + 0.5 * max(-3.0, min(5.0, sharpe))
            results.append(
                AlphaCandidateResult(
                    name=cand["name"],
                    description=cand["description"],
                    params=cand["overrides"],
                    total_return_pct=round(bt.total_return_pct, 2),
                    max_drawdown_pct=round(bt.max_drawdown_pct, 2),
                    win_rate_pct=round(bt.win_rate_pct, 2),
                    closing_trades=bt.closing_trades,
                    sharpe_proxy=round(sharpe, 2),
                    score=round(score, 2),
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def optimize_optuna(
        self,
        symbol: str = "BTCUSDT",
        candles_1m: list[Candle] | None = None,
        start_price: float = 60_000.0,
        num_candles: int = 1_440,
        n_trials: int = 10,
        regime: str = "mixed",
        base_config: AppConfig | None = None,
    ) -> list[AlphaCandidateResult]:
        """Run Optuna TPE Bayesian optimization over strategy hyperparameters (falls back to seeded search if optuna is not installed)."""
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            has_optuna = True
        except ModuleNotFoundError:
            optuna = None  # type: ignore[assignment]
            has_optuna = False

        if base_config is not None:
            cfg_base = base_config.model_copy(deep=True)
        elif Path(DEFAULT_PRESET).exists():
            cfg_base = AppConfig.from_yaml(DEFAULT_PRESET)
        else:
            cfg_base = AppConfig()
            cfg_base.risk.initial_capital = max(cfg_base.risk.initial_capital, 10_000.0)

        existing_sym_cfg = cfg_base.symbols.get(symbol)
        if existing_sym_cfg is None:
            tick = 0.1 if start_price >= 1000 else 0.01 if start_price >= 10 else 0.0001
            existing_sym_cfg = SymbolConfig(
                allocation=1.0,
                qty_step=0.001,
                min_qty=0.001,
                tick_size=tick,
            )
        else:
            existing_sym_cfg = existing_sym_cfg.model_copy(update={"allocation": 1.0})
        cfg_base.symbols = {symbol: existing_sym_cfg}

        data_1m = (
            candles_1m
            if candles_1m and len(candles_1m) >= 300
            else generate_synthetic_1m_candles(
                num_candles=num_candles,
                start_price=max(1.0, start_price),
                regime=regime,
                seed=42,
            )
        )
        candles_by_sym = {symbol: data_1m}
        trial_results: list[AlphaCandidateResult] = []

        def evaluate_params(
            trial_num: int,
            rsi_os: int,
            rsi_ob: int,
            mart_mult: float,
            max_layers: int,
            struct_on: bool,
            tp_mode: str,
        ) -> float:
            overrides = {
                "rsi_oversold": float(rsi_os),
                "rsi_overbought": float(rsi_ob),
                "martingale_mult": round(float(mart_mult), 2),
                "max_layers": int(max_layers),
                "structure_filter_enabled": bool(struct_on),
                "tp_light_mode": str(tp_mode),
            }
            cfg = cfg_base.model_copy(deep=True)
            for k, v in overrides.items():
                if hasattr(cfg.strategy, k):
                    setattr(cfg.strategy, k, v)

            bt = HedgeBacktestEngine(cfg).run(candles_by_sym, use_ai_gate=False)
            sharpe = _compute_sharpe_proxy(bt.equity_curve)
            score = bt.total_return_pct - 0.65 * bt.max_drawdown_pct + 0.5 * max(-3.0, min(5.0, sharpe))
            prefix = "Optuna Trial" if has_optuna else "Alpha Search"
            trial_results.append(
                AlphaCandidateResult(
                    name=f"{prefix} #{trial_num + 1}",
                    description=f"RSI {rsi_os}/{rsi_ob} · 마틴 {mart_mult:.1f}x · 최대{max_layers}단 · {'구조ON' if struct_on else '구조OFF'} · {tp_mode}",
                    params=overrides,
                    total_return_pct=round(bt.total_return_pct, 2),
                    max_drawdown_pct=round(bt.max_drawdown_pct, 2),
                    win_rate_pct=round(bt.win_rate_pct, 2),
                    closing_trades=bt.closing_trades,
                    sharpe_proxy=round(sharpe, 2),
                    score=round(score, 2),
                )
            )
            return score

        if has_optuna and optuna is not None:
            def objective(trial: Any) -> float:
                return evaluate_params(
                    trial.number,
                    trial.suggest_int("rsi_oversold", 26, 40, step=2),
                    trial.suggest_int("rsi_overbought", 60, 74, step=2),
                    trial.suggest_float("martingale_mult", 1.2, 1.7, step=0.1),
                    trial.suggest_int("max_layers", 3, 6),
                    trial.suggest_categorical("structure_filter_enabled", [True, False]),
                    trial.suggest_categorical("tp_light_mode", ["trailing", "maker_fixed"]),
                )

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42),
            )
            study.optimize(objective, n_trials=max(3, n_trials))
        else:
            import random
            rng = random.Random(42)
            for idx in range(max(3, n_trials)):
                evaluate_params(
                    idx,
                    rng.choice([26, 28, 30, 32, 34, 36, 38, 40]),
                    rng.choice([60, 62, 64, 66, 68, 70, 72, 74]),
                    rng.choice([1.2, 1.3, 1.4, 1.5, 1.6, 1.7]),
                    rng.choice([3, 4, 5, 6]),
                    rng.choice([True, False]),
                    rng.choice(["trailing", "maker_fixed"]),
                )

        trial_results.sort(key=lambda r: r.score, reverse=True)
        return trial_results[:5]
