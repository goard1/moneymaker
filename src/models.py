"""Shared domain models and configuration schemas for Moneymaker."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class Side(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class MarketRegime(str, Enum):
    RANGE = "RANGE"
    UPTREND = "UPTREND"
    DOWNTREND = "DOWNTREND"
    EXTREME_RISK = "EXTREME_RISK"


class AIDecisionType(str, Enum):
    APPROVE = "APPROVE"
    REDUCE = "REDUCE"
    REJECT = "REJECT"


class OrderAction(str, Enum):
    OPEN_LAYER = "OPEN_LAYER"
    CLOSE_TP = "CLOSE_TP"
    PARTIAL_UNWIND = "PARTIAL_UNWIND"
    TIME_EXIT = "TIME_EXIT"
    CIRCUIT_BREAKER = "CIRCUIT_BREAKER"


class Candle(BaseModel):
    timestamp: int  # Unix ms
    open: float
    high: float
    low: float
    close: float
    volume: float


class IndicatorsSnapshot(BaseModel):
    ema_fast: float
    ema_slow: float
    ema_macro: float | None = None
    atr: float
    rsi: float
    adx: float
    volume_sma: float | None = None
    bb_squeeze: bool = False


class StructureSnapshot(BaseModel):
    """Causal diagonal trendline (빗각) + horizontal range box market structure snapshot."""

    support_1h: float | None = None
    resistance_1h: float | None = None
    support_slope_1h: float | None = None
    resistance_slope_1h: float | None = None
    support_4h: float | None = None
    resistance_4h: float | None = None
    box_low: float | None = None
    box_high: float | None = None
    box_position_pct: float | None = None
    near_support: bool = False
    near_resistance: bool = False
    support_broken: bool = False
    resistance_broken: bool = False

    def as_dict(self) -> dict[str, float | bool | None]:
        return self.model_dump()


class PositionLeg(BaseModel):
    symbol: str
    side: Side
    layers: int = 0
    qty: float = 0.0
    avg_price: float = 0.0
    last_entry_price: float = 0.0
    last_entry_qty: float = 0.0
    first_entry_time_ms: int | None = None
    accumulated_funding: float = 0.0
    accumulated_fees: float = 0.0
    trailing_active: bool = False
    trailing_extreme_price: float | None = None

    @property
    def is_open(self) -> bool:
        return self.qty > 0 and self.layers > 0

    def notional(self, mark_price: float) -> float:
        return self.qty * mark_price

    def unrealized_pnl(self, mark_price: float) -> float:
        if not self.is_open:
            return 0.0
        if self.side == Side.LONG:
            return (mark_price - self.avg_price) * self.qty
        return (self.avg_price - mark_price) * self.qty


class SymbolPositions(BaseModel):
    symbol: str
    long_leg: PositionLeg
    short_leg: PositionLeg

    @classmethod
    def empty(cls, symbol: str) -> "SymbolPositions":
        return cls(
            symbol=symbol,
            long_leg=PositionLeg(symbol=symbol, side=Side.LONG),
            short_leg=PositionLeg(symbol=symbol, side=Side.SHORT),
        )

    def get_leg(self, side: Side) -> PositionLeg:
        return self.long_leg if side == Side.LONG else self.short_leg

    def opposite_leg(self, side: Side) -> PositionLeg:
        return self.short_leg if side == Side.LONG else self.long_leg


class OrderIntent(BaseModel):
    symbol: str
    side: Side
    action: OrderAction
    qty: float
    limit_price: float | None = None
    is_maker: bool = True
    target_layer: int = 0
    is_countertrend: bool = False
    requires_ai_review: bool = False
    reason: str = ""


class AIDecision(BaseModel):
    decision: AIDecisionType
    size_multiplier: float = Field(default=1.0, ge=0.0, le=1.0)
    regime: MarketRegime = MarketRegime.RANGE
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reason: str = ""
    latency_ms: float = 0.0
    provider: str = "unknown"
    is_fallback: bool = False


class MarketContext(BaseModel):
    symbol: str
    timestamp_ms: int
    current_price: float
    regime_1h: MarketRegime
    timeframe_summary: dict[str, dict[str, Any]] = Field(default_factory=dict)
    position_state: dict[str, Any] = Field(default_factory=dict)
    derivatives_data: dict[str, Any] = Field(default_factory=dict)
    news_headlines: list[str] = Field(default_factory=list)
    proposed_order: dict[str, Any] = Field(default_factory=dict)


class TradeRecord(BaseModel):
    timestamp_ms: int
    symbol: str
    side: Side
    action: OrderAction
    layer: int
    price: float
    qty: float
    fee: float = 0.0
    realized_pnl: float = 0.0
    funding_pnl: float = 0.0
    reason: str = ""


class BacktestResult(BaseModel):
    initial_capital: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    win_rate_pct: float
    total_trades: int
    closing_trades: int
    liquidations: int
    circuit_breakers: int
    max_layer_reached: int
    total_fees_paid: float
    total_funding_paid: float
    partial_unwind_count: int
    trades: list[TradeRecord] = Field(default_factory=list)
    equity_curve: list[tuple[int, float]] = Field(default_factory=list)
    layer_distribution: dict[int, int] = Field(default_factory=dict)
    sweep_count: int = 0
    vault_swept_total: float = 0.0
    blowup_count: int = 0
    total_capital_injected: float = 0.0
    fill_model: str = "optimistic"
    entry_orders_placed: int = 0
    entry_orders_expired: int = 0
    tp_touch_no_fill: int = 0


class SymbolConfig(BaseModel):
    allocation: float
    qty_step: float
    min_qty: float
    tick_size: float


class ExchangeConfig(BaseModel):
    name: str = "bybit"
    testnet: bool = True
    hedge_mode: bool = True
    margin_mode: Literal["cross", "isolated"] = "isolated"
    leverage: int = 10
    maker_fee_rate: float = 0.0002
    taker_fee_rate: float = 0.00055
    maintenance_margin_rate: float = 0.005
    poll_interval_seconds: float = 15.0
    preplace_tp_orders: bool = True


class StrategyParams(BaseModel):
    ema_fast: int = 20
    ema_slow: int = 50
    ema_macro: int = 200
    atr_period: int = 14
    rsi_period: int = 14
    adx_period: int = 14
    adx_trend_threshold: float = 25.0
    entry_atr_mult: float = 1.0
    rsi_oversold: float = 32.0
    rsi_overbought: float = 68.0
    base_notional_pct: float = 0.02
    martingale_mult: float = 1.5
    max_layers: int = 6
    layer_atr_gaps: list[float] = Field(default_factory=lambda: [1.2, 1.8, 2.7, 4.0, 5.5])
    reversal_required_from_layer: int = 3
    block_countertrend_dca: bool = False
    macro_bull_disable_short: bool = False
    structure_filter_enabled: bool = False
    structure_block_bad_zone_l1: bool = True
    structure_require_touch_l1: bool = False
    structure_pause_dca_on_break: bool = True
    structure_box_long_max: float = 0.75
    structure_box_short_min: float = 0.25
    structure_touch_atr: float = 0.8
    structure_break_atr: float = 0.5
    structure_sizing_enabled: bool = False
    structure_favorable_mult: float = 1.25
    structure_unfavorable_mult: float = 0.50
    structure_box_fav_long_max: float = 0.30
    structure_box_fav_short_min: float = 0.70
    tp_light_mode: Literal["trailing", "maker_fixed"] = "trailing"
    tp_light_maker_pct: float = 0.005
    tp_light_activation_atr: float = 1.0
    tp_light_trail_atr: float = 0.3
    tp_mid_layer: int = 3
    tp_mid_pct: float = 0.005
    tp_heavy_extra_pct: float = 0.0015
    partial_unwind_ratio: float = 0.60
    partial_unwind_min_opp_layer: int = 3
    vol_boost_enabled: bool = False
    vol_atr_pct_high: float = 0.0045
    vol_atr_pct_low: float = 0.0015
    vol_high_mult: float = 1.20
    vol_low_mult: float = 0.80
    bb_squeeze_filter_enabled: bool = False
    bb_squeeze_lookback: int = 48
    bb_squeeze_percentile: float = 0.25
    bb_squeeze_breakout_atr_mult: float = 1.5


class ProfitSweepConfig(BaseModel):
    enabled: bool = False
    wallet_unit: float = 1000.0
    sweep_target: float = 2000.0
    auto_refill_on_blowup: bool = True
    blowup_floor_pct: float = 0.15
    compound_enabled: bool = False
    compound_mode: Literal["reinvest_cap", "step_10pct", "ratchet_10pct"] = "reinvest_cap"
    compound_wallet_pct: float = 0.10
    compound_reinvest_pct: float = 0.25
    compound_max_mult: float = 3.0
    compound_reset_on_blowup: bool = True


class RiskParams(BaseModel):
    initial_capital: float = 1000.0
    max_symbol_margin_pct: float = 0.30
    max_account_effective_leverage: float = 8.0
    max_hold_hours: float = 72.0
    circuit_breaker_dd_pct: float = 0.20
    circuit_breaker_max_loss_usd: float = 0.0
    circuit_breaker_cooldown_hours: float = 6.0
    profit_sweep: ProfitSweepConfig = Field(default_factory=ProfitSweepConfig)


class AIGateConfig(BaseModel):
    enabled: bool = True
    provider: Literal["gemini", "openai", "claude"] = "gemini"
    model: str = "gemini-2.5-flash"
    timeout_seconds: float = 3.0
    regime_refresh_minutes: int = 30
    ai_required_from_layer: int = 3
    require_ai_on_countertrend: bool = True
    # When True, Layer-1 entries are gated at 0ms latency against the periodic AI
    # news & market-regime verdict (UPTREND blocks L1 SHORT, DOWNTREND blocks L1 LONG,
    # EXTREME_RISK blocks both).
    block_countertrend_l1: bool = False
    fail_safe_on_error: AIDecisionType = AIDecisionType.REJECT
    # Only controls shadow LOGGING of REJECT/REDUCE decisions. AI REJECT always blocks the entry.
    shadow_mode: bool = True
    # What to do with a high-risk entry when the API budget/cooldown guard blocks the LLM call.
    # None = follow fail_safe_on_error (REJECT by default).
    budget_exhausted_action: AIDecisionType | None = None
    desk_enabled: bool = True
    gate_min_score: float = 0.50
    max_calls_per_hour: int = 12
    max_calls_per_day: int = 100
    daily_budget_usd: float = 0.50
    symbol_cooldown_seconds: int = 180
    # Background AI calls (periodic regime checks) have their OWN quota and never
    # count against the entry-review limits above (max_calls_*, daily_budget_usd).
    background_max_calls_per_hour: int = 8
    background_max_calls_per_day: int = 96
    background_budget_usd: float = 0.15
    # One quick retry of an entry review after a transient provider error
    # (e.g. 429 rate limit), if enough of timeout_seconds is left.
    entry_review_retry: bool = True
    entry_cache_ttl_seconds: int = 180
    krw_per_usd: float = 1400.0


class BacktestParams(BaseModel):
    """Fill realism for the backtest engine.

    ``conservative`` (default) mirrors the live runner: a maker entry rests at the
    signal bar's close and only fills if a LATER bar trades strictly through it
    within ``entry_fill_timeout_minutes`` (otherwise it is cancelled, like the live
    3-minute stale-order guard), and a maker take-profit only fills when price
    trades strictly through the TP (a bare touch is not a fill).
    ``optimistic`` reproduces the legacy behaviour (every maker order fills at its
    price on touch / immediately) for comparison with older reports.
    """

    fill_model: Literal["conservative", "optimistic"] = "conservative"
    entry_fill_timeout_minutes: int = 3


class AppConfig(BaseModel):
    exchange: ExchangeConfig = Field(default_factory=ExchangeConfig)
    symbols: dict[str, SymbolConfig] = Field(default_factory=dict)
    strategy: StrategyParams = Field(default_factory=StrategyParams)
    risk: RiskParams = Field(default_factory=RiskParams)
    ai_gate: AIGateConfig = Field(default_factory=AIGateConfig)
    backtest: BacktestParams = Field(default_factory=BacktestParams)

    @classmethod
    def from_yaml(cls, path: str | Path = "config/settings.yaml") -> "AppConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)


def utc_now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)
