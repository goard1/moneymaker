"""Hybrid AI Review Gate: periodic regime cache, fail-safe entry veto, and shadow logger."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.ai.base import BaseAIReviewer
from src.ai.desk import TradingDesk
from src.models import (
    AIDecision,
    AIDecisionType,
    AIGateConfig,
    MarketContext,
    MarketRegime,
    OrderAction,
    OrderIntent,
    Side,
    utc_now_ms,
)

logger = logging.getLogger(__name__)

EXIT_OR_RISK_ACTIONS: frozenset[OrderAction] = frozenset(
    {
        OrderAction.CLOSE_TP,
        OrderAction.PARTIAL_UNWIND,
        OrderAction.TIME_EXIT,
        OrderAction.CIRCUIT_BREAKER,
    }
)


class CachedRegime(BaseModel):
    """Cached periodic market regime judgment for a symbol."""

    regime: MarketRegime
    reason: str = ""
    updated_at_ms: int
    provider: str = "unknown"
    is_fallback: bool = False


class ShadowEvent(BaseModel):
    """Counterfactual record for an AI REJECT or REDUCE decision."""

    event_id: str
    timestamp_ms: int
    symbol: str
    side: Side
    action: OrderAction
    target_layer: int
    original_qty: float
    executed_qty: float
    avoided_qty: float
    entry_price: float
    decision: AIDecisionType
    size_multiplier: float
    regime: MarketRegime
    confidence: float
    reason: str
    provider: str
    is_fallback: bool = False
    evaluated: bool = False
    eval_timestamp_ms: int | None = None
    eval_price: float | None = None
    counterfactual_pnl: float | None = None
    avoided_pnl: float | None = None
    counterfactual_return_pct: float | None = None


class ShadowLogger:
    """Records AI REJECT/REDUCE decisions to JSONL and evaluates counterfactual PnL."""

    def __init__(
        self,
        log_path: str | Path = "logs/ai_shadow.jsonl",
        eval_horizon_ms: int = 3_600_000,
    ) -> None:
        self.log_path = Path(log_path)
        self.eval_horizon_ms = eval_horizon_ms
        self.events: list[ShadowEvent] = []

    def _append_event_to_disk(self, event: ShadowEvent) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")

    def _rewrite_disk(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as f:
            for ev in self.events:
                f.write(ev.model_dump_json() + "\n")

    def log_event(
        self,
        intent: OrderIntent,
        context: MarketContext,
        decision: AIDecision,
    ) -> ShadowEvent:
        """Record a REJECT or REDUCE shadow event to memory and JSONL."""
        executed_qty = (
            0.0
            if decision.decision == AIDecisionType.REJECT
            else max(0.0, intent.qty * decision.size_multiplier)
        )
        avoided_qty = max(0.0, intent.qty - executed_qty)
        entry_price = (
            intent.limit_price if intent.limit_price is not None else context.current_price
        )
        timestamp_ms = context.timestamp_ms if context.timestamp_ms > 0 else utc_now_ms()

        event = ShadowEvent(
            event_id=uuid.uuid4().hex[:12],
            timestamp_ms=timestamp_ms,
            symbol=intent.symbol,
            side=intent.side,
            action=intent.action,
            target_layer=intent.target_layer,
            original_qty=intent.qty,
            executed_qty=executed_qty,
            avoided_qty=avoided_qty,
            entry_price=entry_price,
            decision=decision.decision,
            size_multiplier=decision.size_multiplier,
            regime=decision.regime,
            confidence=decision.confidence,
            reason=decision.reason,
            provider=decision.provider,
            is_fallback=decision.is_fallback,
        )
        self.events.append(event)
        self._append_event_to_disk(event)
        return event

    def evaluate_counterfactuals(
        self,
        symbol: str,
        current_price: float,
        timestamp_ms: int,
        min_age_ms: int | None = None,
    ) -> list[ShadowEvent]:
        """Evaluate unevaluated shadow events for ``symbol`` once ``min_age_ms`` has elapsed."""
        horizon = self.eval_horizon_ms if min_age_ms is None else min_age_ms
        newly_evaluated: list[ShadowEvent] = []

        for event in self.events:
            if event.evaluated or event.symbol != symbol:
                continue
            if timestamp_ms - event.timestamp_ms < horizon:
                continue

            if event.side == Side.LONG:
                unit_pnl = current_price - event.entry_price
            else:
                unit_pnl = event.entry_price - current_price

            event.counterfactual_pnl = unit_pnl * event.original_qty
            event.avoided_pnl = unit_pnl * event.avoided_qty
            event.counterfactual_return_pct = (
                (unit_pnl / event.entry_price) * 100.0 if event.entry_price > 0 else 0.0
            )
            event.eval_price = current_price
            event.eval_timestamp_ms = timestamp_ms
            event.evaluated = True
            newly_evaluated.append(event)

        if newly_evaluated:
            self._rewrite_disk()

        return newly_evaluated

    def summary(self) -> dict[str, Any]:
        """Return aggregate statistics on shadow vetoes and avoided PnL."""
        evaluated = [e for e in self.events if e.evaluated and e.avoided_pnl is not None]
        total_avoided_pnl = sum(e.avoided_pnl for e in evaluated if e.avoided_pnl is not None)
        losses_avoided = sum(1 for e in evaluated if (e.avoided_pnl or 0.0) < 0.0)
        return {
            "total_events": len(self.events),
            "rejected_count": sum(
                1 for e in self.events if e.decision == AIDecisionType.REJECT
            ),
            "reduced_count": sum(
                1 for e in self.events if e.decision == AIDecisionType.REDUCE
            ),
            "evaluated_count": len(evaluated),
            "total_avoided_pnl": total_avoided_pnl,
            "net_value_saved": -total_avoided_pnl,
            "veto_accuracy": (losses_avoided / len(evaluated)) if evaluated else 0.0,
        }


class AIReviewGate:
    """Fail-safe hybrid AI decision gate wrapping a BaseAIReviewer."""

    def __init__(
        self,
        reviewer: BaseAIReviewer,
        config: AIGateConfig | None = None,
        shadow_logger: ShadowLogger | None = None,
    ) -> None:
        self.reviewer = reviewer
        self.config = config or AIGateConfig()
        if shadow_logger is not None:
            self.shadow_logger: ShadowLogger | None = shadow_logger
        elif self.config.shadow_mode:
            self.shadow_logger = ShadowLogger()
        else:
            self.shadow_logger = None
        self._regime_cache: dict[str, CachedRegime] = {}
        self.desk = TradingDesk(self.config)
        self._entry_cache: dict[tuple[str, str, int, float], tuple[int, AIDecision]] = {}
        self._last_review_by_key: dict[str, tuple[int, AIDecision]] = {}

    def get_cached_regime(self, symbol: str) -> CachedRegime | None:
        """Return the cached regime record for ``symbol``, if any."""
        return self._regime_cache.get(symbol)

    def is_extreme_risk(self, symbol: str) -> bool:
        """Return True if ``symbol`` is currently cached as EXTREME_RISK."""
        cached = self._regime_cache.get(symbol)
        return cached is not None and cached.regime == MarketRegime.EXTREME_RISK

    async def refresh_regime_if_needed(
        self,
        symbol: str,
        context: MarketContext,
        force: bool = False,
    ) -> MarketRegime:
        """Refresh and cache market regime if TTL (``regime_refresh_minutes``) elapsed."""
        now_ms = context.timestamp_ms if context.timestamp_ms > 0 else utc_now_ms()
        ttl_ms = max(0, self.config.regime_refresh_minutes) * 60_000
        cached = self._regime_cache.get(symbol)

        if not force and cached is not None and 0 <= (now_ms - cached.updated_at_ms) < ttl_ms:
            return cached.regime

        if not self.config.enabled:
            self._regime_cache[symbol] = CachedRegime(
                regime=context.regime_1h,
                reason="AI gate disabled; using rule-based 1h regime",
                updated_at_ms=now_ms,
                provider=self.reviewer.provider_name,
                is_fallback=False,
            )
            return context.regime_1h

        allowed, guard_reason = self.desk.cost_tracker.can_call_api(
            f"regime:{symbol}", now_ms=now_ms, pool="background"
        )
        if not allowed:
            self.desk.cost_tracker.record_saved("budget", self.config.model)
            return cached.regime if cached is not None else context.regime_1h

        try:
            decision = await asyncio.wait_for(
                self.reviewer.assess_regime(context),
                timeout=self.config.timeout_seconds,
            )
            self.desk.cost_tracker.record_call(
                self.config.model, f"regime:{symbol}", now_ms=now_ms, pool="background"
            )
            self.desk.cost_tracker.save_report(list(self.desk.recent_tickets))
            self._regime_cache[symbol] = CachedRegime(
                regime=decision.regime,
                reason=decision.reason,
                updated_at_ms=now_ms,
                provider=decision.provider,
                is_fallback=decision.is_fallback,
            )
            return decision.regime
        except Exception as exc:
            logger.warning(
                "Regime assessment failed for %s (%s: %s); using fallback regime",
                symbol,
                type(exc).__name__,
                exc,
            )
            fallback_regime = (
                MarketRegime.EXTREME_RISK
                if (cached is not None and cached.regime == MarketRegime.EXTREME_RISK)
                else context.regime_1h
            )
            self._regime_cache[symbol] = CachedRegime(
                regime=fallback_regime,
                reason=f"Regime fallback on {type(exc).__name__}: {exc}",
                updated_at_ms=now_ms,
                provider=self.reviewer.provider_name,
                is_fallback=True,
            )
            return fallback_regime

    def _build_fallback_decision(
        self,
        context: MarketContext,
        latency_ms: float,
        exc: Exception,
    ) -> AIDecision:
        fallback_action = self.config.fail_safe_on_error
        if fallback_action == AIDecisionType.REJECT:
            size_mult = 0.0
        elif fallback_action == AIDecisionType.REDUCE:
            size_mult = 0.5
        else:
            size_mult = 1.0

        return AIDecision(
            decision=fallback_action,
            size_multiplier=size_mult,
            regime=context.regime_1h,
            confidence=0.0,
            reason=f"Fail-safe {fallback_action.value} on {type(exc).__name__}: {exc}",
            latency_ms=latency_ms,
            provider=self.reviewer.provider_name,
            is_fallback=True,
        )

    def _record_shadow_if_needed(
        self,
        intent: OrderIntent,
        context: MarketContext,
        decision: AIDecision,
    ) -> None:
        if (
            self.shadow_logger is not None
            and self.config.shadow_mode
            and decision.decision in (AIDecisionType.REJECT, AIDecisionType.REDUCE)
        ):
            self.shadow_logger.log_event(intent, context, decision)

    async def _review_entry_with_retry(self, context: MarketContext) -> AIDecision:
        """Entry review within ``timeout_seconds`` total, with one retry on a
        transient provider error (rate limit, network) if at least 40% of the
        time budget is left. Timeouts are not retried."""
        budget = float(self.config.timeout_seconds)
        start = time.perf_counter()
        try:
            return await asyncio.wait_for(self.reviewer.review_entry(context), timeout=budget)
        except asyncio.TimeoutError:
            raise
        except Exception as exc:
            remaining = budget - (time.perf_counter() - start)
            if not self.config.entry_review_retry or remaining < budget * 0.4:
                raise
            logger.warning("AI entry review error (%s); retrying once within %.1fs", exc, remaining)
            await asyncio.sleep(min(0.3, remaining / 4))
            remaining = budget - (time.perf_counter() - start)
            return await asyncio.wait_for(self.reviewer.review_entry(context), timeout=max(0.1, remaining))

    async def evaluate_order(
        self,
        intent: OrderIntent,
        context: MarketContext,
    ) -> tuple[OrderIntent | None, AIDecision | None]:
        """Evaluate an OrderIntent through the hybrid AI gate.

        - Never blocks exit or risk actions (CLOSE_TP, PARTIAL_UNWIND, TIME_EXIT,
          CIRCUIT_BREAKER).
        - Blocks entries when cached (or context) regime is EXTREME_RISK.
        - Bypasses the LLM call when ``intent.requires_ai_review`` is False and
          regime is not EXTREME_RISK.
        - Enforces ``timeout_seconds`` and fail-safe ``REJECT`` on timeout/errors.
        - Scales ``intent.qty`` by ``size_multiplier`` on ``REDUCE``.
        """
        if intent.action in EXIT_OR_RISK_ACTIONS:
            return intent, None

        if not self.config.enabled:
            return intent, None

        cached = self._regime_cache.get(intent.symbol)
        active_regime = cached.regime if cached is not None else context.regime_1h
        if active_regime == MarketRegime.EXTREME_RISK:
            cached_reason = cached.reason if cached is not None else "context EXTREME_RISK"
            block_decision = AIDecision(
                decision=AIDecisionType.REJECT,
                size_multiplier=0.0,
                regime=MarketRegime.EXTREME_RISK,
                confidence=1.0,
                reason=f"Entry blocked by EXTREME_RISK regime: {cached_reason}",
                latency_ms=0.0,
                provider=self.reviewer.provider_name,
                is_fallback=False,
            )
            self._record_shadow_if_needed(intent, context, block_decision)
            return None, block_decision

        # Layer-1 counter-trend news & regime gate (0ms latency using cached periodic AI verdict)
        if self.config.block_countertrend_l1 and intent.target_layer == 1:
            is_ct_l1 = (
                (active_regime == MarketRegime.UPTREND and intent.side == Side.SHORT)
                or (active_regime == MarketRegime.DOWNTREND and intent.side == Side.LONG)
            )
            if is_ct_l1:
                cached_reason = cached.reason if cached is not None else f"rule 1h {active_regime.value}"
                l1_decision = AIDecision(
                    decision=AIDecisionType.REJECT,
                    size_multiplier=0.0,
                    regime=active_regime,
                    confidence=1.0,
                    reason=(
                        f"L1 counter-trend {intent.side.value} blocked by AI "
                        f"{active_regime.value} news/regime: {cached_reason}"
                    ),
                    latency_ms=0.0,
                    provider=cached.provider if cached is not None else self.reviewer.provider_name,
                    is_fallback=cached.is_fallback if cached is not None else False,
                )
                self.desk.cost_tracker.record_saved("local_veto", self.config.model)
                self.desk.record_ticket(
                    intent, context, 0.0, 0.0, 0.0, True,
                    "REJECTED_L1_REGIME", False, 0.0, l1_decision.reason,
                )
                self._record_shadow_if_needed(intent, context, l1_decision)
                return None, l1_decision

        if not intent.requires_ai_review:
            return intent, None

        eval_context = (
            context
            if context.proposed_order
            else context.model_copy(update={"proposed_order": intent.model_dump(mode="json")})
        )
        now_ms = context.timestamp_ms if context.timestamp_ms > 0 else utc_now_ms()

        # 1. GrokDesk + Catminal local multi-seat filter (SIGNAL + WHALE + RISK veto, 0 LLM cost)
        sig_s, whale_s, desk_s, risk_veto, desk_reason = self.desk.evaluate_seats(intent, eval_context)
        if risk_veto:
            self.desk.cost_tracker.record_saved("local_veto", self.config.model)
            veto_decision = AIDecision(
                decision=AIDecisionType.REJECT,
                size_multiplier=0.0,
                regime=eval_context.regime_1h,
                confidence=1.0,
                reason=f"Desk local veto: {desk_reason}",
                latency_ms=0.0,
                provider="desk_local",
                is_fallback=False,
            )
            self.desk.record_ticket(
                intent, eval_context, sig_s, whale_s, desk_s, True,
                "REJECTED_LOCAL", False, 0.0, desk_reason,
            )
            self._record_shadow_if_needed(intent, eval_context, veto_decision)
            return None, veto_decision

        # 2. Entry deduplication cache (prevents repeated LLM calls on identical setups)
        cache_key = (intent.symbol, intent.side.value, intent.target_layer, round(eval_context.current_price, 4))
        cache_ttl_ms = max(0, self.config.entry_cache_ttl_seconds) * 1000
        cached_entry = self._entry_cache.get(cache_key)
        if self.config.desk_enabled and cache_ttl_ms > 0 and cached_entry is not None:
            c_ts, c_dec = cached_entry
            if 0 <= (now_ms - c_ts) < cache_ttl_ms:
                self.desk.cost_tracker.record_saved("cache", self.config.model)
                self.desk.record_ticket(
                    intent, eval_context, sig_s, whale_s, desk_s, False,
                    "CACHED", False, 0.0, f"Cache hit ({c_dec.decision.value})",
                )
                if c_dec.decision == AIDecisionType.REJECT:
                    return None, c_dec
                if c_dec.decision == AIDecisionType.REDUCE:
                    scaled_qty = intent.qty * c_dec.size_multiplier
                    return (intent.model_copy(update={"qty": scaled_qty}), c_dec) if scaled_qty > 0 else (None, c_dec)
                return intent, c_dec

        # 3. API Budget & Cooldown Guard (prevents runaway API cost)
        review_key = f"{intent.symbol}:{intent.side.value}:L{intent.target_layer}"
        allowed, guard_reason = self.desk.cost_tracker.can_call_api(
            review_key, now_ms=now_ms, pool="entry"
        )
        if not allowed:
            # If blocked only by per-leg cooldown (not budget/quota exhaustion),
            # reuse the recent LLM verdict that triggered the cooldown instead of
            # turning a prior APPROVE into a false fail-safe REJECT on a 1-tick move.
            if guard_reason.startswith("symbol_cooldown("):
                prev_review = self._last_review_by_key.get(review_key)
                cd_ms = max(0, self.config.symbol_cooldown_seconds) * 1000
                if prev_review is not None and 0 <= (now_ms - prev_review[0]) < cd_ms:
                    _, prev_dec = prev_review
                    self.desk.cost_tracker.record_saved("cache", self.config.model)
                    self.desk.record_ticket(
                        intent, eval_context, sig_s, whale_s, desk_s, False,
                        "CACHED", False, 0.0, f"Cooldown reuse ({prev_dec.decision.value})",
                    )
                    if prev_dec.decision == AIDecisionType.REJECT:
                        return None, prev_dec
                    if prev_dec.decision == AIDecisionType.REDUCE:
                        scaled_qty = intent.qty * prev_dec.size_multiplier
                        return (intent.model_copy(update={"qty": scaled_qty}), prev_dec) if scaled_qty > 0 else (None, prev_dec)
                    return intent, prev_dec

            self.desk.cost_tracker.record_saved("budget", self.config.model)
            # A high-risk entry that cannot be reviewed follows the same fail-safe
            # policy as an API error (spec 3.3: REJECT by default). Set
            # ``budget_exhausted_action: APPROVE`` to restore the old fail-open behaviour.
            guard_action = self.config.budget_exhausted_action or self.config.fail_safe_on_error
            if guard_action == AIDecisionType.REJECT:
                guard_mult = 0.0
            elif guard_action == AIDecisionType.REDUCE:
                guard_mult = 0.5
            else:
                guard_mult = 1.0
            guard_decision = AIDecision(
                decision=guard_action,
                size_multiplier=guard_mult,
                regime=eval_context.regime_1h,
                confidence=desk_s,
                reason=f"Budget/Cooldown guard ({guard_reason}) -> {guard_action.value}; desk score={desk_s}",
                latency_ms=0.0,
                provider="desk_guard",
                is_fallback=True,
            )
            self.desk.record_ticket(
                intent, eval_context, sig_s, whale_s, desk_s, False,
                "BUDGET_GUARD", False, 0.0, guard_reason,
            )
            if guard_action == AIDecisionType.REJECT:
                self._record_shadow_if_needed(intent, eval_context, guard_decision)
                return None, guard_decision
            if guard_action == AIDecisionType.REDUCE:
                return intent.model_copy(update={"qty": intent.qty * guard_mult}), guard_decision
            return intent, guard_decision

        start = time.perf_counter()
        llm_called = False
        est_cost = 0.0
        try:
            decision = await self._review_entry_with_retry(eval_context)
            llm_called = True
            est_cost = self.desk.cost_tracker.record_call(
                self.config.model, review_key, now_ms=now_ms, pool="entry"
            )
            self._entry_cache[cache_key] = (now_ms, decision)
            self._last_review_by_key[review_key] = (now_ms, decision)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.warning(
                "AI entry review failed for %s layer=%d (%s: %s); applying fail-safe %s",
                intent.symbol,
                intent.target_layer,
                type(exc).__name__,
                exc,
                self.config.fail_safe_on_error.value,
            )
            decision = self._build_fallback_decision(eval_context, elapsed_ms, exc)

        # If the model flags EXTREME_RISK during an entry review, update cache and halt.
        if decision.regime == MarketRegime.EXTREME_RISK:
            self._regime_cache[intent.symbol] = CachedRegime(
                regime=MarketRegime.EXTREME_RISK,
                reason=decision.reason,
                updated_at_ms=now_ms,
                provider=decision.provider,
                is_fallback=decision.is_fallback,
            )
            if decision.decision != AIDecisionType.REJECT:
                decision = decision.model_copy(
                    update={
                        "decision": AIDecisionType.REJECT,
                        "size_multiplier": 0.0,
                        "reason": f"[EXTREME_RISK halt] {decision.reason}",
                    }
                )

        if decision.decision == AIDecisionType.REJECT:
            self.desk.record_ticket(
                intent, eval_context, sig_s, whale_s, desk_s, False,
                "REJECTED_LLM", llm_called, est_cost, decision.reason,
            )
            self._record_shadow_if_needed(intent, eval_context, decision)
            return None, decision

        if decision.decision == AIDecisionType.REDUCE:
            scaled_qty = intent.qty * decision.size_multiplier
            self.desk.record_ticket(
                intent, eval_context, sig_s, whale_s, desk_s, False,
                "REDUCED", llm_called, est_cost, decision.reason,
            )
            self._record_shadow_if_needed(intent, eval_context, decision)
            if scaled_qty <= 0.0:
                return None, decision
            scaled_intent = intent.model_copy(update={"qty": scaled_qty})
            return scaled_intent, decision

        self.desk.record_ticket(
            intent, eval_context, sig_s, whale_s, desk_s, False,
            "APPROVED", llm_called, est_cost, decision.reason,
        )
        return intent, decision
