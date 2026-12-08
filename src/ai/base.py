"""Base abstractions, prompt builder, and strict JSON parser for the AI Review Gate."""

from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import ValidationError

from src.models import AIDecision, AIDecisionType, MarketContext, MarketRegime

_CODE_FENCE_RE = re.compile(
    r"```(?:json)?\s*([\s\S]*?)\s*```",
    flags=re.IGNORECASE,
)


class AIResponseParseError(ValueError):
    """Raised when an AI provider returns malformed or schema-invalid JSON."""


def _validate_unit_float(value: Any, field_name: str) -> float:
    """Validate that a value is a finite number within [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AIResponseParseError(
            f"Field '{field_name}' must be a numeric value in [0.0, 1.0], got {type(value).__name__}"
        )
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        raise AIResponseParseError(
            f"Field '{field_name}' must be finite and within [0.0, 1.0], got {value!r}"
        )
    return num


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract and decode a JSON object from raw LLM text output."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise AIResponseParseError("Empty AI response text")

    text = raw_text.strip()

    # 1. Try direct JSON parse first.
    candidates: list[str] = [text]

    # 2. Try extracting contents inside markdown code fences.
    for match in _CODE_FENCE_RE.finditer(text):
        fenced = match.group(1).strip()
        if fenced:
            candidates.append(fenced)

    # 3. Fallback: extract outermost balanced {...} slice if prose surrounds JSON.
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1].strip())

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if isinstance(parsed, dict):
            return parsed
        raise AIResponseParseError(
            f"Expected JSON object for AIDecision, got {type(parsed).__name__}"
        )

    raise AIResponseParseError(f"Failed to parse JSON from AI response: {last_error}")


def parse_ai_response(
    raw_text: str,
    provider: str,
    latency_ms: float,
) -> AIDecision:
    """Strictly parse and validate an LLM response string into an AIDecision.

    Handles optional markdown code fences, validates enum values for
    ``decision`` and ``regime``, and enforces ``size_multiplier`` and
    ``confidence`` bounds in ``[0.0, 1.0]``.
    """
    payload = _extract_json_payload(raw_text)

    raw_decision = payload.get("decision")
    if not isinstance(raw_decision, str) or not raw_decision.strip():
        raise AIResponseParseError("Missing or non-string 'decision' field in AI response")
    try:
        decision = AIDecisionType(raw_decision.strip().upper())
    except ValueError as exc:
        raise AIResponseParseError(f"Invalid decision enum value: {raw_decision!r}") from exc

    if "regime" in payload and payload["regime"] is not None:
        raw_regime = payload["regime"]
        if not isinstance(raw_regime, str) or not raw_regime.strip():
            raise AIResponseParseError("Field 'regime' must be a non-empty string")
        try:
            regime = MarketRegime(raw_regime.strip().upper())
        except ValueError as exc:
            raise AIResponseParseError(f"Invalid regime enum value: {raw_regime!r}") from exc
    else:
        regime = MarketRegime.RANGE

    if "size_multiplier" in payload and payload["size_multiplier"] is not None:
        size_multiplier = _validate_unit_float(payload["size_multiplier"], "size_multiplier")
    else:
        if decision == AIDecisionType.REJECT:
            size_multiplier = 0.0
        elif decision == AIDecisionType.REDUCE:
            size_multiplier = 0.5
        else:
            size_multiplier = 1.0

    if "confidence" in payload and payload["confidence"] is not None:
        confidence = _validate_unit_float(payload["confidence"], "confidence")
    else:
        confidence = 0.5

    raw_reason = payload.get("reason", "")
    reason = "" if raw_reason is None else str(raw_reason).strip()

    try:
        return AIDecision(
            decision=decision,
            size_multiplier=size_multiplier,
            regime=regime,
            confidence=confidence,
            reason=reason,
            latency_ms=max(0.0, float(latency_ms)),
            provider=provider,
            is_fallback=False,
        )
    except ValidationError as exc:
        raise AIResponseParseError(f"AIDecision validation failed: {exc}") from exc


def build_review_prompts(
    context: MarketContext,
    mode: Literal["entry", "regime"] = "entry",
) -> tuple[str, str]:
    """Build concise, structured ``(system_prompt, user_prompt)`` from MarketContext."""
    if mode == "regime":
        task_instruction = (
            "Task: Assess the overall market regime, live news headlines, and tail-risk environment "
            "(this verdict directly gates Layer-1 entries). "
            "Set regime to EXTREME_RISK and decision to REJECT if news or market data show severe macro/crypto "
            "shocks (FOMC/CPI surprise, exchange hack, depeg, delisting, cascading liquidations, flash crash). "
            "Set regime to UPTREND if strong bullish news catalysts or sustained bullish momentum make "
            "counter-trend SHORT entries dangerous; set regime to DOWNTREND if strong bearish news catalysts "
            "or sustained selloff make counter-trend LONG entries dangerous; otherwise set regime to RANGE "
            "and decision to APPROVE."
        )
    else:
        task_instruction = (
            "Task: Review the proposed high-risk entry (counter-trend layer 1 or martingale layer >= 3). "
            "Approve only if multi-timeframe structure, derivatives positioning, and news do not show "
            "runaway trend risk or extreme tail risk. Use REDUCE with size_multiplier in (0.0, 1.0) "
            "to trim size when risk is elevated, or REJECT (size_multiplier=0.0) to veto."
        )

    system_prompt = (
        "You are a low-latency quantitative risk gate for a Bybit USDT perpetual "
        "Adaptive Hedge-Martingale trading bot.\n"
        f"{task_instruction}\n\n"
        "Respond with ONLY a single valid JSON object (no markdown fences, no extra text) "
        "matching this exact schema:\n"
        "{\n"
        '  "decision": "APPROVE | REDUCE | REJECT",\n'
        '  "size_multiplier": <float in [0.0, 1.0]>,\n'
        '  "regime": "RANGE | UPTREND | DOWNTREND | EXTREME_RISK",\n'
        '  "confidence": <float in [0.0, 1.0]>,\n'
        '  "reason": "<concise 1-2 sentence rationale>"\n'
        "}"
    )

    headlines_block = (
        "\n".join(f"- {h}" for h in context.news_headlines)
        if context.news_headlines
        else "- None"
    )
    proposed_block = (
        json.dumps(context.proposed_order, separators=(",", ":"), default=str)
        if context.proposed_order
        else "{}"
    )

    user_prompt = (
        f"Symbol: {context.symbol} | Price: {context.current_price} | "
        f"Rule 1h Regime: {context.regime_1h.value} | Timestamp(ms): {context.timestamp_ms}\n\n"
        f"[1. Timeframe Summary]\n"
        f"{json.dumps(context.timeframe_summary, separators=(',', ':'), default=str)}\n\n"
        f"[2. Position State]\n"
        f"{json.dumps(context.position_state, separators=(',', ':'), default=str)}\n\n"
        f"[3. Derivatives Data]\n"
        f"{json.dumps(context.derivatives_data, separators=(',', ':'), default=str)}\n\n"
        f"[4. News Headlines]\n"
        f"{headlines_block}\n\n"
        f"[5. Proposed Order]\n"
        f"{proposed_block}"
    )
    return system_prompt, user_prompt


class BaseAIReviewer(ABC):
    """Abstract interface for LLM-based trade entry and regime reviewers."""

    provider_name: str = "base"

    @abstractmethod
    async def review_entry(self, context: MarketContext) -> AIDecision:
        """Evaluate a proposed high-risk order entry against market context."""

    @abstractmethod
    async def assess_regime(self, context: MarketContext) -> AIDecision:
        """Assess current market regime and tail-risk status."""

    async def close(self) -> None:
        """Release any underlying network resources."""
        return None
