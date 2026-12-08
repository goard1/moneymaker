"""Unit tests for the AI Review Gate, provider adapters, fail-safes, and shadow logger."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from src.ai import (
    AIResponseParseError,
    AIReviewGate,
    ClaudeReviewer,
    GeminiReviewer,
    MockAIReviewer,
    OpenAIReviewer,
    ShadowLogger,
    build_review_prompts,
    create_ai_reviewer,
    parse_ai_response,
)
from src.models import (
    AIDecision,
    AIDecisionType,
    AIGateConfig,
    MarketContext,
    MarketRegime,
    OrderAction,
    OrderIntent,
    Side,
)


def _make_context(
    symbol: str = "BTCUSDT",
    price: float = 65000.0,
    regime: MarketRegime = MarketRegime.RANGE,
    timestamp_ms: int = 1_700_000_000_000,
    headlines: list[str] | None = None,
) -> MarketContext:
    return MarketContext(
        symbol=symbol,
        timestamp_ms=timestamp_ms,
        current_price=price,
        regime_1h=regime,
        timeframe_summary={
            "5m": {"close": price, "ema20": 65200.0, "rsi14": 29.5, "atr14": 250.0},
            "1h": {"ema20": 65100.0, "ema50": 65050.0, "adx14": 18.4},
        },
        position_state={
            "long_layers": 2,
            "long_avg_price": 65600.0,
            "short_layers": 0,
            "margin_usage_pct": 0.12,
        },
        derivatives_data={
            "funding_rate": 0.0001,
            "oi_change_1h_pct": 1.8,
            "oi_change_4h_pct": 3.2,
            "volatility_spike": False,
        },
        news_headlines=headlines if headlines is not None else ["BTC ETF inflows steady"],
        proposed_order={
            "side": "LONG",
            "action": "OPEN_LAYER",
            "target_layer": 3,
            "qty": 0.045,
        },
    )


def _make_intent(
    symbol: str = "BTCUSDT",
    side: Side = Side.LONG,
    action: OrderAction = OrderAction.OPEN_LAYER,
    qty: float = 0.1,
    target_layer: int = 3,
    requires_ai_review: bool = True,
    limit_price: float | None = 65000.0,
) -> OrderIntent:
    return OrderIntent(
        symbol=symbol,
        side=side,
        action=action,
        qty=qty,
        limit_price=limit_price,
        target_layer=target_layer,
        requires_ai_review=requires_ai_review,
        reason="test intent",
    )


# ---------------------------------------------------------------------------
# 1. Prompt builder & JSON parsing tests
# ---------------------------------------------------------------------------


def test_build_review_prompts_contains_all_context_blocks() -> None:
    ctx = _make_context()
    sys_prompt, user_prompt = build_review_prompts(ctx, mode="entry")

    assert "size_multiplier" in sys_prompt
    assert "EXTREME_RISK" in sys_prompt
    assert "[1. Timeframe Summary]" in user_prompt
    assert "[2. Position State]" in user_prompt
    assert "[3. Derivatives Data]" in user_prompt
    assert "[4. News Headlines]" in user_prompt
    assert "[5. Proposed Order]" in user_prompt
    assert "BTC ETF inflows steady" in user_prompt
    assert "65000.0" in user_prompt


def test_parse_ai_response_plain_and_code_fences() -> None:
    plain = json.dumps(
        {
            "decision": "APPROVE",
            "size_multiplier": 1.0,
            "regime": "RANGE",
            "confidence": 0.88,
            "reason": "Clean mean-reversion setup.",
        }
    )
    d1 = parse_ai_response(plain, provider="gemini", latency_ms=42.5)
    assert d1.decision == AIDecisionType.APPROVE
    assert d1.size_multiplier == 1.0
    assert d1.regime == MarketRegime.RANGE
    assert d1.confidence == pytest.approx(0.88)
    assert d1.provider == "gemini"
    assert d1.latency_ms == pytest.approx(42.5)
    assert d1.is_fallback is False

    fenced = (
        "Here is my analysis:\n"
        "```json\n"
        '{"decision": "reduce", "size_multiplier": 0.5, "regime": "uptrend", '
        '"confidence": 0.72, "reason": "Elevated OI."}\n'
        "```"
    )
    d2 = parse_ai_response(fenced, provider="claude", latency_ms=110.0)
    assert d2.decision == AIDecisionType.REDUCE
    assert d2.size_multiplier == pytest.approx(0.5)
    assert d2.regime == MarketRegime.UPTREND


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "   ",
        "not json at all",
        '{"decision": "APPROVE", "size_multiplier": 1.0',  # truncated
        '["APPROVE"]',  # non-dict JSON
        '{"size_multiplier": 1.0, "regime": "RANGE"}',  # missing decision
        '{"decision": "HOLD", "size_multiplier": 1.0, "regime": "RANGE"}',  # invalid decision enum
        '{"decision": "APPROVE", "size_multiplier": 1.0, "regime": "PANIC"}',  # invalid regime enum
        '{"decision": "REDUCE", "size_multiplier": 1.5, "regime": "RANGE"}',  # > 1.0
        '{"decision": "REDUCE", "size_multiplier": -0.1, "regime": "RANGE"}',  # < 0.0
        '{"decision": "REDUCE", "size_multiplier": true, "regime": "RANGE"}',  # bool
        '{"decision": "APPROVE", "size_multiplier": 1.0, "confidence": 1.2}',  # confidence > 1
    ],
)
def test_parse_ai_response_rejects_invalid_payloads(bad_text: str) -> None:
    with pytest.raises(AIResponseParseError):
        parse_ai_response(bad_text, provider="openai", latency_ms=10.0)


# ---------------------------------------------------------------------------
# 2. AIReviewGate behavior: bypass, scaling, fail-safes, exits, regime cache
# ---------------------------------------------------------------------------


def test_gate_bypasses_llm_when_review_not_required() -> None:
    reviewer = MockAIReviewer()
    gate = AIReviewGate(reviewer, AIGateConfig(shadow_mode=False))
    intent = _make_intent(target_layer=1, requires_ai_review=False)
    ctx = _make_context(regime=MarketRegime.RANGE)

    out_intent, decision = asyncio.run(gate.evaluate_order(intent, ctx))
    assert out_intent is intent
    assert decision is None
    assert reviewer.call_count == 0


@pytest.mark.parametrize(
    "action",
    [
        OrderAction.CLOSE_TP,
        OrderAction.PARTIAL_UNWIND,
        OrderAction.TIME_EXIT,
        OrderAction.CIRCUIT_BREAKER,
    ],
)
def test_gate_never_blocks_exit_or_risk_actions_even_in_extreme_risk(
    action: OrderAction,
) -> None:
    reviewer = MockAIReviewer(
        regime_decision=AIDecision(
            decision=AIDecisionType.REJECT,
            size_multiplier=0.0,
            regime=MarketRegime.EXTREME_RISK,
            confidence=0.99,
            reason="Flash crash",
        )
    )
    gate = AIReviewGate(reviewer, AIGateConfig(shadow_mode=False))
    ctx = _make_context(regime=MarketRegime.EXTREME_RISK)

    # Populate EXTREME_RISK in regime cache
    cached_regime = asyncio.run(gate.refresh_regime_if_needed("BTCUSDT", ctx))
    assert cached_regime == MarketRegime.EXTREME_RISK

    exit_intent = _make_intent(action=action, requires_ai_review=True)
    out_intent, decision = asyncio.run(gate.evaluate_order(exit_intent, ctx))

    assert out_intent is exit_intent
    assert decision is None
    assert len(reviewer.entry_calls) == 0


def test_gate_reduce_scales_quantity_and_logs_shadow(tmp_path: Path) -> None:
    shadow_path = tmp_path / "shadow.jsonl"
    shadow_logger = ShadowLogger(log_path=shadow_path)
    reviewer = MockAIReviewer(
        entry_decision=AIDecision(
            decision=AIDecisionType.REDUCE,
            size_multiplier=0.4,
            regime=MarketRegime.UPTREND,
            confidence=0.8,
            reason="Trim DCA size in uptrend.",
        )
    )
    gate = AIReviewGate(
        reviewer,
        AIGateConfig(shadow_mode=True),
        shadow_logger=shadow_logger,
    )
    intent = _make_intent(qty=0.5, requires_ai_review=True)
    ctx = _make_context(regime=MarketRegime.UPTREND)

    out_intent, decision = asyncio.run(gate.evaluate_order(intent, ctx))

    assert out_intent is not None
    assert out_intent.qty == pytest.approx(0.2)
    assert intent.qty == pytest.approx(0.5)  # original not mutated
    assert decision is not None
    assert decision.decision == AIDecisionType.REDUCE
    assert len(shadow_logger.events) == 1
    assert shadow_logger.events[0].avoided_qty == pytest.approx(0.3)
    assert shadow_path.exists()


def test_gate_timeout_triggers_failsafe_reject(tmp_path: Path) -> None:
    shadow_logger = ShadowLogger(log_path=tmp_path / "shadow.jsonl")
    reviewer = MockAIReviewer(delay_seconds=0.3)
    config = AIGateConfig(
        timeout_seconds=0.05,
        fail_safe_on_error=AIDecisionType.REJECT,
        shadow_mode=True,
    )
    gate = AIReviewGate(reviewer, config, shadow_logger=shadow_logger)
    intent = _make_intent(requires_ai_review=True)
    ctx = _make_context()

    out_intent, decision = asyncio.run(gate.evaluate_order(intent, ctx))

    assert out_intent is None
    assert decision is not None
    assert decision.decision == AIDecisionType.REJECT
    assert decision.size_multiplier == 0.0
    assert decision.is_fallback is True
    assert "Timeout" in decision.reason
    assert len(shadow_logger.events) == 1
    assert shadow_logger.events[0].is_fallback is True


def test_gate_error_triggers_failsafe_reject() -> None:
    reviewer = MockAIReviewer(raise_error=AIResponseParseError("bad json"))
    gate = AIReviewGate(
        reviewer,
        AIGateConfig(fail_safe_on_error=AIDecisionType.REJECT, shadow_mode=False),
    )
    intent = _make_intent(requires_ai_review=True)
    ctx = _make_context()

    out_intent, decision = asyncio.run(gate.evaluate_order(intent, ctx))

    assert out_intent is None
    assert decision is not None
    assert decision.decision == AIDecisionType.REJECT
    assert decision.is_fallback is True
    assert "AIResponseParseError" in decision.reason


def test_periodic_regime_caching_and_extreme_risk_halt() -> None:
    decisions = [
        AIDecision(
            decision=AIDecisionType.APPROVE,
            size_multiplier=1.0,
            regime=MarketRegime.RANGE,
            confidence=0.85,
            reason="Normal ranging market",
        ),
        AIDecision(
            decision=AIDecisionType.REJECT,
            size_multiplier=0.0,
            regime=MarketRegime.EXTREME_RISK,
            confidence=0.97,
            reason="Liquidation cascade detected",
        ),
    ]
    call_idx = {"i": 0}

    def regime_handler(_ctx: MarketContext) -> AIDecision:
        d = decisions[min(call_idx["i"], len(decisions) - 1)]
        call_idx["i"] += 1
        return d

    reviewer = MockAIReviewer(regime_handler=regime_handler)
    gate = AIReviewGate(
        reviewer,
        AIGateConfig(regime_refresh_minutes=30, shadow_mode=False),
    )

    t0 = 1_700_000_000_000
    # 1. Initial call hits reviewer -> RANGE
    r1 = asyncio.run(gate.refresh_regime_if_needed("BTCUSDT", _make_context(timestamp_ms=t0)))
    assert r1 == MarketRegime.RANGE
    assert len(reviewer.regime_calls) == 1

    # 2. Within 30m TTL (e.g. +15m) -> served from cache without calling reviewer
    r2 = asyncio.run(
        gate.refresh_regime_if_needed(
            "BTCUSDT", _make_context(timestamp_ms=t0 + 15 * 60_000)
        )
    )
    assert r2 == MarketRegime.RANGE
    assert len(reviewer.regime_calls) == 1

    # 3. After 30m TTL (+31m) -> refreshes and caches EXTREME_RISK + reason
    r3 = asyncio.run(
        gate.refresh_regime_if_needed(
            "BTCUSDT", _make_context(timestamp_ms=t0 + 31 * 60_000)
        )
    )
    assert r3 == MarketRegime.EXTREME_RISK
    assert len(reviewer.regime_calls) == 2
    cached = gate.get_cached_regime("BTCUSDT")
    assert cached is not None
    assert cached.reason == "Liquidation cascade detected"
    assert gate.is_extreme_risk("BTCUSDT") is True

    # 4. New Layer 1 entry (even with requires_ai_review=False) is blocked!
    l1_intent = _make_intent(target_layer=1, requires_ai_review=False)
    out_intent, block_decision = asyncio.run(
        gate.evaluate_order(l1_intent, _make_context(timestamp_ms=t0 + 32 * 60_000))
    )
    assert out_intent is None
    assert block_decision is not None
    assert block_decision.decision == AIDecisionType.REJECT
    assert block_decision.regime == MarketRegime.EXTREME_RISK
    assert "Liquidation cascade detected" in block_decision.reason


# ---------------------------------------------------------------------------
# 3. ShadowLogger counterfactual evaluation tests
# ---------------------------------------------------------------------------


def test_shadow_logger_counterfactual_evaluation(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "shadow.jsonl"
    shadow = ShadowLogger(log_path=log_path, eval_horizon_ms=60_000)

    t0 = 1_700_000_000_000
    long_intent = _make_intent(side=Side.LONG, qty=0.2, limit_price=65000.0)
    long_ctx = _make_context(price=65000.0, timestamp_ms=t0)
    reject_decision = AIDecision(
        decision=AIDecisionType.REJECT,
        size_multiplier=0.0,
        regime=MarketRegime.DOWNTREND,
        confidence=0.9,
        reason="Falling knife",
        provider="mock",
    )

    shadow.log_event(long_intent, long_ctx, reject_decision)

    # Too early to evaluate
    assert shadow.evaluate_counterfactuals("BTCUSDT", 64000.0, t0 + 30_000) == []

    # Price drops to 63,000 after 60s -> rejected LONG avoided a $400 loss
    evaluated = shadow.evaluate_counterfactuals("BTCUSDT", 63000.0, t0 + 60_000)
    assert len(evaluated) == 1
    ev = evaluated[0]
    assert ev.evaluated is True
    assert ev.counterfactual_pnl == pytest.approx(-400.0)
    assert ev.avoided_pnl == pytest.approx(-400.0)
    assert ev.eval_price == pytest.approx(63000.0)

    summary = shadow.summary()
    assert summary["total_events"] == 1
    assert summary["rejected_count"] == 1
    assert summary["evaluated_count"] == 1
    assert summary["net_value_saved"] == pytest.approx(400.0)
    assert summary["veto_accuracy"] == pytest.approx(1.0)

    # Disk JSONL remains valid line-by-line JSON
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    reloaded = json.loads(lines[0])
    assert reloaded["evaluated"] is True
    assert reloaded["avoided_pnl"] == pytest.approx(-400.0)


# ---------------------------------------------------------------------------
# 4. httpx.MockTransport tests for Gemini, OpenAI, Claude adapters & factory
# ---------------------------------------------------------------------------


def test_gemini_reviewer_mock_transport() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "decision": "APPROVE",
                                            "size_multiplier": 1.0,
                                            "regime": "RANGE",
                                            "confidence": 0.91,
                                            "reason": "Support holding at 5m EMA.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    reviewer = GeminiReviewer(
        model="gemini-2.5-flash",
        api_key="gem-secret",
        transport=httpx.MockTransport(handler),
    )
    decision = asyncio.run(reviewer.review_entry(_make_context()))
    asyncio.run(reviewer.close())

    assert "models/gemini-2.5-flash:generateContent" in str(captured["url"])
    assert captured["api_key"] == "gem-secret"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert decision.decision == AIDecisionType.APPROVE
    assert decision.provider == "gemini"
    assert decision.confidence == pytest.approx(0.91)


def test_openai_reviewer_mock_transport() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "decision": "REDUCE",
                                    "size_multiplier": 0.6,
                                    "regime": "DOWNTREND",
                                    "confidence": 0.77,
                                    "reason": "Counter-trend bounce lacks volume.",
                                }
                            ),
                        }
                    }
                ]
            },
        )

    reviewer = OpenAIReviewer(
        model="gpt-4o-mini",
        api_key="oai-secret",
        transport=httpx.MockTransport(handler),
    )
    decision = asyncio.run(reviewer.review_entry(_make_context()))
    asyncio.run(reviewer.close())

    assert str(captured["url"]).endswith("/v1/chat/completions")
    assert captured["auth"] == "Bearer oai-secret"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["response_format"] == {"type": "json_object"}
    assert decision.decision == AIDecisionType.REDUCE
    assert decision.size_multiplier == pytest.approx(0.6)
    assert decision.regime == MarketRegime.DOWNTREND
    assert decision.provider == "openai"


def test_claude_reviewer_mock_transport_and_http_error_failsafe() -> None:
    captured: dict[str, object] = {}

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("x-api-key")
        captured["version"] = request.headers.get("anthropic-version")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "msg_123",
                "type": "message",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "```json\n"
                            '{"decision": "REJECT", "size_multiplier": 0.0, '
                            '"regime": "EXTREME_RISK", "confidence": 0.94, '
                            '"reason": "Cascading liquidations across perps."}\n'
                            "```"
                        ),
                    }
                ],
            },
        )

    reviewer = ClaudeReviewer(
        model="claude-3-5-haiku-latest",
        api_key="ant-secret",
        transport=httpx.MockTransport(ok_handler),
    )
    decision = asyncio.run(reviewer.assess_regime(_make_context()))
    asyncio.run(reviewer.close())

    assert str(captured["url"]).endswith("/v1/messages")
    assert captured["api_key"] == "ant-secret"
    assert captured["version"] == "2023-06-01"
    body = captured["body"]
    assert isinstance(body, dict)
    assert "system" in body
    assert decision.decision == AIDecisionType.REJECT
    assert decision.regime == MarketRegime.EXTREME_RISK
    assert decision.provider == "claude"

    # Now verify HTTP 500 from MockTransport triggers gate fail-safe REJECT
    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream outage"})

    failing_reviewer = ClaudeReviewer(
        model="claude-3-5-haiku-latest",
        api_key="ant-secret",
        transport=httpx.MockTransport(err_handler),
    )
    gate = AIReviewGate(
        failing_reviewer,
        AIGateConfig(provider="claude", shadow_mode=False),
    )
    out_intent, err_decision = asyncio.run(
        gate.evaluate_order(_make_intent(requires_ai_review=True), _make_context())
    )
    asyncio.run(failing_reviewer.close())

    assert out_intent is None
    assert err_decision is not None
    assert err_decision.decision == AIDecisionType.REJECT
    assert err_decision.is_fallback is True
    assert "HTTPStatusError" in err_decision.reason


def test_create_ai_reviewer_factory() -> None:
    gem = create_ai_reviewer(AIGateConfig(provider="gemini", model="gemini-2.5-flash"))
    oai = create_ai_reviewer(AIGateConfig(provider="openai", model="gpt-4o-mini"))
    cla = create_ai_reviewer(AIGateConfig(provider="claude", model="claude-3-5-haiku-latest"))

    assert isinstance(gem, GeminiReviewer)
    assert isinstance(oai, OpenAIReviewer)
    assert isinstance(cla, ClaudeReviewer)


def test_desk_local_veto_and_cache_save_api_calls(tmp_path: Path) -> None:
    reviewer = MockAIReviewer()
    cfg = AIGateConfig(
        shadow_mode=False,
        gate_min_score=0.55,
        entry_cache_ttl_seconds=180,
        symbol_cooldown_seconds=0,
    )
    gate = AIReviewGate(reviewer, cfg)
    gate.desk.ledger_path = tmp_path / "desk_ledger.jsonl"
    gate.desk.cost_tracker.report_path = tmp_path / "ai_cost_report.json"

    # 1. Bad structure + high funding triggers local RISK veto -> 0 LLM calls
    bad_ctx = _make_context(price=65000.0, timestamp_ms=1_700_000_000_000).model_copy(
        update={
            "timeframe_summary": {"structure": {"box_pos": 0.85, "sup_broken": True, "res_broken": False}},
            "derivatives_data": {"funding_rate": 0.002},
        }
    )
    out1, dec1 = asyncio.run(gate.evaluate_order(_make_intent(side=Side.LONG, requires_ai_review=True), bad_ctx))
    assert out1 is None
    assert dec1 is not None and dec1.provider == "desk_local"
    assert len(reviewer.entry_calls) == 0
    assert gate.desk.cost_tracker.local_veto_skips == 1

    # 2. Good setup calls LLM once, then identical repeat hits cache -> still 1 LLM call
    good_ctx = _make_context(price=65000.0, timestamp_ms=1_700_000_010_000)
    out2, dec2 = asyncio.run(gate.evaluate_order(_make_intent(side=Side.LONG, requires_ai_review=True), good_ctx))
    assert out2 is not None
    assert len(reviewer.entry_calls) == 1
    out3, dec3 = asyncio.run(
        gate.evaluate_order(
            _make_intent(side=Side.LONG, requires_ai_review=True),
            _make_context(price=65000.0, timestamp_ms=1_700_000_020_000),
        )
    )
    assert out3 is not None
    assert len(reviewer.entry_calls) == 1
    assert gate.desk.cost_tracker.cache_hits == 1


def test_api_cost_tracker_budget_guard_and_projection(tmp_path: Path) -> None:
    reviewer = MockAIReviewer()
    cfg = AIGateConfig(
        shadow_mode=False,
        max_calls_per_hour=1,
        max_calls_per_day=5,
        daily_budget_usd=0.50,
        entry_cache_ttl_seconds=0,
        symbol_cooldown_seconds=0,
    )
    gate = AIReviewGate(reviewer, cfg)
    gate.desk.ledger_path = tmp_path / "desk_ledger.jsonl"
    gate.desk.cost_tracker.report_path = tmp_path / "ai_cost_report.json"

    t0 = 1_700_000_000_000
    # First call succeeds
    asyncio.run(gate.evaluate_order(_make_intent(requires_ai_review=True), _make_context(price=65000.0, timestamp_ms=t0)))
    assert gate.desk.cost_tracker.calls_today == 1

    # Second call within same hour is blocked by max_calls_per_hour=1 -> 0 extra LLM calls
    out2, dec2 = asyncio.run(
        gate.evaluate_order(_make_intent(requires_ai_review=True), _make_context(price=65100.0, timestamp_ms=t0 + 10_000))
    )
    # Budget-blocked high-risk entries follow fail_safe_on_error (REJECT) instead of failing open
    assert out2 is None
    assert dec2 is not None and dec2.provider == "desk_guard"
    assert dec2.decision == AIDecisionType.REJECT
    assert gate.desk.cost_tracker.calls_today == 1
    assert gate.desk.cost_tracker.budget_skips == 1

    summary = gate.desk.cost_tracker.summary(now_ms=t0 + 60_000)
    assert summary["projected_monthly_usd"] >= 0.0
    assert summary["est_saved_usd"] > 0.0



def test_budget_guard_can_be_configured_to_approve(tmp_path: Path) -> None:
    reviewer = MockAIReviewer()
    cfg = AIGateConfig(
        shadow_mode=False,
        max_calls_per_hour=1,
        max_calls_per_day=5,
        entry_cache_ttl_seconds=0,
        symbol_cooldown_seconds=0,
        budget_exhausted_action=AIDecisionType.APPROVE,
    )
    gate = AIReviewGate(reviewer, cfg)
    gate.desk.ledger_path = tmp_path / "desk_ledger.jsonl"
    gate.desk.cost_tracker.report_path = tmp_path / "ai_cost_report.json"
    t0 = 1_700_000_000_000
    asyncio.run(gate.evaluate_order(_make_intent(requires_ai_review=True), _make_context(price=65000.0, timestamp_ms=t0)))
    out2, dec2 = asyncio.run(
        gate.evaluate_order(_make_intent(requires_ai_review=True), _make_context(price=65100.0, timestamp_ms=t0 + 10_000))
    )
    assert out2 is not None
    assert dec2 is not None and dec2.decision == AIDecisionType.APPROVE



# ---------------------------------------------------------------------------
# DCA (L3+) review priority: background AI calls never use the entry quota
# ---------------------------------------------------------------------------


def _priority_gate(tmp_path: Path, reviewer: MockAIReviewer | None = None, **cfg_kw) -> AIReviewGate:
    base = dict(
        shadow_mode=False,
        max_calls_per_hour=2,
        max_calls_per_day=100,
        daily_budget_usd=0.0,
        background_max_calls_per_hour=1,
        background_max_calls_per_day=10,
        background_budget_usd=0.0,
        entry_cache_ttl_seconds=0,
        symbol_cooldown_seconds=0,
        regime_refresh_minutes=0,
    )
    base.update(cfg_kw)
    gate = AIReviewGate(reviewer or MockAIReviewer(), AIGateConfig(**base))
    gate.desk.ledger_path = tmp_path / "desk_ledger.jsonl"
    gate.desk.cost_tracker.report_path = tmp_path / "ai_cost_report.json"
    return gate


def test_regime_checks_never_consume_entry_review_quota(tmp_path: Path) -> None:
    reviewer = MockAIReviewer()
    gate = _priority_gate(tmp_path, reviewer)
    t0 = 1_700_000_000_000
    # Many background regime checks: only 1/hour actually calls the LLM
    for i, sym in enumerate(("BTCUSDT", "ETHUSDT", "SOLUSDT", "BTCUSDT")):
        asyncio.run(gate.refresh_regime_if_needed(sym, _make_context(symbol=sym, timestamp_ms=t0 + i), force=True))
    assert len(reviewer.regime_calls) == 1
    # The full entry quota (2/hour) is still available for L3+ reviews
    out1, d1 = asyncio.run(gate.evaluate_order(
        _make_intent(symbol="BTCUSDT"), _make_context(symbol="BTCUSDT", timestamp_ms=t0 + 10)))
    out2, d2 = asyncio.run(gate.evaluate_order(
        _make_intent(symbol="ETHUSDT"), _make_context(symbol="ETHUSDT", timestamp_ms=t0 + 11)))
    assert out1 is not None and d1 is not None and d1.provider == "mock"
    assert out2 is not None and d2 is not None and d2.provider == "mock"
    assert len(reviewer.entry_calls) == 2
    # Only once the ENTRY pool itself is spent does the fail-safe apply
    out3, d3 = asyncio.run(gate.evaluate_order(
        _make_intent(symbol="SOLUSDT"), _make_context(symbol="SOLUSDT", timestamp_ms=t0 + 12)))
    assert out3 is None and d3 is not None and d3.provider == "desk_guard"
    summary = gate.desk.cost_tracker.summary(now_ms=t0 + 13)
    assert summary["entry_calls_this_hour"] == 2
    assert summary["background_calls_this_hour"] == 1


def test_background_quota_exhausted_falls_back_to_rule_regime(tmp_path: Path) -> None:
    reviewer = MockAIReviewer()
    gate = _priority_gate(tmp_path, reviewer, background_max_calls_per_hour=0, background_max_calls_per_day=1)
    t0 = 1_700_000_000_000
    asyncio.run(gate.refresh_regime_if_needed("BTCUSDT", _make_context(timestamp_ms=t0), force=True))
    regime = asyncio.run(gate.refresh_regime_if_needed(
        "ETHUSDT", _make_context(symbol="ETHUSDT", regime=MarketRegime.UPTREND, timestamp_ms=t0 + 1), force=True))
    assert regime == MarketRegime.UPTREND  # rule-based fallback, no LLM call
    assert len(reviewer.regime_calls) == 1


def test_cooldown_is_per_leg_and_layer_not_per_symbol(tmp_path: Path) -> None:
    reviewer = MockAIReviewer()
    gate = _priority_gate(tmp_path, reviewer, max_calls_per_hour=10, symbol_cooldown_seconds=180)
    t0 = 1_700_000_000_000
    long_out, _ = asyncio.run(gate.evaluate_order(
        _make_intent(side=Side.LONG), _make_context(timestamp_ms=t0)))
    short_out, _ = asyncio.run(gate.evaluate_order(
        _make_intent(side=Side.SHORT), _make_context(price=65100.0, timestamp_ms=t0 + 5_000)))
    assert long_out is not None and short_out is not None
    assert len(reviewer.entry_calls) == 2  # the short leg was not blocked by the long leg's call


def test_entry_review_retries_once_on_transient_error(tmp_path: Path) -> None:
    calls = {"n": 0}

    def flaky(context: MarketContext) -> AIDecision:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return AIDecision(
            decision=AIDecisionType.APPROVE, size_multiplier=1.0, regime=MarketRegime.RANGE,
            confidence=0.9, reason="ok",
        )

    gate = _priority_gate(tmp_path, MockAIReviewer(entry_handler=flaky))
    out, dec = asyncio.run(gate.evaluate_order(_make_intent(), _make_context()))
    assert out is not None and dec is not None and dec.decision == AIDecisionType.APPROVE
    assert calls["n"] == 2


def test_entry_review_persistent_error_still_fails_safe(tmp_path: Path) -> None:
    gate = _priority_gate(tmp_path, MockAIReviewer(raise_error=RuntimeError("429")))
    out, dec = asyncio.run(gate.evaluate_order(_make_intent(), _make_context()))
    assert out is None and dec is not None and dec.decision == AIDecisionType.REJECT


def test_cooldown_reuses_prior_approve_decision_on_tick_move(tmp_path: Path) -> None:
    reviewer = MockAIReviewer()
    gate = _priority_gate(
        tmp_path,
        reviewer,
        max_calls_per_hour=10,
        symbol_cooldown_seconds=180,
        entry_cache_ttl_seconds=180,
    )
    t0 = 1_700_000_000_000
    out1, dec1 = asyncio.run(
        gate.evaluate_order(_make_intent(side=Side.LONG, target_layer=3), _make_context(price=65000.0, timestamp_ms=t0))
    )
    assert out1 is not None and dec1 is not None and dec1.decision == AIDecisionType.APPROVE
    assert len(reviewer.entry_calls) == 1

    # 20s later, price moved slightly (exact price cache miss) while still inside 180s cooldown.
    # Should reuse the prior APPROVE verdict instead of failing safe with REJECT.
    out2, dec2 = asyncio.run(
        gate.evaluate_order(_make_intent(side=Side.LONG, target_layer=3), _make_context(price=65005.0, timestamp_ms=t0 + 20_000))
    )
    assert out2 is not None and dec2 is not None and dec2.decision == AIDecisionType.APPROVE
    assert len(reviewer.entry_calls) == 1


def test_cooldown_reuses_prior_reject_decision_on_tick_move(tmp_path: Path) -> None:
    reject_dec = AIDecision(
        decision=AIDecisionType.REJECT,
        size_multiplier=0.0,
        regime=MarketRegime.DOWNTREND,
        confidence=0.9,
        reason="knife catch",
    )
    reviewer = MockAIReviewer(entry_decision=reject_dec)
    gate = _priority_gate(
        tmp_path,
        reviewer,
        max_calls_per_hour=10,
        symbol_cooldown_seconds=180,
        entry_cache_ttl_seconds=180,
    )
    t0 = 1_700_000_000_000
    out1, _ = asyncio.run(
        gate.evaluate_order(_make_intent(side=Side.LONG, target_layer=3), _make_context(price=65000.0, timestamp_ms=t0))
    )
    out2, dec2 = asyncio.run(
        gate.evaluate_order(_make_intent(side=Side.LONG, target_layer=3), _make_context(price=65005.0, timestamp_ms=t0 + 20_000))
    )
    assert out1 is None and out2 is None
    assert dec2 is not None and dec2.decision == AIDecisionType.REJECT
    assert len(reviewer.entry_calls) == 1


def test_l1_countertrend_news_regime_gate(tmp_path: Path) -> None:
    """When block_countertrend_l1=True, cached periodic AI news/regime blocks counter-trend L1 at 0ms latency."""
    t0 = 1_700_000_000_000

    # 1. AI detects bullish news/UPTREND -> blocks L1 SHORT, allows L1 LONG, 0 LLM entry calls
    up_regime = AIDecision(
        decision=AIDecisionType.APPROVE,
        size_multiplier=1.0,
        regime=MarketRegime.UPTREND,
        confidence=0.9,
        reason="Spot ETF inflow surge",
    )
    reviewer = MockAIReviewer(regime_decision=up_regime)
    gate = _priority_gate(tmp_path, reviewer, block_countertrend_l1=True, regime_refresh_minutes=15)
    ctx = _make_context(regime=MarketRegime.RANGE, timestamp_ms=t0)
    asyncio.run(gate.refresh_regime_if_needed("BTCUSDT", ctx))

    out_short, dec_short = asyncio.run(
        gate.evaluate_order(_make_intent(side=Side.SHORT, target_layer=1, requires_ai_review=False), ctx)
    )
    out_long, dec_long = asyncio.run(
        gate.evaluate_order(_make_intent(side=Side.LONG, target_layer=1, requires_ai_review=False), ctx)
    )
    assert out_short is None
    assert dec_short is not None and dec_short.decision == AIDecisionType.REJECT
    assert "L1 counter-trend SHORT blocked" in dec_short.reason
    assert out_long is not None and dec_long is None
    assert len(reviewer.entry_calls) == 0  # 0 extra LLM calls on L1!

    # 2. AI detects bearish news/DOWNTREND -> blocks L1 LONG, allows L1 SHORT, never blocks exits
    down_regime = AIDecision(
        decision=AIDecisionType.APPROVE,
        size_multiplier=1.0,
        regime=MarketRegime.DOWNTREND,
        confidence=0.9,
        reason="Hawkish FOMC selloff",
    )
    reviewer_dn = MockAIReviewer(regime_decision=down_regime)
    gate_dn = _priority_gate(tmp_path, reviewer_dn, block_countertrend_l1=True, regime_refresh_minutes=15)
    asyncio.run(gate_dn.refresh_regime_if_needed("BTCUSDT", ctx))

    out_long2, dec_long2 = asyncio.run(
        gate_dn.evaluate_order(_make_intent(side=Side.LONG, target_layer=1, requires_ai_review=False), ctx)
    )
    out_short2, dec_short2 = asyncio.run(
        gate_dn.evaluate_order(_make_intent(side=Side.SHORT, target_layer=1, requires_ai_review=False), ctx)
    )
    out_tp, dec_tp = asyncio.run(
        gate_dn.evaluate_order(
            _make_intent(side=Side.LONG, action=OrderAction.CLOSE_TP, target_layer=1, requires_ai_review=False),
            ctx,
        )
    )
    assert out_long2 is None and dec_long2 is not None and dec_long2.decision == AIDecisionType.REJECT
    assert out_short2 is not None and dec_short2 is None
    assert out_tp is not None and dec_tp is None
    assert len(reviewer_dn.entry_calls) == 0

    # 3. AI detects RANGE -> allows both L1 LONG and L1 SHORT
    rng_regime = AIDecision(
        decision=AIDecisionType.APPROVE,
        size_multiplier=1.0,
        regime=MarketRegime.RANGE,
        confidence=0.8,
        reason="Balanced sideways market",
    )
    reviewer_rng = MockAIReviewer(regime_decision=rng_regime)
    gate_rng = _priority_gate(tmp_path, reviewer_rng, block_countertrend_l1=True, regime_refresh_minutes=15)
    asyncio.run(gate_rng.refresh_regime_if_needed("BTCUSDT", ctx))
    out_l3, _ = asyncio.run(
        gate_rng.evaluate_order(_make_intent(side=Side.LONG, target_layer=1, requires_ai_review=False), ctx)
    )
    out_s3, _ = asyncio.run(
        gate_rng.evaluate_order(_make_intent(side=Side.SHORT, target_layer=1, requires_ai_review=False), ctx)
    )
    assert out_l3 is not None and out_s3 is not None


def test_l1_countertrend_gate_disabled_by_default(tmp_path: Path) -> None:
    """When block_countertrend_l1=False (default), UPTREND does not block L1 SHORT."""
    up_regime = AIDecision(
        decision=AIDecisionType.APPROVE,
        size_multiplier=1.0,
        regime=MarketRegime.UPTREND,
        confidence=0.9,
        reason="Rally",
    )
    reviewer = MockAIReviewer(regime_decision=up_regime)
    gate = _priority_gate(tmp_path, reviewer, block_countertrend_l1=False)
    ctx = _make_context(regime=MarketRegime.UPTREND, timestamp_ms=1_700_000_000_000)
    asyncio.run(gate.refresh_regime_if_needed("BTCUSDT", ctx))
    out_short, dec_short = asyncio.run(
        gate.evaluate_order(_make_intent(side=Side.SHORT, target_layer=1, requires_ai_review=False), ctx)
    )
    assert out_short is not None and dec_short is None


