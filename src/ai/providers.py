"""LLM provider adapters (Gemini, OpenAI, Claude, Mock) using httpx.AsyncClient."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Callable, Literal

import httpx

from src.ai.base import (
    AIResponseParseError,
    BaseAIReviewer,
    build_review_prompts,
    parse_ai_response,
)
from src.models import (
    AIDecision,
    AIDecisionType,
    AIGateConfig,
    MarketContext,
    MarketRegime,
)


class _HTTPReviewer(BaseAIReviewer):
    """Shared async HTTP transport/client management for REST LLM providers."""

    env_var_name: str = ""
    default_model: str = ""
    default_base_url: str = ""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 3.0,
        base_url: str | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model or self.default_model
        self.api_key = api_key if api_key is not None else os.getenv(self.env_var_name, "")
        self.timeout_seconds = float(timeout_seconds)
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self._external_client = client is not None
        self._client = client
        self._transport = transport

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout_seconds,
                transport=self._transport,
            )
        return self._client

    def _require_api_key(self) -> str:
        if not self.api_key:
            raise ValueError(f"Missing API key: set {self.env_var_name} or pass api_key")
        return self.api_key

    async def close(self) -> None:
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    async def review_entry(self, context: MarketContext) -> AIDecision:
        return await self._invoke(context, mode="entry")

    async def assess_regime(self, context: MarketContext) -> AIDecision:
        return await self._invoke(context, mode="regime")

    async def _invoke(
        self,
        context: MarketContext,
        mode: Literal["entry", "regime"],
    ) -> AIDecision:
        system_prompt, user_prompt = build_review_prompts(context, mode=mode)
        start = time.perf_counter()
        raw_text = await self._call_api(system_prompt, user_prompt)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return parse_ai_response(raw_text, provider=self.provider_name, latency_ms=latency_ms)

    async def _call_api(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class GeminiReviewer(_HTTPReviewer):
    """Google Generative Language API (`generateContent`) adapter."""

    provider_name = "gemini"
    env_var_name = "GEMINI_API_KEY"
    default_model = "gemini-3.5-flash-lite"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta"
    fallback_models: tuple[str, ...] = (
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-flash-lite-latest",
    )

    async def _call_api(self, system_prompt: str, user_prompt: str) -> str:
        api_key = self._require_api_key()
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        client = self._get_client()
        models_to_try = [self.model] + [m for m in self.fallback_models if m != self.model]
        last_exc: Exception | None = None

        for model_id in models_to_try:
            url = f"{self.base_url}/models/{model_id}:generateContent"
            gen_cfg: dict[str, Any] = {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            }
            if "flash-lite" in model_id and "latest" not in model_id:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}
            elif "hydrogen" in model_id or "3.6" in model_id or "3.8" in model_id:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}

            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": gen_cfg,
            }
            try:
                response = await client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()

                candidates = data.get("candidates")
                if not isinstance(candidates, list) or not candidates:
                    raise AIResponseParseError(f"Gemini response missing candidates: {data}")
                parts = candidates[0].get("content", {}).get("parts", [])
                texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
                if not texts:
                    raise AIResponseParseError(f"Gemini response candidate missing text parts: {data}")
                return "\n".join(texts)
            except Exception as exc:
                last_exc = exc
                continue

        if last_exc is not None:
            raise last_exc
        raise AIResponseParseError("No Gemini model succeeded")


class OpenAIReviewer(_HTTPReviewer):
    """OpenAI Chat Completions API adapter with JSON object response format."""

    provider_name = "openai"
    env_var_name = "OPENAI_API_KEY"
    default_model = "gpt-4o-mini"
    default_base_url = "https://api.openai.com/v1"

    async def _call_api(self, system_prompt: str, user_prompt: str) -> str:
        api_key = self._require_api_key()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        client = self._get_client()
        response = await client.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AIResponseParseError(f"OpenAI response missing choices: {data}")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise AIResponseParseError(f"OpenAI response missing message content: {data}")
        return content


class ClaudeReviewer(_HTTPReviewer):
    """Anthropic Messages API adapter."""

    provider_name = "claude"
    env_var_name = "ANTHROPIC_API_KEY"
    default_model = "claude-3-5-haiku-latest"
    default_base_url = "https://api.anthropic.com/v1"
    anthropic_version = "2023-06-01"

    async def _call_api(self, system_prompt: str, user_prompt: str) -> str:
        api_key = self._require_api_key()
        url = f"{self.base_url}/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": self.anthropic_version,
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": 512,
            "temperature": 0.1,
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": user_prompt},
            ],
        }
        client = self._get_client()
        response = await client.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()

        blocks = data.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise AIResponseParseError(f"Claude response missing content blocks: {data}")
        texts = [
            b.get("text", "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        ]
        if not texts:
            raise AIResponseParseError(f"Claude response missing text block: {data}")
        return "\n".join(texts)


class MockAIReviewer(BaseAIReviewer):
    """Deterministic reviewer for unit tests, backtests, and shadow evaluation."""

    provider_name = "mock"
    _EXTREME_KEYWORDS = (
        "flash crash",
        "liquidation cascade",
        "exchange halt",
        "hack",
        "depeg",
        "insolvency",
    )

    def __init__(
        self,
        entry_decision: AIDecision | None = None,
        regime_decision: AIDecision | None = None,
        delay_seconds: float = 0.0,
        raise_error: Exception | None = None,
        entry_handler: Callable[[MarketContext], AIDecision] | None = None,
        regime_handler: Callable[[MarketContext], AIDecision] | None = None,
    ) -> None:
        self.entry_decision = entry_decision
        self.regime_decision = regime_decision
        self.delay_seconds = delay_seconds
        self.raise_error = raise_error
        self.entry_handler = entry_handler
        self.regime_handler = regime_handler
        self.entry_calls: list[MarketContext] = []
        self.regime_calls: list[MarketContext] = []

    @property
    def call_count(self) -> int:
        return len(self.entry_calls) + len(self.regime_calls)

    def _default_decision(self, context: MarketContext, mode: str) -> AIDecision:
        joined_news = " ".join(context.news_headlines).lower()
        vol_spike = bool(context.derivatives_data.get("volatility_spike", False))
        if vol_spike or any(kw in joined_news for kw in self._EXTREME_KEYWORDS):
            return AIDecision(
                decision=AIDecisionType.REJECT,
                size_multiplier=0.0,
                regime=MarketRegime.EXTREME_RISK,
                confidence=0.95,
                reason=f"Mock {mode}: extreme tail-risk signal detected",
                latency_ms=1.0,
                provider=self.provider_name,
                is_fallback=False,
            )
        return AIDecision(
            decision=AIDecisionType.APPROVE,
            size_multiplier=1.0,
            regime=context.regime_1h,
            confidence=0.85,
            reason=f"Mock {mode}: conditions nominal",
            latency_ms=1.0,
            provider=self.provider_name,
            is_fallback=False,
        )

    async def review_entry(self, context: MarketContext) -> AIDecision:
        self.entry_calls.append(context)
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.raise_error is not None:
            raise self.raise_error
        if self.entry_handler is not None:
            return self.entry_handler(context)
        if self.entry_decision is not None:
            return self.entry_decision.model_copy(update={"provider": self.provider_name})
        return self._default_decision(context, "entry")

    async def assess_regime(self, context: MarketContext) -> AIDecision:
        self.regime_calls.append(context)
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.raise_error is not None:
            raise self.raise_error
        if self.regime_handler is not None:
            return self.regime_handler(context)
        if self.regime_decision is not None:
            return self.regime_decision.model_copy(update={"provider": self.provider_name})
        return self._default_decision(context, "regime")


def create_ai_reviewer(config: AIGateConfig, **kwargs: Any) -> BaseAIReviewer:
    """Instantiate the configured LLM reviewer adapter from AIGateConfig."""
    provider = config.provider.lower()
    common_kwargs: dict[str, Any] = {
        "model": config.model,
        "timeout_seconds": config.timeout_seconds,
        **kwargs,
    }
    if provider == "gemini":
        return GeminiReviewer(**common_kwargs)
    if provider == "openai":
        return OpenAIReviewer(**common_kwargs)
    if provider == "claude":
        return ClaudeReviewer(**common_kwargs)
    raise ValueError(f"Unsupported AI provider: {config.provider!r}")
