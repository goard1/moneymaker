"""AI Review Gate package: reviewer abstractions, LLM adapters, fail-safe gate, and shadow logger."""

from src.ai.base import (
    AIResponseParseError,
    BaseAIReviewer,
    build_review_prompts,
    parse_ai_response,
)
from src.ai.gate import (
    EXIT_OR_RISK_ACTIONS,
    AIReviewGate,
    CachedRegime,
    ShadowEvent,
    ShadowLogger,
)
from src.ai.providers import (
    ClaudeReviewer,
    GeminiReviewer,
    MockAIReviewer,
    OpenAIReviewer,
    create_ai_reviewer,
)

__all__ = [
    "AIResponseParseError",
    "AIReviewGate",
    "BaseAIReviewer",
    "CachedRegime",
    "ClaudeReviewer",
    "EXIT_OR_RISK_ACTIONS",
    "GeminiReviewer",
    "MockAIReviewer",
    "OpenAIReviewer",
    "ShadowEvent",
    "ShadowLogger",
    "build_review_prompts",
    "create_ai_reviewer",
    "parse_ai_response",
]
