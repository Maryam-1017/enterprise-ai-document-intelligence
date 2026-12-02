"""LLM provider selection.

`LLM_PROVIDER=auto` (the default) picks Anthropic, then OpenAI, then the
built-in extractive provider, based on which API keys are present. Naming a
provider explicitly makes a missing key an error instead of a silent downgrade,
which is what you want in production.
"""

from __future__ import annotations

import logging
import threading

from app.config import get_settings
from app.llm.base import LLMProvider
from app.llm.mock_provider import MockLLMProvider

logger = logging.getLogger(__name__)
settings = get_settings()

_provider: LLMProvider | None = None
_lock = threading.Lock()


def _build() -> LLMProvider:
    choice = settings.llm_provider

    if choice == "mock":
        logger.info("LLM: built-in extractive provider (explicitly configured).")
        return MockLLMProvider()

    if choice in ("auto", "anthropic") and settings.anthropic_api_key:
        try:
            from app.llm.hosted import AnthropicProvider

            provider = AnthropicProvider(settings.anthropic_api_key, settings.anthropic_model)
            logger.info("LLM: Anthropic %s.", provider.model)
            return provider
        except Exception as exc:
            if choice == "anthropic":
                raise
            logger.warning("Anthropic unavailable (%s); trying the next provider.", exc)

    if choice in ("auto", "openai") and settings.openai_api_key:
        try:
            from app.llm.hosted import OpenAIProvider

            provider = OpenAIProvider(settings.openai_api_key, settings.openai_model)
            logger.info("LLM: OpenAI %s.", provider.model)
            return provider
        except Exception as exc:
            if choice == "openai":
                raise
            logger.warning("OpenAI unavailable (%s); falling back.", exc)

    if choice == "anthropic":
        raise RuntimeError("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set.")
    if choice == "openai":
        raise RuntimeError("LLM_PROVIDER=openai but OPENAI_API_KEY is not set.")

    logger.warning(
        "LLM: no API key found, using the built-in extractive provider. Answers are "
        "assembled verbatim from retrieved text and cannot synthesise or compare. "
        "Set ANTHROPIC_API_KEY or OPENAI_API_KEY for generated answers."
    )
    return MockLLMProvider()


def get_llm() -> LLMProvider:
    global _provider
    if _provider is None:
        with _lock:
            if _provider is None:
                _provider = _build()
    return _provider


def reset_llm() -> None:
    """Drop the cached provider. Used by tests."""
    global _provider
    with _lock:
        _provider = None
