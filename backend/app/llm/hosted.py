"""Hosted LLM providers: Anthropic Claude and OpenAI.

Both are thin - the prompt, the grounding rules and the citation contract live
in app/rag/prompts.py so that provider choice never changes answer behaviour.
"""

from __future__ import annotations

import logging
import time

from app.config import get_settings
from app.llm.base import LLMError, LLMProvider, LLMResponse

logger = logging.getLogger(__name__)
settings = get_settings()


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    hosted = True

    def __init__(self, api_key: str, model: str) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise LLMError(
                "The anthropic package is not installed. "
                "Install it with: pip install -r requirements-optional.txt"
            ) from exc
        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def complete(
        self,
        *,
        system: str,
        user: str,
        context_blocks: list[str],
        history: list[tuple[str, str]] | None = None,
    ) -> LLMResponse:
        started = time.perf_counter()
        content = _compose_user_message(user, context_blocks, history)
        try:
            message = self._client.messages.create(
                model=self.model,
                max_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
                system=system,
                messages=[{"role": "user", "content": content}],
            )
        except Exception as exc:
            raise LLMError(f"Anthropic request failed: {exc}") from exc

        text = "".join(block.text for block in message.content if block.type == "text")
        usage = getattr(message, "usage", None)
        return LLMResponse(
            text=text.strip(),
            provider=self.name,
            model=self.model,
            prompt_tokens=getattr(usage, "input_tokens", 0) or 0,
            completion_tokens=getattr(usage, "output_tokens", 0) or 0,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )


class OpenAIProvider(LLMProvider):
    name = "openai"
    hosted = True

    def __init__(self, api_key: str, model: str) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise LLMError(
                "The openai package is not installed. "
                "Install it with: pip install -r requirements-optional.txt"
            ) from exc
        self._client = OpenAI(api_key=api_key)
        self.model = model

    def complete(
        self,
        *,
        system: str,
        user: str,
        context_blocks: list[str],
        history: list[tuple[str, str]] | None = None,
    ) -> LLMResponse:
        started = time.perf_counter()
        content = _compose_user_message(user, context_blocks, history)
        try:
            completion = self._client.chat.completions.create(
                model=self.model,
                max_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
            )
        except Exception as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc

        text = (completion.choices[0].message.content or "").strip()
        usage = getattr(completion, "usage", None)
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )


def _compose_user_message(question: str, context_blocks: list[str]) -> str:
    if not context_blocks:
        return f"No context was retrieved.\n\nQuestion: {question}"
    context = "\n\n".join(context_blocks)
    return (
        "Context extracted from the organization's documents:\n\n"
        f"{context}\n\n"
        "---\n"
        f"Question: {question}"
    )
