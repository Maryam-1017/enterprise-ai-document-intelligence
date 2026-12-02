"""LLM provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(slots=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    # True when the answer was produced from supplied context only. The mock
    # provider guarantees this structurally; hosted providers are instructed to
    # and then verified downstream by citation checking.
    grounded: bool = True


class LLMProvider(ABC):
    name: str = "base"
    model: str = ""
    hosted: bool = False

    @abstractmethod
    def complete(
        self,
        *,
        system: str,
        user: str,
        context_blocks: list[str],
        history: list[tuple[str, str]] | None = None,
    ) -> LLMResponse:
        """Answer `user` using only `context_blocks`.

        `history` is passed separately rather than concatenated into `user`.
        A hosted model can tell a prior turn from the current question inside
        one string; a scorer cannot. Folding them together made the extractive
        provider rank sentences against every earlier question in the
        conversation, so asking about leave and then about an employee id
        returned a leave answer.
        """

    def describe(self) -> dict[str, object]:
        return {"provider": self.name, "model": self.model, "hosted": self.hosted}


class LLMError(Exception):
    """Provider call failed in a way the API layer should surface."""
