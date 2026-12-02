"""Reranker interface.

Retrieval is a recall problem: fetch a generous candidate set cheaply. Ranking
is a precision problem: put the few chunks that actually answer the question at
the top, because only the top few reach the model's context.

A bi-encoder cannot do the second job well. It embeds the query and the chunk
separately, so it never sees them together and cannot notice that a passage
mentions the right policy but the wrong year. A cross-encoder reads the pair
jointly and scores the match directly. It is far too slow to run over a whole
corpus, which is exactly why it runs last, over ~40 candidates rather than
~40,000 chunks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.rag.vector_store import ScoredChunk


class Reranker(ABC):
    name: str = "base"
    model_id: str = ""
    # False means this is not a trained relevance model. Mirrors
    # Embedder.semantic and LLMProvider.hosted so the capability report can
    # never imply more than is actually running.
    neural: bool = False

    @abstractmethod
    def rerank(self, query: str, chunks: list[ScoredChunk], *, top_k: int) -> list[ScoredChunk]:
        """Reorder `chunks` by relevance to `query` and return the best `top_k`."""

    def describe(self) -> dict[str, object]:
        return {"provider": self.name, "model": self.model_id, "neural": self.neural}


class NoopReranker(Reranker):
    """Passthrough. Keeps the retrieval order and truncates.

    This is the honest default when no reranking model is available: it does
    nothing and says so, rather than applying a weaker heuristic under a name
    that implies a trained model.
    """

    name = "none"
    model_id = "passthrough"
    neural = False

    def rerank(self, query: str, chunks: list[ScoredChunk], *, top_k: int) -> list[ScoredChunk]:
        return chunks[:top_k]
