"""Retrieval.

Deliberately a separate object from the answer engine. Retrieval quality is
what you measure and tune in a RAG system, and keeping it behind one interface
means evaluation/ can score it on its own, and Stage 2 (BM25 hybrid search,
cross-encoder reranking) slots in by adding steps here without touching the
engine or the API.

Tenancy: `organization_id` is required, not optional. There is no code path
that retrieves without it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.config import get_settings
from app.embeddings.registry import get_embedder
from app.rag.vector_store import ScoredChunk, get_vector_store

logger = logging.getLogger(__name__)
settings = get_settings()

# Retrieved chunks are capped so a handful of long chunks cannot crowd out the
# instructions or blow the context window.
MAX_CONTEXT_CHARS = 12_000


@dataclass(slots=True)
class RetrievalResult:
    chunks: list[ScoredChunk] = field(default_factory=list)
    query: str = ""
    candidates_considered: int = 0
    embedding_model: str = ""
    latency_ms: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    @property
    def top_score(self) -> float:
        return self.chunks[0].score if self.chunks else 0.0


class Retriever:
    def __init__(self, *, top_k: int | None = None, min_score: float | None = None) -> None:
        self.top_k = top_k or settings.retrieval_top_k
        self.min_score = min_score if min_score is not None else settings.retrieval_min_score

    def retrieve(
        self,
        db: Session,
        *,
        organization_id: str,
        query: str,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> RetrievalResult:
        import time

        started = time.perf_counter()
        query = query.strip()
        if not query:
            return RetrievalResult(query=query)

        embedder = get_embedder()
        store = get_vector_store(db)
        query_vector = embedder.embed_query(query)

        # Over-fetch, then filter and diversify. The extra candidates are what
        # a reranker will consume in Stage 2.
        candidate_k = max(settings.retrieval_candidate_k, (top_k or self.top_k) * 3)
        candidates = store.search(
            db,
            organization_id=organization_id,
            query_vector=query_vector,
            top_k=candidate_k,
            document_ids=document_ids,
            embedding_model=embedder.model_id,
        )

        kept = [c for c in candidates if c.score >= self.min_score]
        selected = self._diversify(kept, top_k or self.top_k)
        selected = self._fit_context(selected)

        return RetrievalResult(
            chunks=selected,
            query=query,
            candidates_considered=len(candidates),
            embedding_model=embedder.model_id,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    @staticmethod
    def _diversify(chunks: list[ScoredChunk], top_k: int, *, per_document: int = 3) -> list[ScoredChunk]:
        """Cap how many chunks any single document contributes.

        Without this, one long document that matches well takes every slot, and
        questions spanning several documents get a one-sided answer. Chunks are
        taken in score order, so the cap costs nothing when only one document
        is relevant - it backfills from the remainder.
        """
        if not chunks:
            return []
        selected: list[ScoredChunk] = []
        counts: dict[str, int] = {}
        overflow: list[ScoredChunk] = []

        for chunk in chunks:
            if counts.get(chunk.document_id, 0) < per_document:
                selected.append(chunk)
                counts[chunk.document_id] = counts.get(chunk.document_id, 0) + 1
            else:
                overflow.append(chunk)
            if len(selected) >= top_k:
                return selected

        for chunk in overflow:
            if len(selected) >= top_k:
                break
            selected.append(chunk)
        return selected

    @staticmethod
    def _fit_context(chunks: list[ScoredChunk], limit: int = MAX_CONTEXT_CHARS) -> list[ScoredChunk]:
        total = 0
        kept: list[ScoredChunk] = []
        for chunk in chunks:
            size = len(chunk.content)
            if total + size > limit and kept:
                break
            kept.append(chunk)
            total += size
        return kept
