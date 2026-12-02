"""Retrieval.

A three-stage pipeline, each stage narrowing the field:

    recall          dense search  ─┐
                                   ├─ fuse by rank ─ filter ─ rerank ─ diversify
                    BM25 search   ─┘                          precision

Deliberately a separate object from the answer engine. Retrieval quality is
what you measure and tune in a RAG system, so it is kept behind one interface
that evaluation/ can drive directly, without an LLM in the loop.

Every stage is configurable and every stage can be turned off, because the
evaluation harness needs to attribute a change in quality to a specific stage
rather than to the pipeline as a whole.

Tenancy: `organization_id` is required, not optional. There is no code path
that retrieves without it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.config import get_settings
from app.embeddings.registry import get_embedder
from app.rag.fusion import FUSION_STRATEGIES
from app.rag.lexical import get_lexical_store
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

    # Stage-by-stage accounting, so a bad answer can be traced to the stage
    # that caused it instead of being blamed on "retrieval".
    strategy: str = "vector"
    fusion: str = ""
    reranker: str = "none"
    vector_candidates: int = 0
    lexical_candidates: int = 0
    reranked_candidates: int = 0
    vector_ms: int = 0
    lexical_ms: int = 0
    rerank_ms: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    @property
    def top_score(self) -> float:
        return self.chunks[0].score if self.chunks else 0.0

    @property
    def scored_by(self) -> str:
        """Which signal produced the final ordering.

        The evidence label depends on this: a cosine similarity, an RRF score
        and a cross-encoder logit live on completely different scales.
        """
        if self.reranker not in ("", "none"):
            return "rerank"
        if self.strategy == "hybrid":
            return "fusion"
        return "vector"


class Retriever:
    def __init__(
        self,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        strategy: str | None = None,
        fusion: str | None = None,
        reranker=None,
        candidate_k: int | None = None,
        rerank_candidate_k: int | None = None,
    ) -> None:
        self.top_k = top_k or settings.retrieval_top_k
        self.min_score = min_score if min_score is not None else settings.retrieval_min_score
        self.strategy = strategy or settings.retrieval_strategy
        self.fusion = fusion or settings.fusion_strategy
        self.candidate_k = candidate_k or settings.retrieval_candidate_k
        self.rerank_candidate_k = rerank_candidate_k or settings.rerank_candidate_k
        # Injected explicitly by the evaluation harness so several arms can be
        # held at once; resolved lazily otherwise.
        self._reranker = reranker

    @property
    def reranker(self):
        if self._reranker is None:
            from app.reranking.registry import get_reranker

            self._reranker = get_reranker()
        return self._reranker

    def retrieve(
        self,
        db: Session,
        *,
        organization_id: str,
        query: str,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> RetrievalResult:
        started = time.perf_counter()
        query = query.strip()
        if not query:
            return RetrievalResult(query=query, strategy=self.strategy)

        wanted = top_k or self.top_k
        # Over-fetch: fusion needs overlap to reward, and the reranker needs
        # candidates to choose between.
        candidate_k = max(self.candidate_k, wanted * 3)

        embedder = get_embedder()
        result = RetrievalResult(
            query=query,
            embedding_model=embedder.model_id,
            strategy=self.strategy,
        )

        # ------------------------------------------------- stage 1: recall
        vector_started = time.perf_counter()
        store = get_vector_store(db)
        vector_hits = store.search(
            db,
            organization_id=organization_id,
            query_vector=embedder.embed_query(query),
            top_k=candidate_k,
            document_ids=document_ids,
            embedding_model=embedder.model_id,
        )
        result.vector_ms = int((time.perf_counter() - vector_started) * 1000)
        result.vector_candidates = len(vector_hits)

        # The dense floor is applied here, before fusion. BM25 scores are
        # unbounded and corpus-dependent, so the same number would not mean
        # anything comparable on the lexical side.
        vector_hits = [c for c in vector_hits if c.score >= self.min_score]

        lexical_hits: list[ScoredChunk] = []
        if self.strategy == "hybrid":
            lexical_started = time.perf_counter()
            lexical_hits = get_lexical_store().search(
                db,
                organization_id=organization_id,
                query=query,
                top_k=candidate_k,
                document_ids=document_ids,
            )
            result.lexical_ms = int((time.perf_counter() - lexical_started) * 1000)
            result.lexical_candidates = len(lexical_hits)

        # -------------------------------------------------- stage 2: fuse
        if self.strategy == "hybrid" and lexical_hits:
            fuse = FUSION_STRATEGIES.get(self.fusion, FUSION_STRATEGIES["rrf"])
            if self.fusion == "rrf":
                candidates = fuse(
                    vector_hits,
                    lexical_hits,
                    k=settings.fusion_rrf_k,
                    vector_weight=settings.fusion_vector_weight,
                    lexical_weight=settings.fusion_lexical_weight,
                )
            else:
                candidates = fuse(
                    vector_hits,
                    lexical_hits,
                    vector_weight=settings.fusion_vector_weight,
                    lexical_weight=settings.fusion_lexical_weight,
                )
            result.fusion = self.fusion
        else:
            candidates = vector_hits

        result.candidates_considered = len(candidates)

        # ------------------------------------------------ stage 3: rerank
        reranker = self.reranker
        result.reranker = reranker.name
        if reranker.name != "none" and candidates:
            rerank_started = time.perf_counter()
            pool = candidates[: self.rerank_candidate_k]
            result.reranked_candidates = len(pool)
            try:
                candidates = reranker.rerank(query, pool, top_k=wanted)
            except Exception as exc:
                # A reranker failure must degrade to retrieval order, never
                # take down the answer.
                logger.warning("Reranker %s failed (%s); using retrieval order.", reranker.name, exc)
                result.reranker = "none"
                candidates = pool[:wanted]
            result.rerank_ms = int((time.perf_counter() - rerank_started) * 1000)

        # --------------------------------------------- stage 4: diversify
        selected = self._diversify(candidates, wanted)
        result.chunks = self._fit_context(selected)
        result.latency_ms = int((time.perf_counter() - started) * 1000)
        return result

    @staticmethod
    def _diversify(
        chunks: list[ScoredChunk], top_k: int, *, per_document: int = 3
    ) -> list[ScoredChunk]:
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
    def _fit_context(
        chunks: list[ScoredChunk], limit: int = MAX_CONTEXT_CHARS
    ) -> list[ScoredChunk]:
        total = 0
        kept: list[ScoredChunk] = []
        for chunk in chunks:
            size = len(chunk.content)
            if total + size > limit and kept:
                break
            kept.append(chunk)
            total += size
        return kept
