"""The RAG answer engine: retrieve, generate, then verify the citations.

The verification step is the part that matters. An LLM told to cite its sources
will sometimes cite a marker that was never in the context, or state a fact with
no citation at all. Both are checkable without another model call, so they are
checked here:

* Markers outside the retrieved range are stripped from the answer, and the
  response is flagged as not fully grounded.
* Only markers the answer actually used become citations, so the source list
  reflects the answer rather than the whole retrieval set.
* Evidence strength is reported from retrieval scores - a measured quantity -
  never from asking the model how confident it feels.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.config import get_settings
from app.llm.base import LLMError
from app.llm.registry import get_llm
from app.rag.prompts import SYSTEM_PROMPT, build_context_blocks
from app.rag.retriever import RetrievalResult, Retriever

logger = logging.getLogger(__name__)
settings = get_settings()

_MARKER_RE = re.compile(r"\[(\d{1,2})\]")

NO_CONTEXT_ANSWER = (
    "I could not find anything about that in the documents available to you. "
    "This may be because no document covers it, because the relevant document "
    "is still processing, or because it was uploaded to a different workspace."
)

LOW_EVIDENCE_ANSWER = (
    "I found some loosely related passages, but none of them actually answer "
    "that question, so I am not going to guess. Try naming the document or "
    "using wording closer to how it would appear in the text."
)

# Ordering for the answer gate. A question is answered only when its evidence
# reaches the configured floor.
_EVIDENCE_RANK = {"none": 0, "weak": 1, "moderate": 2, "strong": 3}


def _below_floor(evidence: str, floor: str) -> bool:
    if floor == "none":
        return False
    return _EVIDENCE_RANK.get(evidence, 0) < _EVIDENCE_RANK.get(floor, 0)

# Bands for the evidence label.
#
# Since Stage 2 the final `score` can come from three incompatible scales: a
# cosine similarity in [-1, 1], a reciprocal-rank-fusion score of roughly
# 1/60 per list, or an unbounded cross-encoder logit. Thresholding whichever
# one happens to be last would make the indicator meaningless, so the label is
# always computed from the best *calibrated* signal available, in this order:
#
#   1. cross-encoder relevance, squashed through a sigmoid into a probability
#   2. dense cosine similarity (different bands per embedder, see below)
#   3. lexical rank, when a chunk was found by BM25 alone
#
# A trained sentence encoder puts genuinely relevant passages around 0.5-0.8.
# The hashing fallback only scores shared vocabulary, so a correct hit lands
# nearer 0.2-0.4; applying the semantic bands to it would label every correct
# retrieval "weak" and make the indicator useless.
STRONG_EVIDENCE_SEMANTIC = 0.55
MODERATE_EVIDENCE_SEMANTIC = 0.35
STRONG_EVIDENCE_LEXICAL = 0.30
MODERATE_EVIDENCE_LEXICAL = 0.15

# Cross-encoder logits put a confident match well above 0; sigmoid(0) = 0.5.
STRONG_EVIDENCE_RERANK = 0.50
MODERATE_EVIDENCE_RERANK = 0.20


@dataclass(slots=True)
class Citation:
    marker: int
    chunk_id: str
    document_id: str
    document_title: str
    page_start: int
    page_end: int
    score: float
    snippet: str


@dataclass(slots=True)
class AnswerResult:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    grounded: bool = True
    evidence: str = "none"
    provider: str = ""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieval_ms: int = 0
    generation_ms: int = 0
    chunks_retrieved: int = 0
    candidates_considered: int = 0

    # Which retrieval stages produced this answer. Surfaced through the API so
    # a user can tell whether an answer came from dense search, fusion or a
    # reranker without reading the server log.
    strategy: str = "vector"
    reranker: str = "none"
    scored_by: str = "vector"


    @property
    def total_ms(self) -> int:
        return self.retrieval_ms + self.generation_ms


def _snippet(text: str, limit: int = 320) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "..."


def _band(value: float, strong: float, moderate: float) -> str:
    if value >= strong:
        return "strong"
    if value >= moderate:
        return "moderate"
    return "weak"


def _evidence_label(result: "RetrievalResult") -> str:
    """Report evidence strength from measured retrieval scores.

    Deliberately derived from retrieval, not from asking the model how
    confident it is - a self-reported confidence is uncalibrated and tends to
    be high exactly when a model is making something up.

    Uses the best calibrated signal available rather than the final ordering
    score, which since Stage 2 may be on any of three incompatible scales.
    """
    chunks = result.chunks
    if not chunks:
        return "none"

    top = chunks[0]

    # 1. A trained cross-encoder is the best relevance estimate we have.
    #    Its output is a logit, so squash it into a probability first. The
    #    proximity heuristic is NOT trained, so it is excluded here and falls
    #    through to the signals below.
    if result.reranker == "cross-encoder" and top.rerank_score is not None:
        probability = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, top.rerank_score))))
        return _band(probability, STRONG_EVIDENCE_RERANK, MODERATE_EVIDENCE_RERANK)

    # 2. Dense cosine, on the band appropriate to the active embedder.
    from app.embeddings.registry import get_embedder

    if get_embedder().semantic:
        strong, moderate = STRONG_EVIDENCE_SEMANTIC, MODERATE_EVIDENCE_SEMANTIC
    else:
        strong, moderate = STRONG_EVIDENCE_LEXICAL, MODERATE_EVIDENCE_LEXICAL

    dense = [c.vector_score for c in chunks if c.vector_score is not None]
    if dense:
        return _band(max(dense), strong, moderate)

    # 3. Found by BM25 alone - no dense score to judge it by. An exact term
    #    match at the top of the lexical list is real evidence, but it is not
    #    evidence of semantic relevance, so it is never called "strong".
    if top.lexical_rank == 1:
        return "moderate"
    return "weak"


class RAGEngine:
    def __init__(self, retriever: Retriever | None = None) -> None:
        self.retriever = retriever or Retriever()

    def answer(
        self,
        db: Session,
        *,
        organization_id: str,
        question: str,
        history: list[tuple[str, str]] | None = None,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
    ) -> AnswerResult:
        retrieval = self.retriever.retrieve(
            db,
            organization_id=organization_id,
            query=question,
            top_k=top_k,
            document_ids=document_ids,
        )

        if retrieval.is_empty:
            return AnswerResult(
                answer=NO_CONTEXT_ANSWER,
                grounded=True,  # declining to answer IS grounded behaviour
                evidence="none",
                retrieval_ms=retrieval.latency_ms,
                candidates_considered=retrieval.candidates_considered,
                strategy=retrieval.strategy,
                reranker=retrieval.reranker,
                scored_by=retrieval.scored_by,
            )

        evidence = _evidence_label(retrieval)

        # Vector search always returns its nearest neighbours, however distant.
        # On a corpus of any size that means an off-topic question still gets a
        # full context block, and a model handed plausible-looking text will
        # generally find something to say about it. Refusing below the
        # relevance band for the active embedder is what turns "nothing
        # relevant was retrieved" into an actual refusal.
        if _below_floor(evidence, settings.answer_min_evidence):
            return AnswerResult(
                answer=LOW_EVIDENCE_ANSWER,
                grounded=True,
                evidence=evidence,
                retrieval_ms=retrieval.latency_ms,
                chunks_retrieved=len(retrieval.chunks),
                candidates_considered=retrieval.candidates_considered,
                strategy=retrieval.strategy,
                reranker=retrieval.reranker,
                scored_by=retrieval.scored_by,
            )

        blocks = build_context_blocks(retrieval.chunks)
        llm = get_llm()
        try:
            response = llm.complete(
                system=SYSTEM_PROMPT,
                user=question,
                context_blocks=blocks,
                history=history,
            )
        except LLMError as exc:
            logger.error("LLM call failed: %s", exc)
            raise

        answer_text, used_markers, had_invalid = self._verify_markers(
            response.text, valid_count=len(retrieval.chunks)
        )
        citations = [
            Citation(
                marker=marker,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                score=chunk.score,
                snippet=_snippet(chunk.content),
            )
            for marker, chunk in (
                (m, retrieval.chunks[m - 1]) for m in sorted(used_markers)
            )
        ]

        return AnswerResult(
            answer=answer_text,
            citations=citations,
            grounded=response.grounded and not had_invalid and bool(citations),
            evidence=evidence,
            provider=response.provider,
            model=response.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            retrieval_ms=retrieval.latency_ms,
            generation_ms=response.latency_ms,
            chunks_retrieved=len(retrieval.chunks),
            candidates_considered=retrieval.candidates_considered,
            strategy=retrieval.strategy,
            reranker=retrieval.reranker,
            scored_by=retrieval.scored_by,
        )

    @staticmethod
    def _verify_markers(answer: str, *, valid_count: int) -> tuple[str, set[int], bool]:
        """Strip citations pointing at sources that were never retrieved.

        Returns (cleaned answer, markers actually used, whether any were invalid).
        """
        used: set[int] = set()
        invalid = False

        def replace(match: re.Match[str]) -> str:
            nonlocal invalid
            marker = int(match.group(1))
            if 1 <= marker <= valid_count:
                used.add(marker)
                return match.group(0)
            invalid = True
            logger.warning(
                "Model cited [%d] but only %d sources were retrieved; removing it.",
                marker,
                valid_count,
            )
            return ""

        cleaned = _MARKER_RE.sub(replace, answer)
        # Tidy the spacing a removed marker leaves behind.
        cleaned = re.sub(r" {2,}", " ", cleaned)
        cleaned = re.sub(r" +([.,;:])", r"\1", cleaned)
        return cleaned.strip(), used, invalid


_engine: RAGEngine | None = None


def get_engine() -> RAGEngine:
    global _engine
    if _engine is None:
        _engine = RAGEngine()
    return _engine
