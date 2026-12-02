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
import re
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.config import get_settings
from app.llm.base import LLMError
from app.llm.registry import get_llm
from app.rag.prompts import SYSTEM_PROMPT, build_context_blocks, build_user_message
from app.rag.retriever import Retriever
from app.rag.vector_store import ScoredChunk

logger = logging.getLogger(__name__)
settings = get_settings()

_MARKER_RE = re.compile(r"\[(\d{1,2})\]")

NO_CONTEXT_ANSWER = (
    "I could not find anything about that in the documents available to you. "
    "This may be because no document covers it, because the relevant document "
    "is still processing, or because it was uploaded to a different workspace."
)

# Bands for the evidence label, read off the retrieval score (a cosine
# similarity in [-1, 1]).
#
# The two embedders produce different score distributions and need different
# bands. A trained sentence encoder puts genuinely relevant passages around
# 0.5-0.8. The lexical fallback only scores shared vocabulary, so a correct hit
# typically lands near 0.2-0.4 - applying the semantic bands to it would label
# every correct retrieval "weak" and make the indicator useless.
STRONG_EVIDENCE_SEMANTIC = 0.55
MODERATE_EVIDENCE_SEMANTIC = 0.35
STRONG_EVIDENCE_LEXICAL = 0.30
MODERATE_EVIDENCE_LEXICAL = 0.15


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

    @property
    def total_ms(self) -> int:
        return self.retrieval_ms + self.generation_ms


def _snippet(text: str, limit: int = 320) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "..."


def _evidence_label(chunks: list[ScoredChunk]) -> str:
    """Report evidence strength from measured retrieval scores.

    Deliberately derived from retrieval, not from asking the model how
    confident it is - a self-reported confidence is uncalibrated and tends to
    be high exactly when a model is making something up.
    """
    if not chunks:
        return "none"

    from app.embeddings.registry import get_embedder

    if get_embedder().semantic:
        strong, moderate = STRONG_EVIDENCE_SEMANTIC, MODERATE_EVIDENCE_SEMANTIC
    else:
        strong, moderate = STRONG_EVIDENCE_LEXICAL, MODERATE_EVIDENCE_LEXICAL

    top = chunks[0].score
    if top >= strong:
        return "strong"
    if top >= moderate:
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
            )

        blocks = build_context_blocks(retrieval.chunks)
        llm = get_llm()
        try:
            response = llm.complete(
                system=SYSTEM_PROMPT,
                user=build_user_message(question, history),
                context_blocks=blocks,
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
            evidence=_evidence_label(retrieval.chunks),
            provider=response.provider,
            model=response.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            retrieval_ms=retrieval.latency_ms,
            generation_ms=response.latency_ms,
            chunks_retrieved=len(retrieval.chunks),
            candidates_considered=retrieval.candidates_considered,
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
