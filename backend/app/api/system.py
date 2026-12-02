"""Health, capability reporting and per-organization analytics.

/health/capabilities is the honesty endpoint. It states which AI components are
actually live - real embeddings or the lexical fallback, a hosted LLM or the
extractive one, OCR present or not - so a demo never has to be taken on trust.
"""

from __future__ import annotations

import os

from fastapi import APIRouter
from sqlalchemy import func, select

from app.api.deps import CurrentUser, DbSession
from app.api.schemas import CapabilityReport, StatsResponse
from app.config import get_settings
from app.database.models import (
    Conversation,
    Document,
    DocumentChunk,
    DocumentStatus,
    Message,
    MessageRole,
)
from app.document_processing.ocr import ocr_status
from app.embeddings.registry import get_embedder
from app.llm.registry import get_llm
from app.rag.vector_store import get_vector_store
from app.reranking.registry import get_reranker
from app.storage.local import get_storage

settings = get_settings()
router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "environment": settings.environment}


@router.get("/health/capabilities", response_model=CapabilityReport)
def capabilities(db: DbSession) -> CapabilityReport:
    embedder = get_embedder()
    llm = get_llm()
    ocr = ocr_status()
    reranker = get_reranker()
    warnings: list[str] = []

    if not embedder.semantic:
        warnings.append(
            "Embeddings are using the built-in lexical fallback. Retrieval matches "
            "wording, not meaning. Install sentence-transformers "
            "(pip install -r requirements-optional.txt) and re-index for semantic search."
        )
    if not llm.hosted:
        warnings.append(
            "No hosted LLM configured. Answers are assembled verbatim from retrieved "
            "text and cannot synthesise or compare. Set ANTHROPIC_API_KEY or OPENAI_API_KEY."
        )
    if not ocr.get("available"):
        warnings.append(
            f"OCR unavailable ({ocr.get('reason')}). Scanned documents will not be readable."
        )
    if settings.environment == "production" and not os.getenv("SECRET_KEY"):
        warnings.append("SECRET_KEY is not set from the environment in production.")

    if settings.retrieval_strategy == "hybrid" and not embedder.semantic:
        warnings.append(
            "Hybrid search is on but embeddings are the lexical fallback, so both "
            "signals are lexical. Measured on the sample corpus, BM25 alone ranks "
            "better than this combination (MRR 0.947 vs 0.855) - see evaluation/README.md."
        )

    return CapabilityReport(
        embeddings=embedder.describe(),
        llm=llm.describe(),
        ocr=ocr,
        reranker=reranker.describe(),
        retrieval_strategy=settings.retrieval_strategy,
        fusion_strategy=settings.fusion_strategy,
        vector_store=getattr(get_vector_store(db), "name", "unknown"),
        database="postgresql" if settings.is_postgres else "sqlite",
        job_backend=os.getenv("JOB_BACKEND", "in-process"),
        warnings=warnings,
    )


@router.get("/stats", response_model=StatsResponse)
def stats(user: CurrentUser, db: DbSession) -> StatsResponse:
    org = user.organization_id

    def count_documents(status: DocumentStatus | None = None) -> int:
        stmt = select(func.count(Document.id)).where(Document.organization_id == org)
        if status is not None:
            stmt = stmt.where(Document.status == status)
        return db.scalar(stmt) or 0

    chunks = (
        db.scalar(select(func.count(DocumentChunk.id)).where(DocumentChunk.organization_id == org))
        or 0
    )
    conversations = (
        db.scalar(select(func.count(Conversation.id)).where(Conversation.organization_id == org))
        or 0
    )

    assistant_messages = (
        select(Message)
        .join(Conversation, Conversation.id == Message.conversation_id)
        .where(Conversation.organization_id == org)
        .where(Message.role == MessageRole.ASSISTANT)
        .subquery()
    )
    questions = db.scalar(select(func.count()).select_from(assistant_messages)) or 0
    avg_ms = db.scalar(select(func.avg(assistant_messages.c.latency_ms))) or 0.0
    tokens = (
        db.scalar(
            select(
                func.sum(assistant_messages.c.prompt_tokens + assistant_messages.c.completion_tokens)
            )
        )
        or 0
    )

    storage = get_storage()
    storage_bytes = storage.usage_bytes(org) if hasattr(storage, "usage_bytes") else 0

    return StatsResponse(
        documents_total=count_documents(),
        documents_ready=count_documents(DocumentStatus.READY),
        documents_failed=count_documents(DocumentStatus.FAILED),
        documents_processing=count_documents(DocumentStatus.PROCESSING)
        + count_documents(DocumentStatus.PENDING),
        chunks_total=chunks,
        conversations_total=conversations,
        questions_asked=questions,
        storage_bytes=storage_bytes,
        avg_answer_ms=round(float(avg_ms), 1),
        tokens_used=int(tokens),
    )
