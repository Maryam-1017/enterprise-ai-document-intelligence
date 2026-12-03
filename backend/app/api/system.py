"""Health, capability reporting and per-organization analytics.

/health/capabilities is the honesty endpoint. It states which AI components are
actually live - real embeddings or the lexical fallback, a hosted LLM or the
extractive one, OCR present or not - so a demo never has to be taken on trust.
"""

from __future__ import annotations

import os
from datetime import date, timedelta, timezone

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from app.api.deps import CurrentUser, DbSession
from app.api.schemas import ActivityPoint, ActivityResponse, CapabilityReport, StatsResponse
from app.config import get_settings
from app.database.models import (
    Conversation,
    Document,
    DocumentChunk,
    DocumentStatus,
    Message,
    MessageRole,
    utcnow,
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


# Bound on how many assistant messages one activity call will inspect. The
# series is bucketed in Python rather than with a SQL GROUP BY because date
# truncation is spelled differently in SQLite and Postgres, and the stored
# timestamps are tz-aware on Postgres but naive on SQLite, which makes a
# bound datetime parameter compare unreliably across the two. Reading a
# capped, ordered window and bucketing here is correct on both. If an
# organization ever outgrows this, it becomes a dialect-aware GROUP BY.
ACTIVITY_SCAN_LIMIT = 20_000


@router.get("/stats/activity", response_model=ActivityResponse)
def activity(
    user: CurrentUser,
    db: DbSession,
    days: int = Query(30, ge=1, le=180),
) -> ActivityResponse:
    """Questions answered per UTC day, oldest bucket first.

    Every day in the window is returned, including the empty ones, so the
    caller can plot the series without inferring gaps.
    """
    org = user.organization_id

    rows = db.execute(
        select(Message.created_at, Message.latency_ms)
        .join(Conversation, Conversation.id == Message.conversation_id)
        .where(Conversation.organization_id == org)
        .where(Message.role == MessageRole.ASSISTANT)
        .order_by(Message.created_at.desc())
        .limit(ACTIVITY_SCAN_LIMIT)
    ).all()

    today = utcnow().date()
    window = [today - timedelta(days=offset) for offset in range(days - 1, -1, -1)]
    counts: dict[date, int] = {day: 0 for day in window}
    latencies: dict[date, int] = {day: 0 for day in window}
    oldest = window[0]

    for created_at, latency_ms in rows:
        # SQLite returns naive datetimes; Postgres returns aware ones.
        moment = created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
        day = moment.astimezone(timezone.utc).date()
        if day < oldest or day > today:
            continue
        counts[day] += 1
        latencies[day] += latency_ms or 0

    points = [
        ActivityPoint(
            date=day.isoformat(),
            questions=counts[day],
            avg_ms=round(latencies[day] / counts[day], 1) if counts[day] else 0.0,
        )
        for day in window
    ]
    busiest = max(points, key=lambda p: p.questions, default=None)

    return ActivityResponse(
        days=days,
        total_questions=sum(counts.values()),
        busiest_day=busiest.date if busiest and busiest.questions else "",
        points=points,
    )
