"""Chat and question answering."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.api.deps import CurrentUser, DbSession
from app.api.schemas import (
    AnswerMeta,
    AskRequest,
    AskResponse,
    CitationOut,
    ConversationDetail,
    ConversationOut,
    MessageOut,
)
from app.database.models import (
    Citation,
    Conversation,
    Document,
    Message,
    MessageRole,
    utcnow,
)
from app.llm.base import LLMError
from app.rag.engine import get_engine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

# Turns fed back to the model for follow-up questions.
HISTORY_TURNS = 8
TITLE_MAX_CHARS = 80


def _citation_out(citation: Citation) -> CitationOut:
    return CitationOut(
        marker=citation.marker,
        document_id=citation.document_id,
        document_title=citation.document_title,
        page_start=citation.page_start,
        page_end=citation.page_end,
        score=round(citation.score, 4),
        snippet=citation.snippet,
        chunk_id=citation.chunk_id,
    )


def _load_conversation(db, user, conversation_id: str) -> Conversation:
    conversation = db.scalar(
        select(Conversation)
        .where(Conversation.id == conversation_id)
        .where(Conversation.organization_id == user.organization_id)
        .where(Conversation.user_id == user.id)
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, user: CurrentUser, db: DbSession) -> AskResponse:
    """Ask a question against this organization's documents."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    if payload.conversation_id:
        conversation = _load_conversation(db, user, payload.conversation_id)
    else:
        conversation = Conversation(
            organization_id=user.organization_id,
            user_id=user.id,
            title=question[:TITLE_MAX_CHARS] + ("..." if len(question) > TITLE_MAX_CHARS else ""),
        )
        db.add(conversation)
        db.flush()

    # Validate any document filter against this tenant, so a filter can only
    # ever narrow the search - never widen it to someone else's documents.
    document_ids: list[str] | None = None
    if payload.document_ids:
        owned = set(
            db.scalars(
                select(Document.id)
                .where(Document.organization_id == user.organization_id)
                .where(Document.id.in_(payload.document_ids))
            )
        )
        missing = set(payload.document_ids) - owned
        if missing:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown document id(s): {', '.join(sorted(missing))}",
            )
        document_ids = sorted(owned)

    history = [
        (m.role.value, m.content)
        for m in db.scalars(
            select(Message)
            .where(Message.conversation_id == conversation.id)
            .order_by(Message.created_at.desc())
            .limit(HISTORY_TURNS)
        ).all()[::-1]
    ]

    db.add(
        Message(conversation_id=conversation.id, role=MessageRole.USER, content=question)
    )
    db.flush()

    try:
        result = get_engine().answer(
            db,
            organization_id=user.organization_id,
            question=question,
            history=history,
            document_ids=document_ids,
            top_k=payload.top_k,
        )
    except LLMError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"The language model could not be reached: {exc}",
        ) from exc

    assistant = Message(
        conversation_id=conversation.id,
        role=MessageRole.ASSISTANT,
        content=result.answer,
        llm_provider=result.provider,
        llm_model=result.model,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        latency_ms=result.total_ms,
        grounded=result.grounded,
    )
    db.add(assistant)
    db.flush()

    for citation in result.citations:
        db.add(
            Citation(
                message_id=assistant.id,
                document_id=citation.document_id,
                chunk_id=citation.chunk_id,
                marker=citation.marker,
                document_title=citation.document_title,
                page_start=citation.page_start,
                page_end=citation.page_end,
                score=citation.score,
                snippet=citation.snippet,
            )
        )

    conversation.updated_at = utcnow()
    db.commit()

    return AskResponse(
        conversation_id=conversation.id,
        message_id=assistant.id,
        answer=result.answer,
        citations=[
            CitationOut(
                marker=c.marker,
                document_id=c.document_id,
                document_title=c.document_title,
                page_start=c.page_start,
                page_end=c.page_end,
                score=round(c.score, 4),
                snippet=c.snippet,
                chunk_id=c.chunk_id,
            )
            for c in result.citations
        ],
        meta=AnswerMeta(
            provider=result.provider,
            model=result.model,
            evidence=result.evidence,
            strategy=result.strategy,
            reranker=result.reranker,
            scored_by=result.scored_by,
            grounded=result.grounded,
            chunks_retrieved=result.chunks_retrieved,
            candidates_considered=result.candidates_considered,
            retrieval_ms=result.retrieval_ms,
            generation_ms=result.generation_ms,
            total_ms=result.total_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        ),
    )


PREVIEW_CHARS = 140


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(user: CurrentUser, db: DbSession) -> list[ConversationOut]:
    """Threads for the signed-in user, most recently updated first.

    Carries the last message and a message count so a sidebar can render a
    useful row without a request per thread. Both are correlated subqueries
    rather than a second round trip or a Python loop over messages.
    """
    last_message = (
        select(Message.content)
        .where(Message.conversation_id == Conversation.id)
        .order_by(Message.created_at.desc())
        .limit(1)
        .correlate(Conversation)
        .scalar_subquery()
    )
    message_count = (
        select(func.count(Message.id))
        .where(Message.conversation_id == Conversation.id)
        .correlate(Conversation)
        .scalar_subquery()
    )

    rows = db.execute(
        select(Conversation, last_message, message_count)
        .where(Conversation.organization_id == user.organization_id)
        .where(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
        .limit(100)
    ).all()

    conversations = []
    for conversation, preview, count in rows:
        text = " ".join((preview or "").split())
        if len(text) > PREVIEW_CHARS:
            text = text[: PREVIEW_CHARS - 1].rstrip() + "…"
        conversations.append(
            ConversationOut(
                id=conversation.id,
                title=conversation.title,
                created_at=conversation.created_at,
                updated_at=conversation.updated_at,
                preview=text,
                message_count=count or 0,
            )
        )
    return conversations


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str, user: CurrentUser, db: DbSession) -> ConversationDetail:
    conversation = _load_conversation(db, user, conversation_id)
    messages = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .options(selectinload(Message.citations))
        .order_by(Message.created_at)
    ).all()
    return ConversationDetail(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=[
            MessageOut(
                id=m.id,
                role=m.role.value,
                content=m.content,
                created_at=m.created_at,
                grounded=m.grounded,
                citations=[_citation_out(c) for c in sorted(m.citations, key=lambda c: c.marker)],
            )
            for m in messages
        ],
    )


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
)
def delete_conversation(conversation_id: str, user: CurrentUser, db: DbSession) -> None:
    conversation = _load_conversation(db, user, conversation_id)
    db.delete(conversation)
    db.commit()


@router.get("/stats")
def chat_stats(user: CurrentUser, db: DbSession) -> dict:
    total = db.scalar(
        select(func.count(Conversation.id)).where(
            Conversation.organization_id == user.organization_id
        )
    )
    return {"conversations": total or 0}
