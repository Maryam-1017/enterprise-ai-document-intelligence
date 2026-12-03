"""Request and response models.

Separate from the ORM on purpose: it keeps internal columns (password hashes,
storage keys, raw embeddings) from leaking through a response by accident.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


# ----------------------------------------------------------------------- auth


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=256)
    full_name: str = Field(default="", max_length=200)
    organization_name: str = Field(default="", max_length=200)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=256)


class OrganizationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    slug: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    email: str
    full_name: str
    role: str
    organization_id: str
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserOut


# ------------------------------------------------------------------ documents


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    filename: str
    title: str
    extension: str
    content_type: str
    size_bytes: int
    category: str
    tags: list[str] = Field(default_factory=list)
    status: str
    error_message: str = ""
    page_count: int
    chunk_count: int
    character_count: int
    used_ocr: bool
    created_at: datetime
    processed_at: datetime | None = None


class DocumentListResponse(BaseModel):
    items: list[DocumentOut]
    total: int
    limit: int
    offset: int


class UploadResult(BaseModel):
    filename: str
    status: str  # accepted | duplicate | rejected
    document_id: str | None = None
    detail: str = ""


class UploadResponse(BaseModel):
    accepted: int
    duplicates: int
    rejected: int
    results: list[UploadResult]


class DocumentUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=500)
    category: str | None = Field(default=None, max_length=120)
    tags: list[str] | None = None


# ----------------------------------------------------------------------- chat


class CitationOut(BaseModel):
    marker: int
    document_id: str
    document_title: str
    page_start: int
    page_end: int
    score: float
    snippet: str
    chunk_id: str | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    document_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=25)


class AnswerMeta(BaseModel):
    provider: str
    model: str
    evidence: str
    strategy: str = "vector"
    reranker: str = "none"
    scored_by: str = "vector"
    grounded: bool
    chunks_retrieved: int
    candidates_considered: int
    retrieval_ms: int
    generation_ms: int
    total_ms: int
    prompt_tokens: int
    completion_tokens: int


class AskResponse(BaseModel):
    conversation_id: str
    message_id: str
    answer: str
    citations: list[CitationOut]
    meta: AnswerMeta


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    created_at: datetime
    citations: list[CitationOut] = Field(default_factory=list)
    grounded: bool = True


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    # Populated by the list endpoint so a sidebar can show a thread without
    # fetching each one. The detail endpoint leaves them at their defaults.
    preview: str = ""
    message_count: int = 0


class ConversationDetail(ConversationOut):
    messages: list[MessageOut] = Field(default_factory=list)


# --------------------------------------------------------------------- system


class CapabilityReport(BaseModel):
    embeddings: dict
    llm: dict
    ocr: dict
    reranker: dict = Field(default_factory=dict)
    retrieval_strategy: str = "vector"
    fusion_strategy: str = ""
    vector_store: str
    database: str
    job_backend: str
    warnings: list[str] = Field(default_factory=list)


class StatsResponse(BaseModel):
    documents_total: int
    documents_ready: int
    documents_failed: int
    documents_processing: int
    chunks_total: int
    conversations_total: int
    questions_asked: int
    storage_bytes: int
    avg_answer_ms: float
    tokens_used: int


class ActivityPoint(BaseModel):
    """One UTC day of assistant activity."""

    date: str  # YYYY-MM-DD
    questions: int
    avg_ms: float


class ActivityResponse(BaseModel):
    days: int
    total_questions: int
    busiest_day: str = ""
    points: list[ActivityPoint] = Field(default_factory=list)
