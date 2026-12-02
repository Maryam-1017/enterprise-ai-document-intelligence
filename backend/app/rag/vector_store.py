"""Vector storage and similarity search.

Two backends, one interface:

* `SqlVectorStore` (default) keeps float32 bytes in `document_chunks.embedding`
  and scores candidates with a single numpy matrix multiply. Identical on
  SQLite and Postgres, no extension needed. It is exact (not approximate), and
  comfortably fast into the low hundreds of thousands of chunks, which covers
  every realistic portfolio and pilot deployment.

* `PgVectorStore` pushes the search into Postgres with pgvector's `<=>`
  operator and an HNSW index, so the database returns only top-k. This is the
  path that scales past a single machine's memory.

Both apply the organization filter in SQL, so a chunk belonging to another
tenant is never a candidate in the first place.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.models import Document, DocumentChunk, DocumentStatus
from app.embeddings.base import to_bytes

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass(slots=True)
class ScoredChunk:
    chunk_id: str
    document_id: str
    document_title: str
    content: str
    page_start: int
    page_end: int
    section: str
    score: float
    chunk_index: int = 0

    # Per-signal scores, kept alongside the final `score` so a ranking can be
    # explained after the fact. Each stage fills in its own and leaves the
    # others at None, so "why did this chunk win?" is answerable from the
    # result itself rather than by re-running the pipeline with logging on.
    #
    # `score` always holds whatever the LAST stage produced, because that is
    # what downstream ordering and the evidence label read.
    vector_score: float | None = None
    lexical_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None

    # 1-based positions before fusion, for debugging and evaluation.
    vector_rank: int | None = None
    lexical_rank: int | None = None


class VectorStore(ABC):
    @abstractmethod
    def search(
        self,
        db: Session,
        *,
        organization_id: str,
        query_vector: np.ndarray,
        top_k: int,
        document_ids: list[str] | None = None,
        embedding_model: str = "",
    ) -> list[ScoredChunk]: ...

    @staticmethod
    def encode(vector: np.ndarray) -> bytes:
        return to_bytes(vector)


class SqlVectorStore(VectorStore):
    """Exact cosine search over embeddings held as float32 blobs."""

    name = "sql-blob"

    def search(
        self,
        db: Session,
        *,
        organization_id: str,
        query_vector: np.ndarray,
        top_k: int,
        document_ids: list[str] | None = None,
        embedding_model: str = "",
    ) -> list[ScoredChunk]:
        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.content,
                DocumentChunk.page_start,
                DocumentChunk.page_end,
                DocumentChunk.section,
                DocumentChunk.chunk_index,
                DocumentChunk.embedding,
                Document.title,
                Document.filename,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            # Tenant isolation: enforced here, in SQL, before any scoring.
            .where(DocumentChunk.organization_id == organization_id)
            .where(Document.status == DocumentStatus.READY)
            .where(DocumentChunk.embedding.is_not(None))
        )
        if document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
        if embedding_model:
            # Vectors from a different model are not comparable; skip them
            # rather than returning meaningless similarities.
            stmt = stmt.where(DocumentChunk.embedding_model == embedding_model)

        rows = db.execute(stmt).all()
        if not rows:
            return []

        dimension = int(query_vector.shape[0])
        usable = [r for r in rows if r.embedding and len(r.embedding) == dimension * 4]
        if not usable:
            logger.warning(
                "No chunk embeddings match the active model dimension (%d). "
                "Re-index with: python -m scripts.reindex",
                dimension,
            )
            return []

        matrix = np.frombuffer(b"".join(r.embedding for r in usable), dtype=np.float32).reshape(
            len(usable), dimension
        )
        # Both sides are L2-normalised by the embedder, so a dot product is cosine.
        scores = matrix @ np.asarray(query_vector, dtype=np.float32)

        top_k = min(top_k, len(usable))
        top_indices = np.argpartition(-scores, top_k - 1)[:top_k]
        top_indices = top_indices[np.argsort(-scores[top_indices])]

        return [
            ScoredChunk(
                chunk_id=usable[i].id,
                document_id=usable[i].document_id,
                document_title=usable[i].title or usable[i].filename,
                content=usable[i].content,
                page_start=usable[i].page_start,
                page_end=usable[i].page_end,
                section=usable[i].section,
                chunk_index=usable[i].chunk_index,
                score=float(scores[i]),
                vector_score=float(scores[i]),
            )
            for i in top_indices
        ]


class PgVectorStore(VectorStore):
    """Top-k search executed inside Postgres via pgvector."""

    name = "pgvector"

    def search(
        self,
        db: Session,
        *,
        organization_id: str,
        query_vector: np.ndarray,
        top_k: int,
        document_ids: list[str] | None = None,
        embedding_model: str = "",
    ) -> list[ScoredChunk]:
        literal = "[" + ",".join(f"{v:.8f}" for v in np.asarray(query_vector)) + "]"
        filters = [
            "c.organization_id = :org",
            "d.status = :ready",
            "c.embedding_vec IS NOT NULL",
        ]
        params: dict[str, object] = {
            "org": organization_id,
            "ready": DocumentStatus.READY.value,
            "vec": literal,
            "k": top_k,
        }
        if document_ids:
            filters.append("c.document_id = ANY(:doc_ids)")
            params["doc_ids"] = document_ids
        if embedding_model:
            filters.append("c.embedding_model = :model")
            params["model"] = embedding_model

        sql = text(
            f"""
            SELECT c.id, c.document_id, c.content, c.page_start, c.page_end,
                   c.section, c.chunk_index,
                   COALESCE(NULLIF(d.title, ''), d.filename) AS title,
                   1 - (c.embedding_vec <=> CAST(:vec AS vector)) AS score
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {" AND ".join(filters)}
            ORDER BY c.embedding_vec <=> CAST(:vec AS vector)
            LIMIT :k
            """
        )
        rows = db.execute(sql, params).all()
        return [
            ScoredChunk(
                chunk_id=r.id,
                document_id=r.document_id,
                document_title=r.title,
                content=r.content,
                page_start=r.page_start,
                page_end=r.page_end,
                section=r.section,
                chunk_index=r.chunk_index,
                score=float(r.score),
                vector_score=float(r.score),
            )
            for r in rows
        ]


def pgvector_ready(db: Session) -> bool:
    """True when the extension and the mirrored vector column both exist."""
    try:
        has_extension = db.execute(
            text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
        ).first()
        if not has_extension:
            return False
        has_column = db.execute(
            text(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'document_chunks' AND column_name = 'embedding_vec'"
            )
        ).first()
        return bool(has_column)
    except Exception:
        return False


_store: VectorStore | None = None


def get_vector_store(db: Session | None = None) -> VectorStore:
    """Return the vector store, upgrading to pgvector when it is available."""
    global _store
    if _store is not None:
        return _store
    if settings.is_postgres and db is not None and pgvector_ready(db):
        logger.info("Vector store: pgvector.")
        _store = PgVectorStore()
    else:
        _store = SqlVectorStore()
        logger.info("Vector store: in-process exact cosine over float32 blobs.")
    return _store


def reset_vector_store() -> None:
    global _store
    _store = None
