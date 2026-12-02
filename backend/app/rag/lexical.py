"""BM25 lexical search.

Vector search fails in a specific, predictable way: it matches meaning but
blurs exact tokens. Ask for invoice "INV-2024-0871", a person called "Voss", or
a clause numbered "3.2" and a bi-encoder happily returns semantically similar
text that contains none of them. BM25 is the complement - it only scores exact
term overlap, weighted so that rare terms dominate.

Implementation notes:

* The index is built in process from the organization's chunks and cached, the
  same shape as the exact vector search in vector_store.py. It is exact rather
  than approximate, portable across SQLite and Postgres, and needs no
  extension. Its limit is the same: memory, and a rebuild when the corpus
  changes. SQLite FTS5 / Postgres tsvector is the path past that, noted in
  docs/architecture.md.

* Lexical search deliberately does NOT filter on `embedding_model`. Chunks
  embedded by a superseded model are invisible to vector search until a
  re-index, but they remain findable lexically. That makes hybrid retrieval
  degrade far more gracefully across a model change than vector alone.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.models import Document, DocumentChunk, DocumentStatus
from app.rag.vector_store import ScoredChunk

logger = logging.getLogger(__name__)

# Okapi BM25 defaults. k1 controls term-frequency saturation, b the strength of
# length normalisation. 1.2/0.75 are the standard values and are a sane default
# across prose corpora; both are exposed for tuning.
BM25_K1 = 1.2
BM25_B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-/\.,]*", re.IGNORECASE)

# BM25's IDF already drives these to near-zero weight, so removing them is an
# efficiency measure rather than a correctness one.
_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does for from had has have he her
    his how i if in into is it its may me must of on or our shall she should so than that the
    their them then there these they this to was we were what when where which who why will
    with would you your
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, keeping internal - / . intact.

    Keeping those characters matters for exactly the queries BM25 exists to
    serve: "INV-2024-0871", "3.2", "sla/uptime" and "18,500" stay single
    tokens instead of being shredded into meaningless fragments. Splitting
    "18,500" into "18" and "500" would trade one rare, highly discriminative
    term for two common ones - which on a corpus of contracts is exactly the
    signal that tells two near-identical agreements apart.
    """
    tokens = []
    for raw in _TOKEN_RE.findall(text.lower()):
        token = raw.strip("-/.,")
        if token and token not in _STOPWORDS and len(token) > 1:
            tokens.append(token)
    return tokens


@dataclass(slots=True)
class _Posting:
    chunk_position: int
    term_frequency: int


@dataclass(slots=True)
class Bm25Index:
    """An in-memory BM25 index over one organization's chunks."""

    chunk_ids: list[str] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    postings: dict[str, list[_Posting]] = field(default_factory=dict)
    average_length: float = 0.0
    fingerprint: tuple[int, str] = (0, "")

    @property
    def size(self) -> int:
        return len(self.chunk_ids)

    @classmethod
    def build(cls, rows: list[tuple[str, str]], fingerprint: tuple[int, str]) -> Bm25Index:
        index = cls(fingerprint=fingerprint)
        total_length = 0
        for position, (chunk_id, content) in enumerate(rows):
            tokens = tokenize(content)
            index.chunk_ids.append(chunk_id)
            index.lengths.append(len(tokens))
            total_length += len(tokens)
            for term, count in Counter(tokens).items():
                index.postings.setdefault(term, []).append(_Posting(position, count))
        index.average_length = total_length / len(rows) if rows else 0.0
        return index

    def search(self, query: str, *, k1: float = BM25_K1, b: float = BM25_B) -> dict[str, float]:
        """Return {chunk_id: score} for chunks sharing at least one query term."""
        terms = tokenize(query)
        if not terms or not self.size:
            return {}

        corpus_size = self.size
        scores: dict[int, float] = {}

        # Query-side term frequency: a term repeated in the question is not
        # worth more, so each distinct term contributes once.
        for term in set(terms):
            postings = self.postings.get(term)
            if not postings:
                continue
            document_frequency = len(postings)
            # Lucene's IDF variant: always positive, so a term appearing in
            # every document contributes ~0 rather than a negative score.
            idf = math.log(
                1 + (corpus_size - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            for posting in postings:
                length = self.lengths[posting.chunk_position] or 1
                tf = posting.term_frequency
                denominator = tf + k1 * (1 - b + b * length / (self.average_length or 1))
                scores[posting.chunk_position] = scores.get(posting.chunk_position, 0.0) + idf * (
                    tf * (k1 + 1)
                ) / denominator

        return {self.chunk_ids[position]: score for position, score in scores.items()}


class LexicalStore:
    """Builds, caches and queries a per-organization BM25 index."""

    name = "bm25-inprocess"

    def __init__(self) -> None:
        self._indexes: dict[str, Bm25Index] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _fingerprint(db: Session, organization_id: str) -> tuple[int, str]:
        """Cheap corpus-change detector: (chunk count, latest chunk timestamp).

        Reprocessing a document deletes and reinserts its chunks, so either the
        count or the newest timestamp moves. One small aggregate per search is
        a fair price for never serving a stale index.
        """
        row = db.execute(
            select(func.count(DocumentChunk.id), func.max(DocumentChunk.created_at)).where(
                DocumentChunk.organization_id == organization_id
            )
        ).one()
        return int(row[0] or 0), str(row[1] or "")

    def _index_for(self, db: Session, organization_id: str) -> Bm25Index:
        fingerprint = self._fingerprint(db, organization_id)

        cached = self._indexes.get(organization_id)
        if cached is not None and cached.fingerprint == fingerprint:
            return cached

        with self._lock:
            cached = self._indexes.get(organization_id)
            if cached is not None and cached.fingerprint == fingerprint:
                return cached

            rows = db.execute(
                select(DocumentChunk.id, DocumentChunk.content)
                .join(Document, Document.id == DocumentChunk.document_id)
                .where(DocumentChunk.organization_id == organization_id)
                .where(Document.status == DocumentStatus.READY)
            ).all()

            index = Bm25Index.build([(r.id, r.content) for r in rows], fingerprint)
            self._indexes[organization_id] = index
            logger.info(
                "Built BM25 index for organization %s: %d chunks, %d terms.",
                organization_id,
                index.size,
                len(index.postings),
            )
            return index

    def search(
        self,
        db: Session,
        *,
        organization_id: str,
        query: str,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[ScoredChunk]:
        index = self._index_for(db, organization_id)
        raw_scores = index.search(query)
        if not raw_scores:
            return []

        # Hydrate only the winners. Ordering by score first keeps this to one
        # bounded query no matter how large the corpus is.
        ranked = sorted(raw_scores.items(), key=lambda item: -item[1])
        candidate_ids = [chunk_id for chunk_id, _ in ranked[: top_k * 4]]

        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.content,
                DocumentChunk.page_start,
                DocumentChunk.page_end,
                DocumentChunk.section,
                DocumentChunk.chunk_index,
                Document.title,
                Document.filename,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            # Tenant isolation, applied in SQL exactly as in the vector store.
            .where(DocumentChunk.organization_id == organization_id)
            .where(Document.status == DocumentStatus.READY)
            .where(DocumentChunk.id.in_(candidate_ids))
        )
        if document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))

        rows = {r.id: r for r in db.execute(stmt).all()}

        results: list[ScoredChunk] = []
        for chunk_id, score in ranked:
            row = rows.get(chunk_id)
            if row is None:
                continue
            results.append(
                ScoredChunk(
                    chunk_id=row.id,
                    document_id=row.document_id,
                    document_title=row.title or row.filename,
                    content=row.content,
                    page_start=row.page_start,
                    page_end=row.page_end,
                    section=row.section,
                    chunk_index=row.chunk_index,
                    score=float(score),
                    lexical_score=float(score),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def invalidate(self, organization_id: str | None = None) -> None:
        with self._lock:
            if organization_id:
                self._indexes.pop(organization_id, None)
            else:
                self._indexes.clear()


_store: LexicalStore | None = None


def get_lexical_store() -> LexicalStore:
    global _store
    if _store is None:
        _store = LexicalStore()
    return _store


def reset_lexical_store() -> None:
    global _store
    _store = None
