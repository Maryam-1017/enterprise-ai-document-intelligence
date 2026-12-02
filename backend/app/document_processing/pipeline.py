"""The ingestion pipeline: file on disk -> searchable, citable chunks.

Stages: extract -> clean -> chunk -> embed -> persist. Each stage is recorded on
the ProcessingJob row, so a failure says which stage failed rather than just
"processing failed".

Re-running the pipeline on a document is safe: existing chunks for that document
are deleted first, so a retry or a re-index never produces duplicates.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.database.models import (
    Document,
    DocumentChunk,
    DocumentStatus,
    JobStatus,
    ProcessingJob,
    utcnow,
)
from app.document_processing.chunking import chunk_pages
from app.document_processing.extractors import ExtractionError, extract
from app.embeddings.base import to_bytes
from app.embeddings.registry import get_embedder
from app.storage.local import get_storage

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 64


class ProcessingError(Exception):
    def __init__(self, message: str, *, stage: str) -> None:
        super().__init__(message)
        self.message = message
        self.stage = stage


def _set_stage(db: Session, job: ProcessingJob | None, stage: str) -> None:
    if job is None:
        return
    job.stage = stage
    db.flush()


def process_document(db: Session, document_id: str, *, job_id: str | None = None) -> Document:
    """Run the full pipeline for one document. Commits its own progress."""
    document = db.get(Document, document_id)
    if document is None:
        raise ProcessingError(f"Document {document_id} no longer exists.", stage="load")

    job = db.get(ProcessingJob, job_id) if job_id else None
    started = time.perf_counter()

    if job is not None:
        job.status = JobStatus.RUNNING
        job.started_at = utcnow()
        job.attempts += 1
    document.status = DocumentStatus.PROCESSING
    document.error_message = ""
    db.commit()

    try:
        # ---------------------------------------------------------- extract
        _set_stage(db, job, "extract")
        storage = get_storage()
        try:
            path: Path = storage.path_for(document.storage_key)
        except Exception as exc:
            raise ProcessingError(str(exc), stage="extract") from exc

        try:
            extraction = extract(path, extension=document.extension)
        except ExtractionError as exc:
            raise ProcessingError(str(exc), stage="extract") from exc

        if not extraction.text.strip():
            raise ProcessingError(
                "No readable text found. If this is a scanned document, enable OCR "
                "(install pytesseract and the Tesseract binary).",
                stage="extract",
            )

        # ------------------------------------------------------------ chunk
        _set_stage(db, job, "chunk")
        chunks = chunk_pages(extraction.pages)
        if not chunks:
            raise ProcessingError("Document produced no usable chunks.", stage="chunk")

        # ------------------------------------------------------------ embed
        _set_stage(db, job, "embed")
        embedder = get_embedder()
        vectors = []
        contents = [c.content for c in chunks]
        for start in range(0, len(contents), EMBED_BATCH_SIZE):
            batch = contents[start : start + EMBED_BATCH_SIZE]
            vectors.extend(embedder.embed_documents(batch))

        # ---------------------------------------------------------- persist
        _set_stage(db, job, "persist")
        # Idempotency: clear any chunks from a previous attempt.
        db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
        db.flush()

        for chunk, vector in zip(chunks, vectors):
            db.add(
                DocumentChunk(
                    organization_id=document.organization_id,
                    document_id=document.id,
                    chunk_index=chunk.index,
                    content=chunk.content,
                    token_estimate=chunk.token_estimate,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section=chunk.section,
                    embedding=to_bytes(vector),
                    embedding_model=embedder.model_id,
                    embedding_dim=embedder.dimension,
                )
            )

        document.status = DocumentStatus.READY
        document.page_count = extraction.page_count
        document.chunk_count = len(chunks)
        document.character_count = extraction.character_count
        document.used_ocr = extraction.used_ocr
        document.processed_at = utcnow()
        document.error_message = ""

        if job is not None:
            job.status = JobStatus.SUCCEEDED
            job.stage = "done"
            job.finished_at = utcnow()
            job.duration_ms = int((time.perf_counter() - started) * 1000)

        db.commit()
        logger.info(
            "Indexed %s: %d pages, %d chunks, model=%s%s",
            document.filename,
            extraction.page_count,
            len(chunks),
            embedder.model_id,
            " (OCR used)" if extraction.used_ocr else "",
        )
        return document

    except ProcessingError as exc:
        db.rollback()
        _fail(db, document_id, job_id, exc.message, exc.stage, started)
        raise
    except Exception as exc:
        db.rollback()
        logger.exception("Unexpected failure processing %s", document_id)
        _fail(db, document_id, job_id, str(exc), "unknown", started)
        raise ProcessingError(str(exc), stage="unknown") from exc


def _fail(
    db: Session,
    document_id: str,
    job_id: str | None,
    message: str,
    stage: str,
    started: float,
) -> None:
    """Record the failure on its own transaction, after a rollback."""
    try:
        document = db.get(Document, document_id)
        if document is not None:
            document.status = DocumentStatus.FAILED
            document.error_message = message[:2000]
        if job_id:
            job = db.get(ProcessingJob, job_id)
            if job is not None:
                job.status = JobStatus.FAILED
                job.stage = stage
                job.error_message = message[:2000]
                job.finished_at = utcnow()
                job.duration_ms = int((time.perf_counter() - started) * 1000)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Could not record processing failure for %s", document_id)


def reindex_organization(db: Session, organization_id: str) -> int:
    """Re-run the pipeline for every document in an organization.

    Needed after an embedding model change, since vectors from different models
    are not comparable.
    """
    ids = list(
        db.scalars(
            select(Document.id)
            .where(Document.organization_id == organization_id)
            .where(Document.status.in_([DocumentStatus.READY, DocumentStatus.FAILED]))
        )
    )
    processed = 0
    for document_id in ids:
        try:
            process_document(db, document_id)
            processed += 1
        except ProcessingError as exc:
            logger.error("Re-index failed for %s: %s", document_id, exc)
    return processed
