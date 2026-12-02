"""Document management endpoints.

Every query here is filtered by the caller's organization. There is no
"get by id" that skips that filter, which is why a wrong id returns 404 rather
than another tenant's document.
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import func, select

from app.api.deps import CurrentUser, DbSession, RequireMember
from app.api.schemas import (
    DocumentListResponse,
    DocumentOut,
    DocumentUpdateRequest,
    UploadResponse,
    UploadResult,
)
from app.authentication.service import record_audit
from app.config import get_settings
from app.database.models import Document, DocumentStatus, ProcessingJob
from app.document_processing.extractors import SUPPORTED_EXTENSIONS
from app.jobs.queue import enqueue_document
from app.storage.local import get_storage, hash_bytes

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_FILES_PER_REQUEST = 25


def _to_out(document: Document) -> DocumentOut:
    return DocumentOut(
        id=document.id,
        filename=document.filename,
        title=document.title or document.filename,
        extension=document.extension,
        content_type=document.content_type,
        size_bytes=document.size_bytes,
        category=document.category,
        tags=document.tag_list,
        status=document.status.value,
        error_message=document.error_message,
        page_count=document.page_count,
        chunk_count=document.chunk_count,
        character_count=document.character_count,
        used_ocr=document.used_ocr,
        created_at=document.created_at,
        processed_at=document.processed_at,
    )


def _extension_of(filename: str) -> str:
    _, _, tail = filename.rpartition(".")
    return f".{tail.lower()}" if tail and tail != filename else ""


def _load_owned(db, user, document_id: str) -> Document:
    document = db.scalar(
        select(Document)
        .where(Document.id == document_id)
        .where(Document.organization_id == user.organization_id)
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload(
    user: RequireMember,
    db: DbSession,
    files: Annotated[list[UploadFile], File(description="One or more documents")],
    category: Annotated[str, Query(max_length=120)] = "",
) -> UploadResponse:
    """Accept documents and queue them for processing.

    Returns 202: the files are stored and queued, not yet searchable. Poll the
    document's `status` (or GET /documents/{id}/status) until it reads `ready`.

    Per-file outcomes are reported individually - one bad file in a batch of
    twenty does not fail the other nineteen.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=f"At most {MAX_FILES_PER_REQUEST} files per request.",
        )

    storage = get_storage()
    results: list[UploadResult] = []
    accepted = duplicates = rejected = 0

    for upload_file in files:
        filename = (upload_file.filename or "untitled").strip()
        extension = _extension_of(filename)

        if extension not in SUPPORTED_EXTENSIONS:
            rejected += 1
            results.append(
                UploadResult(
                    filename=filename,
                    status="rejected",
                    detail=(
                        f"Unsupported file type '{extension or 'unknown'}'. "
                        f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
                    ),
                )
            )
            continue

        data = await upload_file.read()
        if not data:
            rejected += 1
            results.append(
                UploadResult(filename=filename, status="rejected", detail="File is empty.")
            )
            continue
        if len(data) > settings.max_upload_bytes:
            rejected += 1
            results.append(
                UploadResult(
                    filename=filename,
                    status="rejected",
                    detail=f"File exceeds the {settings.max_upload_mb} MB limit.",
                )
            )
            continue

        content_hash = hash_bytes(data)
        existing = db.scalar(
            select(Document)
            .where(Document.organization_id == user.organization_id)
            .where(Document.content_hash == content_hash)
        )
        if existing is not None:
            duplicates += 1
            results.append(
                UploadResult(
                    filename=filename,
                    status="duplicate",
                    document_id=existing.id,
                    detail=f"Identical content already uploaded as '{existing.filename}'.",
                )
            )
            continue

        try:
            storage_key = storage.save(
                organization_id=user.organization_id,
                content_hash=content_hash,
                extension=extension,
                data=data,
            )
        except Exception as exc:
            logger.exception("Storage write failed for %s", filename)
            rejected += 1
            results.append(
                UploadResult(filename=filename, status="rejected", detail=f"Could not store file: {exc}")
            )
            continue

        document = Document(
            organization_id=user.organization_id,
            uploaded_by_id=user.id,
            filename=filename,
            title=filename.rsplit(".", 1)[0],
            content_type=upload_file.content_type or "",
            extension=extension,
            size_bytes=len(data),
            content_hash=content_hash,
            storage_key=storage_key,
            category=category.strip(),
            status=DocumentStatus.PENDING,
        )
        db.add(document)
        record_audit(
            db,
            organization_id=user.organization_id,
            user_id=user.id,
            action="document.upload",
            resource_type="document",
            resource_id=document.id,
            detail=filename,
        )
        db.commit()
        db.refresh(document)

        enqueue_document(db, document)
        accepted += 1
        results.append(
            UploadResult(
                filename=filename,
                status="accepted",
                document_id=document.id,
                detail="Queued for processing.",
            )
        )

    return UploadResponse(
        accepted=accepted, duplicates=duplicates, rejected=rejected, results=results
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    user: CurrentUser,
    db: DbSession,
    status_filter: Annotated[
        Literal["pending", "processing", "ready", "failed", "archived"] | None,
        Query(alias="status"),
    ] = None,
    search: Annotated[str, Query(max_length=200)] = "",
    category: Annotated[str, Query(max_length=120)] = "",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    conditions = [Document.organization_id == user.organization_id]
    if status_filter:
        conditions.append(Document.status == DocumentStatus(status_filter))
    if category:
        conditions.append(Document.category == category)
    if search:
        pattern = f"%{search.lower()}%"
        conditions.append(
            func.lower(Document.filename).like(pattern) | func.lower(Document.title).like(pattern)
        )

    total = db.scalar(select(func.count(Document.id)).where(*conditions)) or 0
    rows = db.scalars(
        select(Document)
        .where(*conditions)
        .order_by(Document.created_at.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return DocumentListResponse(
        items=[_to_out(d) for d in rows], total=total, limit=limit, offset=offset
    )


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, user: CurrentUser, db: DbSession) -> DocumentOut:
    return _to_out(_load_owned(db, user, document_id))


@router.get("/{document_id}/status")
def get_status(document_id: str, user: CurrentUser, db: DbSession) -> dict:
    """Lightweight polling endpoint for the upload progress UI."""
    document = _load_owned(db, user, document_id)
    job = db.scalar(
        select(ProcessingJob)
        .where(ProcessingJob.document_id == document.id)
        .order_by(ProcessingJob.created_at.desc())
        .limit(1)
    )
    return {
        "document_id": document.id,
        "status": document.status.value,
        "stage": job.stage if job else "",
        "attempts": job.attempts if job else 0,
        "chunk_count": document.chunk_count,
        "page_count": document.page_count,
        "used_ocr": document.used_ocr,
        "error_message": document.error_message,
        "duration_ms": job.duration_ms if job else 0,
    }


@router.get("/{document_id}/file")
def download_document(document_id: str, user: CurrentUser, db: DbSession) -> FileResponse:
    """Serve the original file so a citation can be opened and checked."""
    document = _load_owned(db, user, document_id)
    try:
        path = get_storage().path_for(document.storage_key)
    except Exception as exc:
        raise HTTPException(status_code=410, detail=f"Stored file unavailable: {exc}") from exc
    return FileResponse(
        path,
        filename=document.filename,
        media_type=document.content_type or "application/octet-stream",
    )


@router.patch("/{document_id}", response_model=DocumentOut)
def update_document(
    document_id: str, payload: DocumentUpdateRequest, user: RequireMember, db: DbSession
) -> DocumentOut:
    document = _load_owned(db, user, document_id)
    if payload.title is not None:
        document.title = payload.title.strip()
    if payload.category is not None:
        document.category = payload.category.strip()
    if payload.tags is not None:
        document.tags = ",".join(t.strip() for t in payload.tags if t.strip())
    db.commit()
    db.refresh(document)
    return _to_out(document)


@router.post("/{document_id}/reprocess", response_model=DocumentOut, status_code=202)
def reprocess(document_id: str, user: RequireMember, db: DbSession) -> DocumentOut:
    """Re-run the pipeline — after a transient failure, or an OCR install."""
    document = _load_owned(db, user, document_id)
    if document.status == DocumentStatus.PROCESSING:
        raise HTTPException(status_code=409, detail="This document is already processing.")
    document.status = DocumentStatus.PENDING
    document.error_message = ""
    db.commit()
    enqueue_document(db, document)
    db.refresh(document)
    return _to_out(document)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
def delete_document(document_id: str, user: RequireMember, db: DbSession) -> None:
    """Delete a document, its chunks (via cascade) and its stored file."""
    document = _load_owned(db, user, document_id)
    storage_key = document.storage_key
    content_hash = document.content_hash
    filename = document.filename

    db.delete(document)
    record_audit(
        db,
        organization_id=user.organization_id,
        user_id=user.id,
        action="document.delete",
        resource_type="document",
        resource_id=document_id,
        detail=filename,
    )
    db.commit()

    # Storage keys are namespaced per organization, so only rows in THIS
    # organization can share the blob. Scoping the check to the tenant avoids
    # another organization's identical upload pinning this file forever.
    still_referenced = db.scalar(
        select(func.count(Document.id))
        .where(Document.organization_id == user.organization_id)
        .where(Document.content_hash == content_hash)
    )
    if not still_referenced:
        get_storage().delete(storage_key)
