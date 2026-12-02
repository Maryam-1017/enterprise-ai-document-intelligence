"""Celery application for the distributed job backend.

Optional. The default in-process pool (app/jobs/queue.py) needs none of this;
Celery matters when workers run on separate machines from the API, or when
jobs must survive an API restart.

Run a worker with:
    JOB_BACKEND=celery celery -A app.jobs.celery_app worker --loglevel=info

Importing this module without celery installed raises ImportError, which
get_queue() catches and falls back from.
"""

from __future__ import annotations

import logging
import os

from celery import Celery

logger = logging.getLogger(__name__)

BROKER_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery("docintel", broker=BROKER_URL, backend=BROKER_URL)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    # Document processing is long and non-idempotent at the storage layer;
    # acking late means a worker crash re-runs the job rather than losing it.
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_track_started=True,
    # A very large scanned PDF can legitimately take minutes.
    task_soft_time_limit=900,
    task_time_limit=1200,
)


@celery_app.task(name="documents.process", bind=True, max_retries=2)
def process_document_task(self, document_id: str, job_id: str) -> dict:
    """Run the ingestion pipeline for one document."""
    from app.database.session import session_scope
    from app.document_processing.pipeline import ProcessingError, process_document

    try:
        with session_scope() as db:
            document = process_document(db, document_id, job_id=job_id)
            return {
                "document_id": document.id,
                "status": document.status.value,
                "chunks": document.chunk_count,
            }
    except ProcessingError as exc:
        # The pipeline already recorded the failure on the document and job
        # rows, so a retry here is only worth it for transient stages.
        logger.error("Processing failed for %s at %s: %s", document_id, exc.stage, exc)
        if exc.stage in {"embed", "persist"}:
            raise self.retry(exc=exc, countdown=30) from exc
        return {"document_id": document_id, "status": "failed", "stage": exc.stage}
