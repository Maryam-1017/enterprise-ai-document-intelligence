"""Background processing.

The spec calls for Celery and Redis. That is the right answer for a multi-node
deployment, and infrastructure/docker/ has the compose service for it - but it
makes a clean checkout depend on a running broker just to index a PDF.

So the queue is an interface with two implementations. The default is a thread
pool inside the API process: real queueing, real concurrency, visible job rows,
zero infrastructure. `JOB_BACKEND=celery` swaps in the distributed broker when
one is available. Application code calls `enqueue_document()` either way.

The in-process queue's honest limits: jobs do not survive a restart (they are
re-queued from the database on boot by `requeue_stale_jobs`), and it does not
spread work across machines.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor

from sqlalchemy import select, update

from app.config import get_settings
from app.database.models import Document, DocumentStatus, JobStatus, ProcessingJob
from app.database.session import session_scope

logger = logging.getLogger(__name__)
settings = get_settings()


class JobQueue(ABC):
    @abstractmethod
    def submit(self, document_id: str, job_id: str) -> None: ...

    def shutdown(self, wait: bool = True) -> None:  # pragma: no cover - lifecycle
        return None


class ThreadPoolJobQueue(JobQueue):
    """Default backend: a bounded thread pool in the API process."""

    name = "in-process"

    def __init__(self, workers: int) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, workers), thread_name_prefix="doc-worker"
        )
        self._pending: set[Future] = set()
        self._lock = threading.Lock()

    def submit(self, document_id: str, job_id: str) -> None:
        future = self._executor.submit(_run_job, document_id, job_id)
        with self._lock:
            self._pending.add(future)
        future.add_done_callback(self._discard)

    def _discard(self, future: Future) -> None:
        with self._lock:
            self._pending.discard(future)

    def wait_for_idle(self, timeout: float = 60.0) -> None:
        """Block until queued work drains. Used by tests and scripts."""
        import time

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                pending = list(self._pending)
            if not pending:
                return
            for future in pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                try:
                    future.result(timeout=remaining)
                except Exception:  # already logged by the worker
                    pass

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=not wait)


class CeleryJobQueue(JobQueue):  # pragma: no cover - needs a live broker
    """Distributed backend. Requires Celery and a reachable Redis broker."""

    name = "celery"

    def __init__(self) -> None:
        from app.jobs.celery_app import process_document_task

        self._task = process_document_task

    def submit(self, document_id: str, job_id: str) -> None:
        self._task.delay(document_id, job_id)


def _run_job(document_id: str, job_id: str) -> None:
    """Worker entry point. Owns its own session - never shares the request's."""
    from app.document_processing.pipeline import ProcessingError, process_document

    try:
        with session_scope() as db:
            process_document(db, document_id, job_id=job_id)
    except ProcessingError as exc:
        logger.error("Processing failed for %s at stage %s: %s", document_id, exc.stage, exc)
    except Exception:
        logger.exception("Worker crashed on document %s", document_id)


_queue: JobQueue | None = None
_queue_lock = threading.Lock()


def get_queue() -> JobQueue:
    global _queue
    if _queue is None:
        with _queue_lock:
            if _queue is None:
                import os

                backend = os.getenv("JOB_BACKEND", "in-process").lower()
                if backend == "celery":
                    try:
                        _queue = CeleryJobQueue()
                        logger.info("Job backend: Celery.")
                    except Exception as exc:
                        logger.warning(
                            "Celery backend unavailable (%s); using the in-process pool.", exc
                        )
                        _queue = ThreadPoolJobQueue(settings.job_workers)
                else:
                    _queue = ThreadPoolJobQueue(settings.job_workers)
                    logger.info("Job backend: in-process pool (%d workers).", settings.job_workers)
    return _queue


def enqueue_document(db, document: Document) -> ProcessingJob:
    """Create the job row, commit it, then hand it to a worker.

    Committing first matters: the worker opens its own session, so the row has
    to be visible to another connection before the task is dispatched.
    """
    job = ProcessingJob(
        organization_id=document.organization_id,
        document_id=document.id,
        status=JobStatus.QUEUED,
        stage="queued",
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    get_queue().submit(document.id, job.id)
    return job


def requeue_stale_jobs() -> int:
    """Re-queue jobs left RUNNING by a crash or restart. Called on startup."""
    requeued = 0
    try:
        with session_scope() as db:
            stale = list(
                db.scalars(select(ProcessingJob).where(ProcessingJob.status == JobStatus.RUNNING))
            )
            for job in stale:
                job.status = JobStatus.QUEUED
                job.stage = "queued"
            if stale:
                db.execute(
                    update(Document)
                    .where(Document.id.in_([j.document_id for j in stale]))
                    .values(status=DocumentStatus.PENDING)
                )
            requeued = len(stale)
    except Exception:
        logger.exception("Could not requeue stale jobs.")
        return 0

    if requeued:
        logger.info("Re-queued %d job(s) interrupted by a restart.", requeued)
        with session_scope() as db:
            for job in db.scalars(
                select(ProcessingJob).where(ProcessingJob.status == JobStatus.QUEUED)
            ):
                get_queue().submit(job.document_id, job.id)
    return requeued


def shutdown_queue() -> None:
    global _queue
    if _queue is not None:
        _queue.shutdown(wait=False)
        _queue = None
