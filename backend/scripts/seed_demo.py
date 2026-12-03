"""Create the public demo workspace, idempotently.

Hugging Face Spaces restarts on a free tier and its disk does not survive, so
the demo workspace has to be able to rebuild itself on boot. Running this
twice is harmless: an existing demo user is reused, and the content-addressed
store already rejects a second copy of the same bytes.

It talks to the database directly rather than going over HTTP, so it can run
before uvicorn is listening.

Usage:
    python -m scripts.seed_demo
    DEMO_EMAIL=... DEMO_PASSWORD=... python -m scripts.seed_demo
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

from sqlalchemy import select

from app.api.documents import _extension_of
from app.authentication.service import register_user
from app.database.models import Document, DocumentStatus, User
from app.database.session import SessionLocal, init_db
from app.document_processing.extractors import SUPPORTED_EXTENSIONS
from app.jobs.queue import enqueue_document
from app.storage.local import get_storage, hash_bytes

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("seed")

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "evaluation" / "datasets" / "sample_documents"

EMAIL = os.environ.get("DEMO_EMAIL", "demo@northwind.example.com")
PASSWORD = os.environ.get("DEMO_PASSWORD", "demo-password-2026")
FULL_NAME = os.environ.get("DEMO_NAME", "Demo User")
ORG_NAME = os.environ.get("DEMO_ORG", "Northwind Trading")

# Indexing runs on a background worker pool; this bounds the wait so a stuck
# document cannot hang container startup forever.
READY_TIMEOUT_SECONDS = 600


def ensure_samples() -> bool:
    """The corpus is generated, not committed. Build it if it is absent."""
    if SAMPLES.exists() and any(SAMPLES.glob("*")):
        return True
    logger.info("Sample corpus missing; generating it.")
    try:
        from scripts.make_sample_docs import main as make_samples

        make_samples()
    except Exception:
        logger.exception("Could not generate the sample corpus.")
        return False
    return SAMPLES.exists() and any(SAMPLES.glob("*"))


def ensure_user(db) -> User | None:
    existing = db.scalar(select(User).where(User.email == EMAIL.lower()))
    if existing is not None:
        logger.info("Demo user already present (%s).", EMAIL)
        return existing
    try:
        user = register_user(
            db,
            email=EMAIL,
            password=PASSWORD,
            full_name=FULL_NAME,
            organization_name=ORG_NAME,
        )
        logger.info("Created demo workspace %r for %s.", ORG_NAME, EMAIL)
        return user
    except Exception:
        logger.exception("Could not create the demo user.")
        return None


def ingest(db, user: User) -> int:
    """Store and queue every sample file not already in the workspace."""
    storage = get_storage()
    queued = 0

    for path in sorted(SAMPLES.iterdir()):
        if not path.is_file():
            continue
        extension = _extension_of(path.name)
        if extension not in SUPPORTED_EXTENSIONS:
            continue

        data = path.read_bytes()
        if not data:
            continue

        content_hash = hash_bytes(data)
        already = db.scalar(
            select(Document)
            .where(Document.organization_id == user.organization_id)
            .where(Document.content_hash == content_hash)
        )
        if already is not None:
            continue

        storage_key = storage.save(
            organization_id=user.organization_id,
            content_hash=content_hash,
            extension=extension,
            data=data,
        )
        document = Document(
            organization_id=user.organization_id,
            uploaded_by_id=user.id,
            filename=path.name,
            title=path.stem,
            content_type="",
            extension=extension,
            size_bytes=len(data),
            content_hash=content_hash,
            storage_key=storage_key,
            category="sample",
            status=DocumentStatus.PENDING,
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        enqueue_document(db, document)
        queued += 1

    return queued


def wait_until_indexed(db, organization_id: str) -> None:
    """Block until nothing is pending, so the demo is answerable on first visit."""
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        db.expire_all()
        pending = db.scalar(
            select(Document)
            .where(Document.organization_id == organization_id)
            .where(Document.status.in_((DocumentStatus.PENDING, DocumentStatus.PROCESSING)))
        )
        if pending is None:
            return
        time.sleep(2)
    logger.warning("Timed out waiting for indexing; serving anyway.")


def main() -> int:
    init_db()

    if not ensure_samples():
        logger.error("No sample documents to seed.")
        return 1

    with SessionLocal() as db:
        user = ensure_user(db)
        if user is None:
            return 1

        queued = ingest(db, user)
        logger.info("Queued %d document(s) for indexing.", queued)
        if queued:
            wait_until_indexed(db, user.organization_id)

        ready = db.scalar(
            select(Document)
            .where(Document.organization_id == user.organization_id)
            .where(Document.status == DocumentStatus.READY)
        )
        total = len(
            db.scalars(
                select(Document).where(Document.organization_id == user.organization_id)
            ).all()
        )
        logger.info("Demo workspace holds %d document(s); indexed=%s.", total, ready is not None)

    return 0


if __name__ == "__main__":
    sys.exit(main())
