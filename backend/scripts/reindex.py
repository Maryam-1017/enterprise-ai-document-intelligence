"""Re-run the ingestion pipeline over stored documents.

Needed whenever the embedding model changes: vectors from different models are
not comparable, and the retriever filters chunks by embedding_model, so a model
switch silently reduces recall to zero until everything is re-indexed.

Usage:
    python -m scripts.reindex                 # every organization
    python -m scripts.reindex --org <org_id>  # one organization
    python -m scripts.reindex --stale         # only chunks from another model
"""

from __future__ import annotations

import argparse

from sqlalchemy import distinct, select

from app.database.models import Document, DocumentChunk, DocumentStatus
from app.database.session import init_db, session_scope
from app.document_processing.pipeline import ProcessingError, process_document
from app.embeddings.registry import get_embedder


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--org", help="Limit to one organization id.")
    parser.add_argument(
        "--stale",
        action="store_true",
        help="Only documents whose chunks were embedded by a different model.",
    )
    args = parser.parse_args()

    init_db()
    embedder = get_embedder()
    print(f"Active embedding model: {embedder.model_id} (dim={embedder.dimension})")

    with session_scope() as db:
        stmt = select(Document.id, Document.filename, Document.organization_id).where(
            Document.status.in_([DocumentStatus.READY, DocumentStatus.FAILED])
        )
        if args.org:
            stmt = stmt.where(Document.organization_id == args.org)

        if args.stale:
            stale_ids = select(distinct(DocumentChunk.document_id)).where(
                DocumentChunk.embedding_model != embedder.model_id
            )
            stmt = stmt.where(Document.id.in_(stale_ids))

        documents = db.execute(stmt).all()

    if not documents:
        print("Nothing to re-index.")
        return 0

    print(f"Re-indexing {len(documents)} document(s)...")
    succeeded = failed = 0
    for document_id, filename, _ in documents:
        try:
            with session_scope() as db:
                result = process_document(db, document_id)
            print(f"  ok    {filename} ({result.chunk_count} chunks)")
            succeeded += 1
        except ProcessingError as exc:
            print(f"  FAIL  {filename}: {exc}")
            failed += 1

    print(f"\nDone: {succeeded} re-indexed, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
