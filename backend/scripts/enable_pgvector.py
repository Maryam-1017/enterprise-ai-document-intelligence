"""Enable the pgvector search backend on an existing Postgres database.

Adds the native vector column that PgVectorStore queries, backfills it from the
portable float32 blobs already stored, and builds an HNSW index.

The blob column stays the source of truth. embedding_vec is a mirror, so this
is reversible: drop the column and the app falls back to exact in-process
cosine search with no data loss.

Usage (DATABASE_URL must point at Postgres):
    python -m scripts.enable_pgvector
"""

from __future__ import annotations

import sys

import numpy as np
from sqlalchemy import text

from app.config import get_settings
from app.database.session import engine
from app.embeddings.registry import get_embedder

BATCH = 500


def main() -> int:
    settings = get_settings()
    if not settings.is_postgres:
        print(f"DATABASE_URL is not Postgres ({settings.resolved_database_url}).", file=sys.stderr)
        print("pgvector only applies to a Postgres deployment.", file=sys.stderr)
        return 1

    dimension = get_embedder().dimension
    print(f"Embedding dimension: {dimension}")

    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        print("Extension 'vector' is present.")

        connection.execute(
            text(f"ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS embedding_vec vector({dimension})")
        )
        print(f"Column embedding_vec vector({dimension}) is present.")

    # ---------------------------------------------------------- backfill
    total = 0
    while True:
        with engine.begin() as connection:
            rows = connection.execute(
                text(
                    "SELECT id, embedding FROM document_chunks "
                    "WHERE embedding IS NOT NULL AND embedding_vec IS NULL LIMIT :n"
                ),
                {"n": BATCH},
            ).all()
            if not rows:
                break
            for row in rows:
                vector = np.frombuffer(row.embedding, dtype=np.float32)
                if vector.size != dimension:
                    # Embedded by a different model; re-index instead.
                    continue
                literal = "[" + ",".join(f"{v:.8f}" for v in vector) + "]"
                connection.execute(
                    text(
                        "UPDATE document_chunks SET embedding_vec = CAST(:v AS vector) "
                        "WHERE id = :id"
                    ),
                    {"v": literal, "id": row.id},
                )
            total += len(rows)
            print(f"  backfilled {total} chunks...", end="\r")

    print(f"\nBackfilled {total} chunk(s).")

    # ------------------------------------------------------------- index
    with engine.begin() as connection:
        # HNSW with cosine distance, matching the <=> operator the store uses.
        connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw "
                "ON document_chunks USING hnsw (embedding_vec vector_cosine_ops)"
            )
        )
    print("HNSW index ready. Restart the API to pick up the pgvector backend.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
