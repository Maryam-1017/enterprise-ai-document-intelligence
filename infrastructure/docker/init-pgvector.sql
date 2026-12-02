-- Enables pgvector and adds the native vector column the PgVectorStore uses.
--
-- The portable float32 blob in document_chunks.embedding stays the source of
-- truth; embedding_vec mirrors it so Postgres can do top-k in the database.
-- Running without this file is fine: the app falls back to exact in-process
-- cosine search over the blob column.

CREATE EXTENSION IF NOT EXISTS vector;

-- The application creates document_chunks on first boot, so adding the column
-- and index is handled by backend/scripts/enable_pgvector.py once tables exist.
