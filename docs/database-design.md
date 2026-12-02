# Database design

Nine tables. SQLite by default, PostgreSQL in deployment, with identical ORM
models — no dialect-specific columns in the application schema.

## Diagram

```
organizations ──┬── users ──────────── conversations ─── messages ─── citations
                │                                                         │
                ├── documents ──── document_chunks                        │
                │       │                                                 │
                │       └─────────────────────────────────────────────────┘
                │                     (citations.document_id)
                ├── processing_jobs
                └── audit_logs
```

## Tenancy

`organization_id` is denormalised onto `documents`, `document_chunks`,
`conversations`, `processing_jobs` and `audit_logs`, even where it could be
reached through a join.

That is deliberate. The hottest query in the system is the vector search, and
it must filter by tenant. Carrying the column means the filter is a direct
index hit rather than a join, and — more importantly — it makes the filter
impossible to forget. A query that omits it returns another tenant's data; a
query against a column that is right there does not.

## Tables

### `organizations`
One row per tenant. `slug` is unique and derived from the name, de-duplicated
with a numeric suffix.

### `users`
`email` is unique and stored lowercased; all lookups normalise first.
`password_hash` holds the full self-describing PBKDF2 string. Roles are
`owner > admin > member > viewer`, ranked in `app/api/deps.py`.

Enums are stored as `VARCHAR` with `native_enum=False`. Native Postgres enums
require a migration to add a value; a string column does not.

### `documents`
Metadata and processing state. The file itself lives in object storage under
`storage_key`.

- `UNIQUE (organization_id, content_hash)` — the same bytes twice in one
  organization is a duplicate; the same file in another organization is a
  separate document.
- `INDEX (organization_id, status)` — serves the document list, which always
  filters by tenant and usually by status.
- `page_count`, `chunk_count`, `character_count`, `used_ocr` are written once
  at the end of processing so the UI need not aggregate chunks to render a row.

### `document_chunks`
The retrieval unit.

| Column | Why it exists |
|---|---|
| `content` | the text sent to the model |
| `page_start`, `page_end` | what makes a citation checkable |
| `section` | nearest preceding heading, for context |
| `embedding` | float32 little-endian bytes, `embedding_dim` floats |
| `embedding_model`, `embedding_dim` | vectors from different models are not comparable |
| `token_estimate` | context budgeting without a tokenizer dependency |

`UNIQUE (document_id, chunk_index)` makes reprocessing idempotent.
`INDEX (organization_id, document_id)` serves the filtered candidate scan.

**On storing vectors as blobs.** A `BLOB`/`BYTEA` column is portable across
SQLite and Postgres and needs no extension. Scoring is one numpy matrix
multiply over the filtered candidates — exact, not approximate. The cost is
that candidate vectors are loaded into the process, which is bounded by memory:
~1.5 KB per chunk at 384 dimensions, so ~150 MB per 100k chunks. Past that,
`scripts/enable_pgvector.py` adds a mirrored `vector` column and an HNSW index
so Postgres returns only top-k. The blob stays authoritative, so the change is
reversible.

### `conversations` / `messages` / `citations`
Assistant messages carry `llm_provider`, `llm_model`, `prompt_tokens`,
`completion_tokens`, `latency_ms` and `grounded`. That makes cost and latency
answerable with a query instead of a log scrape, and `grounded` records whether
a citation the model invented had to be stripped.

`citations` stores `document_title`, `page_start` and `page_end` **copied at
write time**, not only `chunk_id`. A conversation is a record of what was said;
it should still render correctly after the source document is deleted or
re-chunked. `chunk_id` is nullable for exactly that reason.

### `processing_jobs`
One row per processing attempt, with `stage`, `attempts`, `error_message` and
`duration_ms`. `stage` is what turns "processing failed" into "OCR was
unavailable at the extract stage".

### `audit_logs`
Append-only. `organization_id` and `user_id` are plain columns, not foreign
keys — an audit trail must survive the deletion of the thing it describes.
`INDEX (organization_id, created_at)` serves the usual "recent activity" read.

## Cascades

`ON DELETE CASCADE` from organization down through documents, chunks,
conversations, messages and citations, with `passive_deletes=True` so the
database does the work rather than the ORM loading every row.

`users.uploaded_by_id` on documents is `ON DELETE SET NULL`: removing a user
must not delete their organization's documents.

Foreign keys are enforced on SQLite via `PRAGMA foreign_keys=ON`, set on every
connection — SQLite defaults to *not* enforcing them.

## Migrations

`init_db()` calls `create_all()`, which is additive: it creates missing tables
and never drops or alters. That is right for development and for a first
deploy, and wrong for evolving a schema that holds data.

A deployment that needs to change existing columns should add Alembic. The
models are already written to make that straightforward — no dialect-specific
types, string-backed enums, explicit lengths on every `String`.

## Indexes

| Index | Query it serves |
|---|---|
| `users.email` (unique) | login |
| `documents (organization_id, status)` | document list |
| `documents (organization_id, content_hash)` (unique) | duplicate detection |
| `document_chunks (organization_id, document_id)` | filtered candidate scan |
| `document_chunks (document_id, chunk_index)` (unique) | idempotent reprocessing |
| `audit_logs (organization_id, created_at)` | recent activity |
| `ix_chunks_embedding_hnsw` (pgvector only) | approximate top-k |
