# API reference

Base path `/api/v1`. Interactive docs at `/docs` while the server is running.

All endpoints except `/auth/register`, `/auth/login`, `/health` and
`/health/capabilities` require `Authorization: Bearer <token>`.

Every authenticated endpoint is scoped to the caller's organization. A resource
belonging to another tenant returns **404, not 403** — existence itself must
not leak.

## Authentication

### `POST /auth/register`
Creates an organization and its owner, then signs them in. Joining an existing
organization is an invite flow, not yet built; every registration creates a new
tenant.

```json
{
  "email": "owner@acme.com",
  "password": "at-least-10-chars",
  "full_name": "Ada Lovelace",
  "organization_name": "Acme Legal"
}
```

`201` → `TokenResponse`. `409` if the email is taken. `400`/`422` if the
password is too short or is all letters or all digits.

### `POST /auth/login`
```json
{ "email": "owner@acme.com", "password": "..." }
```

`200` → `TokenResponse`:

```json
{
  "access_token": "eyJhbGciOi...",
  "token_type": "bearer",
  "expires_in": 43200,
  "user": { "id": "...", "email": "...", "role": "owner", "organization_id": "..." }
}
```

`401` for a bad password **and** for an unknown email, with an identical body.

### `GET /auth/me` · `GET /auth/organization`
The current user, and their organization.

## Documents

### `POST /documents/upload`
`multipart/form-data`, field `files`, repeated. Optional `?category=`.

Returns **202**: files are stored and queued, not yet searchable. Poll
`/documents/{id}/status` until `ready`.

Up to 25 files per request. Each file is reported individually, so one bad file
does not fail the batch:

```json
{
  "accepted": 2, "duplicates": 1, "rejected": 1,
  "results": [
    { "filename": "policy.pdf",  "status": "accepted",  "document_id": "...", "detail": "Queued for processing." },
    { "filename": "copy.pdf",    "status": "duplicate", "document_id": "...", "detail": "Identical content already uploaded as 'policy.pdf'." },
    { "filename": "archive.zip", "status": "rejected",  "detail": "Unsupported file type '.zip'. Supported: .csv, .docx, .md, .pdf, .txt" }
  ]
}
```

Accepted types: `.pdf`, `.docx`, `.txt`, `.md`, `.csv`. Default cap 50 MB
(`MAX_UPLOAD_MB`). Duplicates are detected by SHA-256 within the organization.

### `GET /documents`
Query: `status`, `search`, `category`, `limit` (≤200), `offset`.

```json
{ "items": [ { "id": "...", "filename": "policy.pdf", "status": "ready",
               "page_count": 12, "chunk_count": 34, "used_ocr": false } ],
  "total": 1, "limit": 50, "offset": 0 }
```

`status` is one of `pending`, `processing`, `ready`, `failed`, `archived`.

### `GET /documents/{id}/status`
Lightweight polling endpoint.

```json
{ "document_id": "...", "status": "processing", "stage": "embed",
  "attempts": 1, "chunk_count": 0, "error_message": "", "duration_ms": 0 }
```

`stage` is `queued` → `extract` → `chunk` → `embed` → `persist` → `done`. On
failure it holds the stage that failed, which is what makes
`error_message` actionable.

### `GET /documents/{id}/file`
The original bytes, so a citation can be opened and checked. Requires the
`Authorization` header — a plain `<a href>` will not work; fetch it and use a
blob URL (see `openDocument` in `frontend/src/lib/api.js`).

### `PATCH /documents/{id}`
`{ "title": "...", "category": "...", "tags": ["hr", "2026"] }` — all optional.

### `POST /documents/{id}/reprocess`
Re-runs the pipeline. Useful after installing OCR, or after a transient
failure. `409` if already processing.

### `DELETE /documents/{id}`
`204`. Deletes the document, its chunks, and the stored file once no other row
in the organization references it.

## Chat

### `POST /chat/ask`
```json
{
  "question": "What is the notice period after probation?",
  "conversation_id": "optional - omit to start a new one",
  "document_ids": ["optional - restrict the search"],
  "top_k": 8
}
```

`document_ids` are validated against the caller's organization: a filter can
only narrow the search. An unknown or foreign id returns `404`.

Response:

```json
{
  "conversation_id": "...",
  "message_id": "...",
  "answer": "After probation the standard notice period is 30 days [1].",
  "citations": [
    { "marker": 1, "document_id": "...", "document_title": "Employee Handbook 2026",
      "page_start": 3, "page_end": 3, "score": 0.612,
      "snippet": "After successful completion of probation...", "chunk_id": "..." }
  ],
  "meta": {
    "provider": "anthropic", "model": "claude-sonnet-5-5",
    "evidence": "strong", "grounded": true,
    "strategy": "hybrid", "reranker": "lexical-proximity", "scored_by": "rerank",
    "chunks_retrieved": 6, "candidates_considered": 40,
    "retrieval_ms": 14, "generation_ms": 1830, "total_ms": 1844,
    "prompt_tokens": 2104, "completion_tokens": 96
  }
}
```

**Reading `meta`:**

- `evidence` — `strong` / `moderate` / `weak` / `none`, derived from measured
  retrieval scores, not from the model's self-assessment. Since the pipeline
  may order results by cosine, by an RRF score, or by a cross-encoder logit,
  the label is computed from the best calibrated signal available rather than
  from whichever score happened to be last.
- `strategy` — `vector` or `hybrid`.
- `reranker` — which reranker ran, or `none`.
- `scored_by` — which stage produced the final ordering: `vector`, `fusion`
  or `rerank`.
- `grounded` — `false` means the model cited a source that was never retrieved.
  The invalid marker is stripped from `answer` before it is returned, and the
  flag records that it happened.
- `citations` contains only markers the answer actually used. Every `[n]` in
  `answer` has a matching entry.

When nothing is retrieved, the endpoint returns `200` with an explicit "could
not find" answer, `citations: []` and `evidence: "none"`. Declining to answer
is the correct behaviour, not an error.

`502` if a hosted LLM is configured but unreachable.

### `GET /chat/conversations` · `GET /chat/conversations/{id}` · `DELETE /chat/conversations/{id}`
List, read (with messages and citations), delete. Scoped to the calling user.

## System

### `GET /health`
`{ "status": "ok", "environment": "development" }`

### `GET /health/capabilities`
No auth. Reports which AI components are actually live, so a demo never has to
be taken on trust.

```json
{
  "embeddings": { "provider": "hashing", "model": "builtin-hashing-tfidf",
                  "dimension": 384, "semantic": false },
  "llm": { "provider": "extractive", "model": "builtin-extractive-v1", "hosted": false },
  "ocr": { "available": false, "reason": "pytesseract is not installed", "hint": "..." },
  "reranker": { "provider": "lexical-proximity", "model": "builtin-proximity-v1", "neural": false },
  "retrieval_strategy": "hybrid",
  "fusion_strategy": "rrf",
  "vector_store": "sql-blob",
  "database": "sqlite",
  "job_backend": "in-process",
  "warnings": [
    "Embeddings are using the built-in lexical fallback. Retrieval matches wording, not meaning...",
    "No hosted LLM configured. Answers are assembled verbatim from retrieved text..."
  ]
}
```

`semantic: false` and `hosted: false` mean the offline fallbacks are in use.
Answers are still grounded and cited, but retrieval matches wording rather than
meaning, and the answer is selected rather than written.

### `GET /stats`
Per-organization counters: documents by state, chunk total, questions asked,
average answer latency, tokens used, storage bytes.

## Errors

| Status | Meaning |
|---|---|
| 400 | Malformed request |
| 401 | Missing, expired, tampered, or stale-tenant token |
| 403 | Authenticated but the role is too low |
| 404 | Not found, **or** owned by another organization |
| 409 | Conflict (duplicate email, already processing) |
| 410 | The stored file is missing from object storage |
| 422 | Schema validation failed |
| 502 | The configured LLM provider could not be reached |
| 500 | Generic. Details are logged, never returned |

Errors are `{"detail": "..."}`. `422` uses FastAPI's list form; the frontend
client flattens it to `field: message`.
