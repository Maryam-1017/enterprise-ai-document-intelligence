# Architecture

How the system is put together, and why each significant decision was made that
way. Where a choice has a real cost, the cost is stated rather than omitted.

## The shape of the problem

A RAG system has one failure mode that matters: producing a confident answer
that the source documents do not support. Everything below is arranged around
making that failure visible and rare.

Three mechanisms carry most of that weight:

1. **Retrieval is filtered before it is scored.** Tenant and status filters run
   in SQL, so a chunk that should not be visible is never a candidate.
2. **Citations are verified after generation.** A marker the model invented is
   stripped from the answer, and the response is flagged.
3. **Confidence comes from measurement, not from the model.** The evidence
   label is derived from retrieval scores. A model asked how confident it is
   will say "very" exactly when it is making something up.

## Layers

```
┌──────────────────────────────────────────────────────────────┐
│  React SPA (Vite)                                            │
│  chat · documents · dashboard          same-origin /api/v1   │
└───────────────────────────┬──────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────┐
│  FastAPI                                                     │
│  auth · documents · chat · system                            │
│  JWT bearer → every handler resolves organization_id         │
└──────┬────────────────────────────────────┬──────────────────┘
       │                                    │
┌──────▼───────────────────┐   ┌────────────▼──────────────────┐
│  Ingestion (background)  │   │  RAG (request path)           │
│  extract → clean →       │   │  embed query → vector search  │
│  chunk → embed → persist │   │  → filter → diversify →       │
│                          │   │  generate → verify citations  │
└──────┬───────────────────┘   └────────────┬──────────────────┘
       │                                    │
┌──────▼────────────────────────────────────▼──────────────────┐
│  Storage                                                     │
│  SQLite / Postgres · float32 blobs or pgvector · filesystem  │
└──────────────────────────────────────────────────────────────┘
```

## Request path: a question becomes an answer

1. `POST /api/v1/chat/ask`. `get_current_user` decodes the JWT and re-reads the
   user row. The token carries `org`, but the database is the authority — a
   token issued before a user changed organizations must not still open the old
   tenant's documents.
2. If the request names `document_ids`, they are checked against this
   organization. A filter can only ever narrow the search, never widen it.
3. `Retriever.retrieve` embeds the question and asks the vector store for
   `max(candidate_k, top_k * 3)` candidates. The SQL filters on
   `organization_id`, `status = READY`, and the active `embedding_model`.
4. Candidates below `retrieval_min_score` are dropped. The remainder is
   diversified — at most three chunks per document — then truncated to fit
   `MAX_CONTEXT_CHARS`.
5. The chunks are rendered as numbered context blocks and sent to the LLM with
   the grounding rules from `app/rag/prompts.py`.
6. The answer's `[n]` markers are verified against the retrieved set. Invalid
   markers are removed and `grounded` becomes false. Only markers the answer
   actually used become citations.
7. The message, its citations and token/latency counters are persisted.

### Why diversification

Without a per-document cap, one long well-matching document takes every slot,
and a question that spans several documents gets a one-sided answer. The cap
costs nothing when only one document is relevant: selection runs in score
order and backfills from the remainder.

## Ingestion path

Upload returns `202 Accepted`. The file is stored and queued; it is not yet
searchable. Clients poll `GET /documents/{id}/status`, which reports the stage.

Stages are recorded individually so a failure says *where* it failed:

| Stage | What happens | Typical failure |
|---|---|---|
| `extract` | PyMuPDF / python-docx / text / CSV; sparse PDF pages route to OCR | scanned file with no OCR installed |
| `chunk` | clean, split on paragraphs, carry overlap, track pages | document produced no usable text |
| `embed` | batch through the active embedder | model download failed |
| `persist` | delete prior chunks, insert new ones | database unavailable |

Re-running is safe: `persist` deletes existing chunks for the document first,
so retries and re-indexes never duplicate.

### Chunking

Chunk boundaries affect retrieval quality more than almost any other knob.

- Split on paragraphs, never mid-sentence, so a retrieved chunk reads as prose.
- Carry a sentence-aligned overlap, so a fact straddling a boundary is complete
  in at least one chunk.
- Track the page span, because the page number is what makes a citation
  checkable by a human.
- Track the nearest preceding heading, which tells the model where in the
  document the text sits.

The default target is 256 tokens with 64 of overlap. That was measured, not
guessed: on the sample corpus, top-1 retrieval accuracy is flat from 120 to 320
tokens and degrades at 480, so 256 sits inside the accurate band while keeping
chunks small enough for precise page citations. **Caveat:** that sweep was 8
questions over a synthetic corpus. Re-run it on real documents before treating
the number as tuned.

## Pluggable AI providers

Embeddings and generation each sit behind an interface with a real
implementation and an offline fallback.

| | Real | Fallback |
|---|---|---|
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2` by default) | hashed TF-IDF with bigrams |
| Generation | Anthropic Claude or OpenAI | extractive sentence selection |

The point is not only that the project runs without API keys. It is that the
fallbacks are *honest controls*:

- The extractive provider copies sentences verbatim from retrieved chunks, so
  it is grounded by construction. It is a floor for faithfulness that a
  generative provider has to beat.
- It is deterministic, so retrieval tests assert on real answer text instead of
  mocking out the component under test.
- It never invents a citation, which makes it a clean control arm when
  comparing retrieval strategies.

Neither fallback is passed off as the real thing. `Embedder.semantic` is
`False` for the hashing embedder, `LLMProvider.hosted` is `False` for the
extractive one, and `GET /api/v1/health/capabilities` reports both plus a
plain-language warning. The dashboard renders that report verbatim.

**Limits, stated plainly.** The hashing embedder matches wording, not meaning —
it will not connect "time off" to "annual leave". The extractive provider
cannot synthesise, compare or rephrase; it selects. Both are honest floors,
not substitutes.

## Vector storage

Two backends behind one interface.

**`SqlVectorStore` (default).** Embeddings are float32 bytes in
`document_chunks.embedding`. Candidates are loaded with their filters applied in
SQL, stacked into one matrix, and scored with a single numpy matrix multiply.
Because the embedder L2-normalises, cosine similarity is a plain dot product.
This is *exact*, not approximate, and identical on SQLite and Postgres.

Its limit is memory: it loads candidate vectors into the process. At 384
dimensions a chunk vector is 1.5 KB, so 100k chunks is about 150 MB — fine for
a pilot, not for millions of chunks.

**`PgVectorStore`.** Pushes top-k into Postgres via pgvector's `<=>` operator
with an HNSW index, so the database returns only the rows needed. Enable with
`python -m scripts.enable_pgvector`. The blob column remains the source of
truth and `embedding_vec` mirrors it, so the change is reversible.

### Model changes invalidate vectors

Vectors from different models are not comparable. Every chunk stores its
`embedding_model` and `embedding_dim`, and the retriever filters on the active
model. Switching models therefore degrades recall to zero rather than returning
nonsense — a loud failure instead of a silent one. Fix with
`python -m scripts.reindex --stale`.

## Background processing

`JobQueue` has two implementations. The default is a bounded thread pool inside
the API process: real queueing and concurrency, visible job rows, no
infrastructure. `JOB_BACKEND=celery` swaps in Celery over Redis.

The in-process pool's honest limits: jobs do not survive a restart, and work
does not spread across machines. The first is mitigated — `requeue_stale_jobs`
runs at startup and re-queues anything left `RUNNING` by a crash. The second is
what Celery is for.

Workers always open their own database session. Sharing a request's session
across threads is a correctness bug waiting to happen.

## Security

- **Passwords**: PBKDF2-HMAC-SHA256, 600k iterations, per-password salt, in a
  self-describing format so the cost factor can be raised without invalidating
  existing hashes. Chosen over bcrypt/argon2 because it needs no compiled wheel
  and installs cleanly everywhere; 600k is the current OWASP figure for SHA-256.
- **Tokens**: HS256 JWT. `alg=none` is rejected because decoding pins the
  algorithm. Covered by a test.
- **Login**: identical response and comparable work whether or not an account
  exists, so the endpoint is not an account-enumeration oracle.
- **Tenancy**: `organization_id` is a required argument on retrieval, not an
  optional filter. 12 tests attack the boundary from the document API, the chat
  API and the retriever directly.
- **Uploads**: extension allowlist, size cap, per-file outcomes. Stored names
  are content hashes, so a hostile filename never reaches the filesystem, and
  path resolution is checked against the storage root.
- **Errors**: the global handler logs the trace and returns a generic message.
  Exception text can carry file paths and query fragments.

### Known gap

The frontend keeps its token in `localStorage`, which any script on the origin
can read. The production answer is an httpOnly, SameSite cookie issued by the
backend. This is flagged in `frontend/src/lib/api.js` rather than hidden.

## What is deliberately not here

This is Stage 1 of the plan. Not yet built:

- **Hybrid search (BM25 + vector)** and **cross-encoder reranking**. The
  retriever over-fetches candidates specifically so a reranker can consume them.
- **Query rewriting** for conversational follow-ups.
- **GraphRAG / Neo4j.** Deliberately last. A reliable, measured RAG pipeline is
  worth more than a complicated one that answers unpredictably.
- **Evaluation harness** (Precision@K, Recall@K, MRR, nDCG, faithfulness).
  `evaluation/` holds the sample corpus that will feed it.
- **Document comparison, summarisation, admin user management.**

The retriever is the extension point for most of that: scoring is isolated
behind one object, so hybrid search and reranking are added steps rather than a
rewrite of the engine or the API.
