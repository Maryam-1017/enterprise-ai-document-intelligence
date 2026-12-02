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

   Since the pipeline gained fusion and reranking, the final ordering score can
   be a cosine similarity, an RRF score of roughly 1/60 per list, or an
   unbounded cross-encoder logit — three incompatible scales. The label is
   therefore computed from the best *calibrated* signal available, in order:
   cross-encoder relevance squashed through a sigmoid, then dense cosine on
   bands specific to the active embedder, then lexical rank.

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

## Retrieval: three stages

```
recall                    precision
  dense (MiniLM)  ─┐
                   ├─ RRF fusion ─ rerank ─ diversify ─ context budget
  BM25            ─┘
```

**Why two retrievers.** They fail in opposite directions, and the measured
numbers show it cleanly. On the sample corpus a dense encoder scores MRR 0.964
on paraphrased questions and 0.833 on questions that turn on an exact token;
BM25 is close to the mirror image at 0.964 and 0.859. Ask for invoice `INV-2024-0871`
or the *Harrow* contract rather than the *Castellan* one, and a bi-encoder
happily returns semantically similar text containing neither. Fused and reranked, the pipeline
reaches 1.000 / 0.923.

**Why rank fusion rather than score fusion.** Cosine similarity is bounded in
[-1, 1]; BM25 is unbounded and its scale moves with corpus size and term
rarity. Adding them, or min-max normalising per query, makes the weighting
depend on how many results came back and how extreme the best one was.
Reciprocal Rank Fusion throws the scores away and keeps only ranks:

    RRF(d) = Σ 1 / (k + rank_i(d)),  k = 60

Ranks are comparable across any scoring scheme, and there is no per-query
normalisation to destabilise. Weighted score fusion ships too, as the
comparison arm — "RRF beats score fusion" is a claim worth testing rather than
assuming, and on this corpus RRF actually lost when nothing reranked after it
(0.925 vs 0.962). Once a reranker runs the two are indistinguishable, both at
0.962, because the reranker reorders the top-k anyway. RRF stays the default
because the recommended configuration includes reranking.

**Why rerank last.** Retrieval is a recall problem; ranking is a precision
problem. A bi-encoder embeds query and chunk separately and never sees them
together, so it cannot notice that a passage describes the right policy from
the wrong year. A reranker scores the pair jointly — far too slow for a whole
corpus, which is exactly why it runs over ~30 candidates instead of ~40,000
chunks. It is the single largest win in the pipeline: +0.056 MRR and +0.113
P@1 over hybrid alone.

Two rerankers ship. The cross-encoder ranks best (MRR 0.981, P@1 0.962) but
costs ~2 s per query on CPU against ~24 ms for the built-in proximity
heuristic (0.962 / 0.925). `RERANK_PROVIDER=auto` therefore takes the cheap
option: two seconds on every question is a real product cost, and the better
ranker is one environment variable away. That is a latency decision, not a
quality one, and on a GPU it reverses.

Worth knowing how that conclusion was reached, because it changed. An earlier
run had the cross-encoder losing, and the default was set on that basis. The
cause turned out to be a chunking bug that filled the index with
near-identical chunks; fixing it reversed the result. A benchmark measures the
pipeline you have, not the one you think you have. Full numbers, caveats and
the post-mortem: `evaluation/README.md`.

**Lexical search ignores `embedding_model` on purpose.** Chunks embedded by a
superseded model are invisible to dense search until a re-index, but stay
findable by BM25, so hybrid degrades far more gracefully across a model change
than vector alone.

## Request path: a question becomes an answer

1. `POST /api/v1/chat/ask`. `get_current_user` decodes the JWT and re-reads the
   user row. The token carries `org`, but the database is the authority — a
   token issued before a user changed organizations must not still open the old
   tenant's documents.
2. If the request names `document_ids`, they are checked against this
   organization. A filter can only ever narrow the search, never widen it.
3. `Retriever.retrieve` runs dense search and, when the strategy is `hybrid`,
   BM25, each for `max(candidate_k, top_k * 3)` candidates. Both filter on
   `organization_id` and `status = READY` in SQL; dense search additionally
   filters on the active `embedding_model`.
4. Dense candidates below `retrieval_min_score` are dropped — that floor is
   applied before fusion, because an unbounded BM25 score would mean something
   different at every corpus size. The two lists are fused by rank, reranked,
   diversified to at most three chunks per document, then truncated to fit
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

- **Query rewriting** for conversational follow-ups. History reaches the
  prompt but never the retrieval query, so "what service level does it
  require?" is searched for verbatim. The multi-turn evaluation arm measures
  exactly what that costs: 0.300-0.765 MRR on referent-only follow-ups,
  against a ceiling of 1.000 when the same questions are asked in resolved
  form. Best-evidenced next feature.
- **GraphRAG / Neo4j.** Deliberately last. A reliable, measured RAG pipeline is
  worth more than a complicated one that answers unpredictably.
- **Document comparison, summarisation, admin user management.**
- **An LLM-judged faithfulness metric.** The harness currently checks citation
  *structure* — that a citation points at a document the ground truth marks
  relevant. It cannot catch a claim that is subtly wrong while citing the right
  document.
- **Refusal on unanswerable questions**, which the harness measures at 0.200
  and which is the clearest known weakness. See `evaluation/README.md` for why
  the obvious fix (gating on evidence strength) was measured and rejected.
