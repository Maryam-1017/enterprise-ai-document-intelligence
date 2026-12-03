---
title: Enterprise AI Document Intelligence
emoji: 📄
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: Hybrid-retrieval document QA with verifiable citations
---

# Enterprise AI Document Intelligence Platform

Ask questions across an organization's documents and get answers grounded in
verifiable citations — document, page and the exact passage.

Retrieval-augmented generation over PDF, DOCX, TXT, MD and CSV, with
hybrid search, reranking, multi-tenant isolation, asynchronous ingestion, OCR
for scanned pages, and an answer path that verifies its own citations.

Retrieval quality is **measured, not asserted** — see
[evaluation/README.md](evaluation/README.md) for the numbers, the method, and
the results that contradicted the design assumptions.

**It runs with no API key, no model download and no Docker.** Clone, install,
start. The offline fallbacks are clearly labelled as fallbacks, and
`/api/v1/health/capabilities` always reports which AI components are actually
live.

---

## Quick start

Requires Python 3.11+ and Node 20+.

```bash
# 1. Backend
cd backend
python -m venv .venv
.venv/Scripts/activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# 2. Frontend (second terminal)
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>, create a workspace, and upload a document.

If port 8000 is taken, run the API elsewhere and point the dev proxy at it:

```bash
uvicorn app.main:app --port 8010
VITE_API_TARGET=http://127.0.0.1:8010 npm run dev
```

### Try it with sample documents

```bash
cd backend
python -m scripts.make_sample_docs    # 24 documents incl. deliberate distractors
python -m scripts.demo                # register, upload, ask 8 questions
```

The corpus is built to be hard: two editions of the same handbook with
different entitlements, and three vendor agreements with identical clause
structure and different numbers. Retrieving "a monthly fee" is easy;
retrieving *Harrow's* rather than *Castellan's* is the real task.

### Measure retrieval quality

```bash
python -m scripts.evaluate                       # all arms, offline stack
python -m scripts.evaluate --cross-encoder       # include the neural reranker
python -m scripts.evaluate --no-conversations    # skip the multi-turn arm
```

Scores every retrieval strategy against a 58-question ground-truth set with
Precision@K, Recall@K, MRR, nDCG and citation metrics, then replays 8
multi-turn conversations to measure whether earlier turns corrupt later
answers and what unresolved pronouns cost. Writes a report to
`evaluation/results/`.

`scripts/demo.py` prints each answer with its citations and the measured
retrieval/generation latency, including one deliberately unanswerable question
to show the system declining rather than inventing.

### Run the tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

171 tests, no network and no API key required.

---

## Turning on the full AI stack

Everything works out of the box; these make it better.

**Semantic embeddings** — the built-in fallback matches wording, not meaning.
It will not connect "time off" to "annual leave".

```bash
pip install sentence-transformers
python -m scripts.reindex --stale   # vectors from different models aren't comparable
```

**A hosted LLM** — the built-in extractive provider selects sentences from
retrieved text; it cannot synthesise, compare or rephrase.

```bash
pip install anthropic          # or: pip install openai
export ANTHROPIC_API_KEY=sk-ant-...
```

**OCR for scanned documents** — needs the Tesseract binary too.

```bash
pip install pytesseract Pillow
# macOS: brew install tesseract · Debian: apt install tesseract-ocr
# Windows: https://github.com/UB-Mannheim/tesseract/wiki
```

**PostgreSQL + pgvector** — for corpora past a few hundred thousand chunks.

```bash
export DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/docintel
python -m scripts.enable_pgvector
```

Check what is live at any time:

```bash
curl localhost:8000/api/v1/health/capabilities
```

The dashboard shows the same report, warnings included.

---

## Docker

Postgres + pgvector, Redis, API, optional Celery worker, and the built
frontend behind nginx:

```bash
docker compose up --build        # http://localhost:5173
docker compose --profile celery up --build   # with a distributed worker
```

Not required — it exists for the multi-service deployment the architecture
targets, not for trying the project.

---

## What it does

**Documents** — multi-file upload with per-file outcomes, SHA-256 duplicate
detection scoped to the organization, async processing with a visible stage
(`extract` → `chunk` → `embed` → `persist`), retry on failure, and the original
file downloadable so any citation can be checked.

**Retrieval** — page-aware chunking with sentence-aligned overlap, then a
three-stage pipeline: dense search and BM25 in parallel, fused by reciprocal
rank, then reranked for precision, then diversified so one long document cannot
monopolise the context. Measured on the sample corpus, hybrid lifts MRR from
0.864 to 0.925 and reranking takes it to 0.981.

**Answers** — every factual claim carries a `[n]` marker linked to a document
and page. Markers the model invents are stripped and the response is flagged
`grounded: false`. Confidence is reported from measured retrieval scores, never
from asking the model how sure it is. When nothing relevant is found, it says
so instead of guessing.

**Isolation** — `organization_id` is a required argument to retrieval, not an
optional filter, applied in SQL before scoring. 12 tests attack that boundary
from the document API, the chat API and the retriever directly.

---

## Project layout

```
backend/
  app/
    api/                 routes, schemas, dependencies
    authentication/      PBKDF2 hashing, JWT, register/login
    database/            SQLAlchemy models and session
    document_processing/ extractors, OCR, cleaning, chunking, pipeline
    embeddings/          interface, sentence-transformers, hashing fallback
    llm/                 interface, Anthropic, OpenAI, extractive fallback
    rag/                 vector store, BM25, fusion, retriever, answer engine
    reranking/           interface, cross-encoder, proximity heuristic
    evaluation/          question set, metrics, comparison runner
    jobs/                queue interface, thread pool, Celery
    storage/             content-addressed object storage
  scripts/               sample docs, demo, evaluate, reindex, enable_pgvector
  tests/                 171 tests
frontend/src/            React SPA: chat, documents, dashboard
docs/                    architecture, database design, API reference
infrastructure/docker/   Dockerfiles, nginx, pgvector init
evaluation/              question set, measured results, methodology
```

## Documentation

- [docs/architecture.md](docs/architecture.md) — how it fits together and why,
  including the tradeoffs and the known gaps
- [docs/database-design.md](docs/database-design.md) — schema, indexes, tenancy
- [docs/api-documentation.md](docs/api-documentation.md) — endpoint reference

## Configuration

Every setting has a working default; the platform boots with no `.env` at all.
See [.env.example](.env.example). `SECRET_KEY` is required when
`ENVIRONMENT=production` and the app refuses to start without it.

---

## Scope

**Stage 1 (done)** — authentication, multi-tenancy, upload, extraction, OCR
routing, chunking, embeddings, vector search, RAG chat, citation verification,
analytics.

**Stage 2 (done)** — BM25 lexical search, reciprocal-rank and weighted fusion,
two rerankers, and an evaluation harness measuring Precision@K, Recall@K, MRR,
nDCG and citation quality across six retrieval configurations.

Deliberately **not** built yet, in planned order:

1. Query rewriting for conversational follow-ups — now the best-evidenced
   next step: the multi-turn arm measures its absence at 0.300-0.765 MRR on
   referent-only follow-ups, against a ceiling of 1.000
2. Document comparison and summarisation
3. GraphRAG with Neo4j
4. An LLM-judged faithfulness metric to replace the structural citation check

GraphRAG is last on purpose. A reliable, measured RAG pipeline is worth more
than a complicated one that answers unpredictably.

Every number quoted in this repository was produced by
`backend/scripts/evaluate.py` on a synthetic 24-document corpus, with the
limits of that corpus stated in
[evaluation/README.md](evaluation/README.md#limits-of-this-evaluation). The
clearest known weakness is refusal: the system answers four of five questions
its documents cannot support.
