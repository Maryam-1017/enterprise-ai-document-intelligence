"""End-to-end demo against a running server.

Registers a workspace, uploads the sample corpus, waits for indexing, then asks
a set of questions and prints the answers with their citations.

Usage:
    uvicorn app.main:app --port 8000        # in one terminal
    python -m scripts.demo                  # in another

    python -m scripts.demo --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "evaluation" / "datasets" / "sample_documents"

# Chosen to exercise the distractors in the corpus: two handbook editions and
# three near-identical vendor agreements. Getting "a monthly fee" is easy;
# getting Harrow's rather than Castellan's is the actual test.
QUESTIONS = [
    "Under the 2026 handbook, how many days of paid annual leave do employees get?",
    "How many days of annual leave did the 2025 edition allow?",
    "What is the monthly fee in the Harrow Logistics agreement?",
    "What does Castellan Freight charge per month?",
    "What delivery success rate must Pellworth Haulage maintain?",
    "What is employee E-1004's role?",
    "How quickly must security incidents be reported?",
    "What is the share price of Apple today?",  # deliberately unanswerable
]

CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".csv": "text/csv",
    ".md": "text/markdown",
    ".txt": "text/plain",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    api = f"{args.base_url.rstrip('/')}/api/v1"
    client = httpx.Client(timeout=60.0)

    try:
        client.get(f"{api}/health").raise_for_status()
    except Exception as exc:
        print(f"Cannot reach the API at {args.base_url}: {exc}", file=sys.stderr)
        print("Start it with:  uvicorn app.main:app --port 8000", file=sys.stderr)
        return 1

    print("=" * 78)
    capabilities = client.get(f"{api}/health/capabilities").json()
    print("ACTIVE AI STACK")
    print("=" * 78)
    print(f"  embeddings  : {capabilities['embeddings']}")
    print(f"  llm         : {capabilities['llm']}")
    print(f"  reranker    : {capabilities.get('reranker')}")
    print(f"  retrieval   : {capabilities.get('retrieval_strategy')} "
          f"+ {capabilities.get('fusion_strategy')} fusion")
    print(f"  vector store: {capabilities['vector_store']}")
    print(f"  database    : {capabilities['database']}")
    for warning in capabilities["warnings"]:
        print(f"  ! {warning}")

    # ------------------------------------------------------------ register
    email = f"demo{int(time.time())}@example.com"
    registration = client.post(
        f"{api}/auth/register",
        json={
            "email": email,
            "password": "demo-password-12345",
            "full_name": "Demo User",
            "organization_name": "Northwind Trading",
        },
    )
    registration.raise_for_status()
    headers = {"Authorization": f"Bearer {registration.json()['access_token']}"}
    print(f"\nRegistered workspace for {email}")

    # -------------------------------------------------------------- upload
    files = sorted(p for p in SAMPLES.iterdir() if p.suffix in CONTENT_TYPES)
    if not files:
        print(f"No sample documents in {SAMPLES}", file=sys.stderr)
        print("Generate them with:  python -m scripts.make_sample_docs", file=sys.stderr)
        return 1

    payload = [
        ("files", (p.name, p.read_bytes(), CONTENT_TYPES[p.suffix])) for p in files
    ]
    upload = client.post(f"{api}/documents/upload", headers=headers, files=payload)
    upload.raise_for_status()
    body = upload.json()
    print(f"\nUploaded {len(files)} documents: {body['accepted']} accepted, "
          f"{body['duplicates']} duplicate, {body['rejected']} rejected")
    for result in body["results"]:
        print(f"  {result['status']:10} {result['filename']}")

    # ------------------------------------------------------------- indexing
    print("\nWaiting for indexing...")
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        documents = client.get(f"{api}/documents", headers=headers).json()["items"]
        pending = [d for d in documents if d["status"] in ("pending", "processing")]
        if not pending:
            break
        time.sleep(1.0)

    documents = client.get(f"{api}/documents", headers=headers).json()["items"]
    for document in documents:
        marker = "ok  " if document["status"] == "ready" else "FAIL"
        extra = f"{document['page_count']}p / {document['chunk_count']} chunks"
        if document["used_ocr"]:
            extra += " (OCR)"
        print(f"  [{marker}] {document['filename']:38} {extra}")
        if document["error_message"]:
            print(f"         {document['error_message']}")

    if not any(d["status"] == "ready" for d in documents):
        print("\nNothing indexed successfully; stopping.", file=sys.stderr)
        return 1

    # ------------------------------------------------------------ questions
    conversation_id = None
    for question in QUESTIONS:
        print("\n" + "=" * 78)
        print(f"Q: {question}")
        print("-" * 78)
        request = {"question": question}
        if conversation_id:
            request["conversation_id"] = conversation_id
        response = client.post(f"{api}/chat/ask", headers=headers, json=request)
        if response.status_code != 200:
            print(f"  ERROR {response.status_code}: {response.text}")
            continue
        answer = response.json()
        conversation_id = answer["conversation_id"]

        print(answer["answer"])
        if answer["citations"]:
            print("\nSources:")
            for citation in answer["citations"]:
                pages = (
                    f"page {citation['page_start']}"
                    if citation["page_start"] == citation["page_end"]
                    else f"pages {citation['page_start']}-{citation['page_end']}"
                )
                print(
                    f"  [{citation['marker']}] {citation['document_title']} "
                    f"({pages}) score={citation['score']:.3f}"
                )
        meta = answer["meta"]
        print(
            f"\n  evidence={meta['evidence']} grounded={meta['grounded']} "
            f"chunks={meta['chunks_retrieved']}/{meta['candidates_considered']} "
            f"retrieval={meta['retrieval_ms']}ms generation={meta['generation_ms']}ms"
        )

    print("\n" + "=" * 78)
    stats = client.get(f"{api}/stats", headers=headers).json()
    print("WORKSPACE STATS")
    print("=" * 78)
    for key, value in stats.items():
        print(f"  {key:22} {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
