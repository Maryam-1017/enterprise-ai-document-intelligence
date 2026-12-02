"""Run the retrieval evaluation harness.

Builds a throwaway workspace, indexes the sample corpus, then runs every
comparison arm over the ground-truth question set and reports measured
metrics. Writes a markdown report and the raw JSON to evaluation/results/.

    python -m scripts.evaluate                    # offline stack
    python -m scripts.evaluate --cross-encoder    # include the neural reranker
    python -m scripts.evaluate --no-answers       # retrieval metrics only

The database is a temporary file, so this never touches the development data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "evaluation" / "results"
SAMPLES = ROOT / "evaluation" / "datasets" / "sample_documents"

CONTENT_TYPES = {".pdf": "application/pdf", ".docx": "", ".csv": "text/csv", ".md": "text/markdown"}


def _bootstrap_environment(args) -> None:
    """Point the app at a temporary database before app.config is imported."""
    tmp = Path(tempfile.mkdtemp(prefix="docintel-eval-"))
    os.environ.update(
        ENVIRONMENT="test",
        SECRET_KEY="evaluation-harness-key",
        DATABASE_URL=f"sqlite:///{(tmp / 'eval.db').as_posix()}",
        STORAGE_DIR=str(tmp / "storage"),
        # The harness scores retrieval, so generation stays on the
        # deterministic extractive provider unless asked otherwise. A sampling
        # LLM would add variance that is not attributable to any arm.
        LLM_PROVIDER=args.llm,
    )
    if args.embeddings:
        os.environ["EMBEDDING_PROVIDER"] = args.embeddings


def _ingest(db, organization_id: str, user_id: str) -> int:
    from app.database.models import Document, DocumentStatus
    from app.document_processing.pipeline import process_document
    from app.storage.local import get_storage, hash_bytes

    files = sorted(p for p in SAMPLES.iterdir() if p.suffix in CONTENT_TYPES)
    if not files:
        print(f"No sample documents in {SAMPLES}", file=sys.stderr)
        print("Generate them with: python -m scripts.make_sample_docs", file=sys.stderr)
        raise SystemExit(1)

    storage = get_storage()
    indexed = 0
    for path in files:
        data = path.read_bytes()
        content_hash = hash_bytes(data)
        key = storage.save(
            organization_id=organization_id,
            content_hash=content_hash,
            extension=path.suffix,
            data=data,
        )
        document = Document(
            organization_id=organization_id,
            uploaded_by_id=user_id,
            filename=path.name,
            title=path.stem,
            extension=path.suffix,
            size_bytes=len(data),
            content_hash=content_hash,
            storage_key=key,
            status=DocumentStatus.PENDING,
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        process_document(db, document.id)
        indexed += 1
    return indexed


def _format_table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = [
        "| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([line, rule, *body])


RETRIEVAL_COLUMNS = ["P@1", "P@3", "MRR", "nDCG@5", "nDCG@10", "R@5", "Hit@3"]
ANSWER_COLUMNS = ["Correct", "CiteDoc", "CitePrec", "Refused"]
CONVERSATION_COLUMNS = [
    "AnswerStable",
    "CiteStable",
    "SelfMRR",
    "SelfCorrect",
    "KeywordMRR",
    "ReferentMRR",
    "ResolvedMRR",
    "ReferentGap",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross-encoder", action="store_true", help="Include the neural reranker arm.")
    parser.add_argument("--no-answers", action="store_true", help="Retrieval metrics only.")
    parser.add_argument(
        "--no-conversations", action="store_true", help="Skip the multi-turn arm."
    )
    parser.add_argument("--conversations-file", default="", help="Alternative conversation set.")
    parser.add_argument("--embeddings", default="", help="Override EMBEDDING_PROVIDER.")
    parser.add_argument("--llm", default="mock", help="LLM provider for answer scoring.")
    parser.add_argument("--questions", default="", help="Path to an alternative question set.")
    parser.add_argument("--tag", default="", help="Label for the output filenames.")
    args = parser.parse_args()

    _bootstrap_environment(args)

    from app.authentication.service import register_user
    from app.database.session import init_db, session_scope
    from app.embeddings.registry import get_embedder
    from app.evaluation.dataset import load_conversations, load_questions
    from app.evaluation.runner import EvaluationRunner, default_arms
    from app.llm.registry import get_llm

    init_db()
    question_set = load_questions(args.questions or None)

    conversation_set = None
    if not args.no_conversations and not args.no_answers:
        conversation_set = load_conversations(args.conversations_file or None)

    embedder = get_embedder()
    llm = get_llm()

    print("=" * 78)
    print("EVALUATION HARNESS")
    print("=" * 78)
    print(f"  question set : {question_set.name} "
          f"({len(question_set.answerable)} answerable, {len(question_set.unanswerable)} unanswerable)")
    if conversation_set is not None:
        print(f"  conversations: {conversation_set.name} "
              f"({len(conversation_set.conversations)} threads, {conversation_set.turn_count} turns, "
              f"{conversation_set.followup_turns} elliptical)")
    print(f"  embeddings   : {embedder.model_id} (semantic={embedder.semantic})")
    print(f"  llm          : {llm.model} (hosted={llm.hosted})")

    with session_scope() as db:
        user = register_user(
            db,
            email="evaluator@example.com",
            password="evaluation-harness-1",
            full_name="Evaluator",
            organization_name="Evaluation",
        )
        organization_id = user.organization_id
        user_id = user.id

    started = time.perf_counter()
    with session_scope() as db:
        count = _ingest(db, organization_id, user_id)
    print(f"  corpus       : {count} documents indexed in {time.perf_counter() - started:.1f}s")

    arms = default_arms(include_cross_encoder=args.cross_encoder)

    with session_scope() as db:
        runner = EvaluationRunner(
            db,
            organization_id=organization_id,
            question_set=question_set,
            score_answers=not args.no_answers,
            conversation_set=conversation_set,
        )
        print(f"  chunks       : {runner.judge.corpus_size}")
        print(f"  arms         : {len(arms)}\n")
        results = runner.run(arms)

    # ------------------------------------------------------------- report
    available = [r for r in results if not r.failed]
    skipped = [r for r in results if r.failed]

    retrieval_rows = [
        [r.arm.label]
        + [f"{r.retrieval.get(col, 0.0):.3f}" for col in RETRIEVAL_COLUMNS]
        + [f"{r.latency_p50_ms:.1f}"]
        for r in available
    ]
    retrieval_table = _format_table(
        retrieval_rows, ["Arm", *RETRIEVAL_COLUMNS, "p50 ms"]
    )

    print("RETRIEVAL QUALITY")
    print(retrieval_table)
    print()

    answer_table = ""
    if not args.no_answers:
        answer_rows = [
            [r.arm.label] + [f"{r.answer.get(col, 0.0):.3f}" for col in ANSWER_COLUMNS]
            for r in available
        ]
        answer_table = _format_table(answer_rows, ["Arm", *ANSWER_COLUMNS])
        print("ANSWER QUALITY")
        print(answer_table)
        print()

    conversation_table = ""
    if conversation_set is not None and any(r.conversation for r in available):
        conversation_rows = [
            [r.arm.label]
            + [f"{r.conversation.get(col, 0.0):.3f}" for col in CONVERSATION_COLUMNS]
            for r in available
            if r.conversation
        ]
        conversation_table = _format_table(
            conversation_rows, ["Arm", *CONVERSATION_COLUMNS]
        )
        print("MULTI-TURN")
        print(conversation_table)
        print()

    # Per-family breakdown: the single most useful view, because it shows
    # which signal each question family actually depends on.
    families = sorted({f for r in available for f in r.retrieval_by_family})
    family_rows = [
        [r.arm.label] + [f"{r.retrieval_by_family.get(f, {}).get('MRR', 0.0):.3f}" for f in families]
        for r in available
    ]
    family_table = _format_table(family_rows, ["Arm", *[f"MRR {f}" for f in families]])
    print("MRR BY QUESTION FAMILY")
    print(family_table)
    print()

    for result in skipped:
        print(f"  skipped: {result.arm.label} - {result.failed}")

    # -------------------------------------------------------------- write
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.tag or ("semantic" if embedder.semantic else "offline")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "question_set": question_set.name,
        "conversation_set": conversation_set.name if conversation_set else None,
        "questions_answerable": len(question_set.answerable),
        "questions_unanswerable": len(question_set.unanswerable),
        "corpus_chunks": runner.judge.corpus_size,
        "embeddings": embedder.describe(),
        "llm": llm.describe(),
        "arms": [
            {
                "key": r.arm.key,
                "label": r.arm.label,
                "description": r.arm.description,
                "retrieval": r.retrieval,
                "retrieval_by_family": r.retrieval_by_family,
                "answer": r.answer,
                "latency_p50_ms": r.latency_p50_ms,
                "latency_p95_ms": r.latency_p95_ms,
                "conversation": r.conversation,
                "turns": [
                    {
                        "conversation": t.conversation_id,
                        "turn": t.turn_index,
                        "question": t.question,
                        "depends_on_history": t.depends_on_history,
                        "followup_kind": t.followup_kind,
                        "mrr": t.retrieval.get("MRR", 0.0),
                        "resolved_mrr": t.resolved_retrieval.get("MRR"),
                        "answer_stable": t.answer_stable,
                        "citations_stable": t.citations_stable,
                        "answer_correct": t.answer_correct,
                    }
                    for t in r.turn_outcomes
                ],
                "per_question": [
                    {
                        "id": o.question_id,
                        "family": o.family,
                        "mrr": o.retrieval.get("MRR", 0.0),
                        "p_at_1": o.retrieval.get("P@1", 0.0),
                        "total_relevant": o.total_relevant,
                        "top_document": o.top_document,
                    }
                    for o in r.outcomes
                ],
            }
            for r in available
        ],
        "skipped": [{"key": r.arm.key, "reason": r.failed} for r in skipped],
    }

    json_path = RESULTS_DIR / f"{tag}-{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report = [
        f"# Evaluation results - {tag}",
        "",
        f"Generated {payload['generated_at']}",
        "",
        "## Setup",
        "",
        f"- Question set: `{question_set.name}` - {len(question_set.answerable)} answerable, "
        f"{len(question_set.unanswerable)} unanswerable",
        (
            f"- Conversations: `{conversation_set.name}` - "
            f"{len(conversation_set.conversations)} threads, {conversation_set.turn_count} turns, "
            f"{conversation_set.followup_turns} elliptical"
            if conversation_set is not None
            else "- Conversations: not run"
        ),
        f"- Corpus: {runner.judge.corpus_size} chunks over {count} documents",
        f"- Embeddings: `{embedder.model_id}` (semantic={embedder.semantic})",
        f"- Generation: `{llm.model}` (hosted={llm.hosted})",
        "",
        "## Retrieval quality",
        "",
        retrieval_table,
        "",
        "## MRR by question family",
        "",
        family_table,
        "",
    ]
    if answer_table:
        report += ["## Answer quality", "", answer_table, ""]
    if conversation_table:
        report += [
            "## Multi-turn",
            "",
            conversation_table,
            "",
            "- `AnswerStable` / `CiteStable`: a self-contained question asked",
            "  mid-conversation must give the same answer it gives cold. Below",
            "  1.0 means conversation state is leaking into answering.",
            "- `KeywordMRR` is retrieval on follow-ups that still name",
            "  something discriminating (\"And Castellan Freight?\");",
            "  `ReferentMRR` on those that do not (\"What service level does it",
            "  require?\"). `ResolvedMRR` is the ceiling a query rewriter would",
            "  approach, and `ReferentGap` is what the hard cases lose without",
            "  one. Query rewriting is not implemented.",
            "",
        ]
    report += [
        "## Reading these numbers",
        "",
        "- `Refused` is averaged over the unanswerable questions only.",
        "- `CitePrec` is the fraction of citations pointing at a document the",
        "  ground truth marks relevant. It is a structural check, not a",
        "  judgement of whether the claim itself is true.",
        "- Latency is retrieval only and excludes generation.",
        "",
    ]
    report_path = RESULTS_DIR / f"{tag}-{stamp}.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print(f"Wrote {report_path.relative_to(ROOT)}")
    print(f"Wrote {json_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
