"""Evaluation question set and the relevance judgements derived from it."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import PROJECT_ROOT
from app.database.models import Document, DocumentChunk

DEFAULT_QUESTIONS = PROJECT_ROOT / "evaluation" / "datasets" / "questions.json"


@dataclass(slots=True)
class EvalQuestion:
    id: str
    question: str
    family: str = "mixed"
    expected_documents: list[str] = field(default_factory=list)
    expected_pages: list[int] = field(default_factory=list)
    answer_contains: list[str] = field(default_factory=list)
    unanswerable: bool = False


@dataclass(slots=True)
class QuestionSet:
    name: str
    questions: list[EvalQuestion]
    notes: list[str] = field(default_factory=list)

    @property
    def answerable(self) -> list[EvalQuestion]:
        return [q for q in self.questions if not q.unanswerable]

    @property
    def unanswerable(self) -> list[EvalQuestion]:
        return [q for q in self.questions if q.unanswerable]


def load_questions(path: Path | str | None = None) -> QuestionSet:
    source = Path(path) if path else DEFAULT_QUESTIONS
    if not source.exists():
        raise FileNotFoundError(
            f"Question set not found at {source}. "
            "Generate the corpus first: python -m scripts.make_sample_docs"
        )
    payload = json.loads(source.read_text(encoding="utf-8"))
    questions = [
        EvalQuestion(
            id=item["id"],
            question=item["question"],
            family=item.get("family", "mixed"),
            expected_documents=item.get("expected_documents", []),
            expected_pages=item.get("expected_pages", []) or [],
            answer_contains=item.get("answer_contains", []) or [],
            unanswerable=item.get("unanswerable", False),
        )
        for item in payload["questions"]
    ]
    return QuestionSet(
        name=payload.get("name", source.stem),
        questions=questions,
        notes=payload.get("notes", []),
    )


def _stem(filename: str) -> str:
    return filename.rsplit(".", 1)[0].lower()


class RelevanceJudge:
    """Decides which chunks count as relevant for a question.

    A chunk is relevant when its document is one the ground truth names, and -
    where the ground truth gives page numbers - its page span overlaps one of
    them. Page judgements are only used for the PDF, which has real
    pagination; everything else is judged at document level, because synthetic
    page numbers would make a page-level judgement meaningless.

    The total relevant count is computed by applying the same predicate to
    every chunk in the corpus. That is what makes recall and nDCG honest: both
    need the true denominator, not just whatever happened to be retrieved.
    """

    def __init__(self, db: Session, organization_id: str) -> None:
        rows = db.execute(
            select(
                DocumentChunk.id,
                DocumentChunk.page_start,
                DocumentChunk.page_end,
                Document.filename,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(DocumentChunk.organization_id == organization_id)
        ).all()
        self._chunks = [
            {
                "id": r.id,
                "stem": _stem(r.filename),
                "page_start": r.page_start,
                "page_end": r.page_end,
            }
            for r in rows
        ]
        self.corpus_size = len(self._chunks)

    @staticmethod
    def _matches(chunk: dict, question: EvalQuestion) -> bool:
        expected = {d.lower() for d in question.expected_documents}
        if chunk["stem"] not in expected:
            return False
        if not question.expected_pages:
            return True
        return any(
            chunk["page_start"] <= page <= chunk["page_end"] for page in question.expected_pages
        )

    def relevant_ids(self, question: EvalQuestion) -> set[str]:
        return {c["id"] for c in self._chunks if self._matches(c, question)}

    def total_relevant(self, question: EvalQuestion) -> int:
        return len(self.relevant_ids(question))

    def relevance_vector(self, question: EvalQuestion, retrieved_chunk_ids: list[str]) -> list[int]:
        relevant = self.relevant_ids(question)
        return [1 if chunk_id in relevant else 0 for chunk_id in retrieved_chunk_ids]


# ---------------------------------------------------------------- multi-turn

DEFAULT_CONVERSATIONS = PROJECT_ROOT / "evaluation" / "datasets" / "conversations.json"


@dataclass(slots=True)
class ConversationTurn:
    question: str
    expected_documents: list[str] = field(default_factory=list)
    expected_pages: list[int] = field(default_factory=list)
    answer_contains: list[str] = field(default_factory=list)

    # True when the question cannot be resolved without the preceding turns
    # ("and for directors?"). `resolved_question` is the fully specified form
    # a query rewriter would produce, used as the achievable ceiling.
    depends_on_history: bool = False
    resolved_question: str = ""
    # "keyword"  - still names something discriminating ("And Castellan Freight?")
    # "referent" - carries no discriminating term at all ("What service level
    #              does it require?"); only the pronoun separates the
    #              candidates, so retrieval cannot resolve it unaided.
    followup_kind: str = ""

    def as_question(self, question_id: str, *, resolved: bool = False) -> EvalQuestion:
        """Adapt a turn to the single-turn shape so RelevanceJudge can score it."""
        return EvalQuestion(
            id=question_id,
            question=self.resolved_question if resolved else self.question,
            family="followup" if self.depends_on_history else "self-contained",
            expected_documents=self.expected_documents,
            expected_pages=self.expected_pages,
            answer_contains=self.answer_contains,
        )


@dataclass(slots=True)
class Conversation:
    id: str
    title: str
    turns: list[ConversationTurn]


@dataclass(slots=True)
class ConversationSet:
    name: str
    conversations: list[Conversation]
    notes: list[str] = field(default_factory=list)

    @property
    def turn_count(self) -> int:
        return sum(len(c.turns) for c in self.conversations)

    @property
    def followup_turns(self) -> int:
        return sum(1 for c in self.conversations for t in c.turns if t.depends_on_history)

    def followups_of_kind(self, kind: str) -> int:
        return sum(
            1
            for c in self.conversations
            for t in c.turns
            if t.depends_on_history and t.followup_kind == kind
        )

    @property
    def self_contained_turns(self) -> int:
        return self.turn_count - self.followup_turns


def load_conversations(path: Path | str | None = None) -> ConversationSet:
    source = Path(path) if path else DEFAULT_CONVERSATIONS
    if not source.exists():
        raise FileNotFoundError(f"Conversation set not found at {source}.")
    payload = json.loads(source.read_text(encoding="utf-8"))

    conversations = []
    for item in payload["conversations"]:
        turns = [
            ConversationTurn(
                question=turn["question"],
                expected_documents=turn.get("expected_documents", []),
                expected_pages=turn.get("expected_pages", []) or [],
                answer_contains=turn.get("answer_contains", []) or [],
                depends_on_history=turn.get("depends_on_history", False),
                resolved_question=turn.get("resolved_question", ""),
                followup_kind=turn.get("followup_kind", ""),
            )
            for turn in item["turns"]
        ]
        for index, turn in enumerate(turns):
            if turn.depends_on_history:
                if not turn.resolved_question:
                    raise ValueError(
                        f"{item['id']} turn {index}: depends_on_history needs a resolved_question"
                    )
                if index == 0:
                    raise ValueError(
                        f"{item['id']} turn 0 cannot depend on history - nothing precedes it"
                    )
        conversations.append(
            Conversation(id=item["id"], title=item.get("title", item["id"]), turns=turns)
        )

    return ConversationSet(
        name=payload.get("name", source.stem),
        conversations=conversations,
        notes=payload.get("notes", []),
    )
