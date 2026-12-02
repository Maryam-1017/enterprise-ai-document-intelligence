"""Runs the comparison arms and scores them.

Each arm is the same pipeline with one stage changed, so a difference in the
numbers is attributable to that stage rather than to a pile of simultaneous
changes. Arms share one indexed corpus and one process, so differences are not
confounded by re-indexing or by a different machine state either.

Answer-level scoring runs through the real RAG engine. With the built-in
extractive provider that is deterministic and grounded by construction, which
makes it a clean control: a change in answer quality between arms is caused by
retrieval, not by model sampling.
"""

from __future__ import annotations

import logging
import statistics
import time
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.evaluation.dataset import EvalQuestion, QuestionSet, RelevanceJudge
from app.evaluation.metrics import Aggregate, AnswerScores, RetrievalScores
from app.rag.engine import RAGEngine
from app.rag.retriever import Retriever
from app.reranking.base import NoopReranker
from app.reranking.registry import build_reranker

logger = logging.getLogger(__name__)

# Retrieval depth used for scoring. Fixed across arms so the metrics compare
# like with like.
EVAL_TOP_K = 10


@dataclass(slots=True)
class Arm:
    """One configuration under test."""

    key: str
    label: str
    strategy: str = "vector"
    fusion: str = "rrf"
    reranker: str = "none"
    description: str = ""

    def build_retriever(self, reranker_cache: dict) -> Retriever:
        if self.reranker not in reranker_cache:
            reranker_cache[self.reranker] = (
                NoopReranker() if self.reranker == "none" else build_reranker(self.reranker)
            )
        return Retriever(
            top_k=EVAL_TOP_K,
            strategy=self.strategy,
            fusion=self.fusion,
            reranker=reranker_cache[self.reranker],
        )


def default_arms(*, include_cross_encoder: bool) -> list[Arm]:
    arms = [
        Arm(
            key="vector",
            label="Vector only",
            strategy="vector",
            description="Dense search alone. The Stage 1 baseline.",
        ),
        Arm(
            key="bm25",
            label="BM25 only",
            strategy="hybrid",
            fusion="lexical_only",
            description="Lexical search alone, for attribution.",
        ),
        Arm(
            key="hybrid_rrf",
            label="Hybrid (RRF)",
            strategy="hybrid",
            fusion="rrf",
            description="Dense + BM25 fused by reciprocal rank.",
        ),
        Arm(
            key="hybrid_weighted",
            label="Hybrid (weighted)",
            strategy="hybrid",
            fusion="weighted",
            description="Dense + BM25 fused by min-max normalised score.",
        ),
        Arm(
            key="hybrid_lexrerank",
            label="Hybrid + proximity rerank",
            strategy="hybrid",
            fusion="rrf",
            reranker="lexical",
            description="RRF then the built-in proximity heuristic.",
        ),
    ]
    if include_cross_encoder:
        arms.append(
            Arm(
                key="hybrid_crossencoder",
                label="Hybrid + cross-encoder",
                strategy="hybrid",
                fusion="rrf",
                reranker="cross-encoder",
                description="RRF then a trained cross-encoder reranker.",
            )
        )
    return arms


@dataclass(slots=True)
class QuestionOutcome:
    question_id: str
    family: str
    retrieval: dict[str, float] = field(default_factory=dict)
    answer: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    total_relevant: int = 0
    top_document: str = ""


@dataclass(slots=True)
class ArmResult:
    arm: Arm
    retrieval: dict[str, float] = field(default_factory=dict)
    retrieval_by_family: dict[str, dict[str, float]] = field(default_factory=dict)
    answer: dict[str, float] = field(default_factory=dict)
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    outcomes: list[QuestionOutcome] = field(default_factory=list)
    failed: str = ""


class EvaluationRunner:
    def __init__(
        self,
        db: Session,
        *,
        organization_id: str,
        question_set: QuestionSet,
        score_answers: bool = True,
    ) -> None:
        self.db = db
        self.organization_id = organization_id
        self.questions = question_set
        self.score_answers = score_answers
        self.judge = RelevanceJudge(db, organization_id)
        self._reranker_cache: dict = {}

    # ------------------------------------------------------------ retrieval

    def _retrieve(self, retriever: Retriever, arm: Arm, question: EvalQuestion):
        """Run one retrieval, honouring the BM25-only arm.

        'lexical_only' is not a fusion strategy the product exposes; it exists
        so the harness can measure BM25 on its own and attribute hybrid's gain
        (or loss) to the right signal.
        """
        if arm.fusion == "lexical_only":
            from app.rag.lexical import get_lexical_store

            started = time.perf_counter()
            chunks = get_lexical_store().search(
                self.db,
                organization_id=self.organization_id,
                query=question.question,
                top_k=EVAL_TOP_K,
            )
            elapsed = (time.perf_counter() - started) * 1000
            return chunks, elapsed

        started = time.perf_counter()
        result = retriever.retrieve(
            self.db,
            organization_id=self.organization_id,
            query=question.question,
            top_k=EVAL_TOP_K,
        )
        return result.chunks, (time.perf_counter() - started) * 1000

    # --------------------------------------------------------------- answers

    def _score_answer(self, engine: RAGEngine, question: EvalQuestion) -> dict[str, float]:
        result = engine.answer(
            self.db,
            organization_id=self.organization_id,
            question=question.question,
        )
        answer_text = result.answer.lower()
        has_citations = bool(result.citations)

        if question.unanswerable:
            # Correct behaviour is to decline. Any citation at all means it
            # found "support" for something the corpus does not cover.
            refused = 0.0 if has_citations else 1.0
            return AnswerScores(
                answered=1.0 if has_citations else 0.0,
                refused_correctly=refused,
            ).as_dict()

        expected = {d.lower() for d in question.expected_documents}
        cited_stems = [
            c.document_title.rsplit(".", 1)[0].lower() for c in result.citations
        ]
        correct_citations = sum(1 for stem in cited_stems if stem in expected)

        contains = (
            all(token.lower() in answer_text for token in question.answer_contains)
            if question.answer_contains
            else 0.0
        )

        return AnswerScores(
            answered=1.0 if has_citations else 0.0,
            answer_correct=1.0 if contains else 0.0,
            citation_precision=(correct_citations / len(cited_stems)) if cited_stems else 0.0,
            cited_expected_document=1.0 if correct_citations else 0.0,
            refused_correctly=0.0,
        ).as_dict()

    # ------------------------------------------------------------------ run

    def run_arm(self, arm: Arm) -> ArmResult:
        result = ArmResult(arm=arm)
        try:
            retriever = arm.build_retriever(self._reranker_cache)
        except Exception as exc:
            result.failed = str(exc)
            logger.warning("Arm %s unavailable: %s", arm.key, exc)
            return result

        engine = RAGEngine(retriever) if self.score_answers else None

        overall = Aggregate()
        by_family: dict[str, Aggregate] = {}
        answers = Aggregate()
        unanswerable_scores = Aggregate()
        latencies: list[float] = []

        for question in self.questions.questions:
            if question.unanswerable:
                if engine is not None:
                    unanswerable_scores.add(self._score_answer(engine, question))
                continue

            chunks, elapsed = self._retrieve(retriever, arm, question)
            latencies.append(elapsed)

            relevance = self.judge.relevance_vector(question, [c.chunk_id for c in chunks])
            total_relevant = self.judge.total_relevant(question)
            scores = RetrievalScores.compute(relevance, total_relevant).as_dict()

            overall.add(scores)
            by_family.setdefault(question.family, Aggregate()).add(scores)

            answer_scores: dict[str, float] = {}
            if engine is not None:
                answer_scores = self._score_answer(engine, question)
                answers.add(answer_scores)

            result.outcomes.append(
                QuestionOutcome(
                    question_id=question.id,
                    family=question.family,
                    retrieval=scores,
                    answer=answer_scores,
                    latency_ms=elapsed,
                    total_relevant=total_relevant,
                    top_document=chunks[0].document_title if chunks else "",
                )
            )

        result.retrieval = overall.means()
        result.retrieval_by_family = {k: v.means() for k, v in by_family.items()}

        if engine is not None:
            merged = answers.means()
            # Refusal is only meaningful on the unanswerable questions, so it
            # is averaged over those rather than diluted across the whole set.
            merged["Refused"] = unanswerable_scores.means().get("Refused", 0.0)
            result.answer = merged

        if latencies:
            ordered = sorted(latencies)
            result.latency_p50_ms = statistics.median(ordered)
            index = max(0, int(len(ordered) * 0.95) - 1)
            result.latency_p95_ms = ordered[index]

        return result

    def run(self, arms: list[Arm]) -> list[ArmResult]:
        results = []
        for arm in arms:
            logger.info("Running arm: %s", arm.label)
            results.append(self.run_arm(arm))
        return results
