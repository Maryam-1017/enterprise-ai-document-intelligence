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

from app.evaluation.dataset import (
    ConversationSet,
    EvalQuestion,
    QuestionSet,
    RelevanceJudge,
)
from app.evaluation.metrics import (
    Aggregate,
    AnswerScores,
    ConversationScores,
    RetrievalScores,
)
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


def _cited_documents(result) -> frozenset[str]:
    """Which documents an answer cited, order-independent."""
    return frozenset(c.document_title.lower() for c in result.citations)


@dataclass(slots=True)
class TurnOutcome:
    conversation_id: str
    turn_index: int
    question: str
    depends_on_history: bool
    followup_kind: str = ""
    retrieval: dict[str, float] = field(default_factory=dict)
    resolved_retrieval: dict[str, float] = field(default_factory=dict)
    answer_stable: float | None = None
    citations_stable: float | None = None
    answer_correct: float = 0.0


@dataclass(slots=True)
class ArmResult:
    arm: Arm
    retrieval: dict[str, float] = field(default_factory=dict)
    retrieval_by_family: dict[str, dict[str, float]] = field(default_factory=dict)
    answer: dict[str, float] = field(default_factory=dict)
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    outcomes: list[QuestionOutcome] = field(default_factory=list)
    conversation: dict[str, float] = field(default_factory=dict)
    turn_outcomes: list[TurnOutcome] = field(default_factory=list)
    failed: str = ""


class EvaluationRunner:
    def __init__(
        self,
        db: Session,
        *,
        organization_id: str,
        question_set: QuestionSet,
        score_answers: bool = True,
        conversation_set: ConversationSet | None = None,
    ) -> None:
        self.db = db
        self.organization_id = organization_id
        self.questions = question_set
        self.conversations = conversation_set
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

    # ----------------------------------------------------------- multi-turn

    def run_conversations(
        self, retriever: Retriever, engine: RAGEngine
    ) -> tuple[dict[str, float], list[TurnOutcome]]:
        """Replay each conversation in order, measuring two distinct things.

        For every turn, retrieval is scored on the question exactly as a user
        would type it. Then:

        * A **self-contained** turn is additionally answered a second time
          with no history at all. The two answers must match - that is the
          stability check, and it is the regression test for conversation
          state leaking into answer scoring.
        * A **follow-up** turn is additionally retrieved for using its
          resolved form. The difference between the two is what an unresolved
          referent costs, and therefore what query rewriting would buy.

        History accumulates exactly as the chat API builds it, so this
        exercises the real code path rather than a simulation of it.
        """
        if self.conversations is None:
            return {}, []

        stability = Aggregate()
        self_contained = Aggregate()
        followups = Aggregate()
        by_kind: dict[str, Aggregate] = {}
        outcomes: list[TurnOutcome] = []

        for conversation in self.conversations.conversations:
            history: list[tuple[str, str]] = []

            for index, turn in enumerate(conversation.turns):
                question_id = f"{conversation.id}.{index}"
                as_question = turn.as_question(question_id)

                chunks, _ = self._retrieve(retriever, Arm(key="", label=""), as_question)
                relevance = self.judge.relevance_vector(
                    as_question, [c.chunk_id for c in chunks]
                )
                scores = RetrievalScores.compute(
                    relevance, self.judge.total_relevant(as_question)
                ).as_dict()

                outcome = TurnOutcome(
                    conversation_id=conversation.id,
                    turn_index=index,
                    question=turn.question,
                    depends_on_history=turn.depends_on_history,
                    followup_kind=turn.followup_kind,
                    retrieval=scores,
                )

                # The answer the user actually gets, with the conversation so far.
                with_history = engine.answer(
                    self.db,
                    organization_id=self.organization_id,
                    question=turn.question,
                    history=history,
                )
                answer_text = with_history.answer.lower()
                outcome.answer_correct = (
                    1.0
                    if turn.answer_contains
                    and all(token.lower() in answer_text for token in turn.answer_contains)
                    else 0.0
                )

                if turn.depends_on_history:
                    resolved = turn.as_question(question_id, resolved=True)
                    resolved_chunks, _ = self._retrieve(
                        retriever, Arm(key="", label=""), resolved
                    )
                    resolved_relevance = self.judge.relevance_vector(
                        resolved, [c.chunk_id for c in resolved_chunks]
                    )
                    outcome.resolved_retrieval = RetrievalScores.compute(
                        resolved_relevance, self.judge.total_relevant(resolved)
                    ).as_dict()
                    pair = {
                        "FollowUpMRR": scores["MRR"],
                        "ResolvedMRR": outcome.resolved_retrieval["MRR"],
                        "FollowUpCorrect": outcome.answer_correct,
                    }
                    followups.add(pair)
                    by_kind.setdefault(turn.followup_kind or "keyword", Aggregate()).add(pair)
                else:
                    self_contained.add(
                        {"SelfMRR": scores["MRR"], "SelfCorrect": outcome.answer_correct}
                    )
                    # Stability only means something once there is history to
                    # interfere; the first turn is its own control.
                    if index > 0:
                        standalone = engine.answer(
                            self.db,
                            organization_id=self.organization_id,
                            question=turn.question,
                            history=[],
                        )
                        outcome.answer_stable = (
                            1.0 if standalone.answer == with_history.answer else 0.0
                        )
                        outcome.citations_stable = (
                            1.0
                            if _cited_documents(standalone) == _cited_documents(with_history)
                            else 0.0
                        )
                        stability.add(
                            {
                                "AnswerStable": outcome.answer_stable,
                                "CiteStable": outcome.citations_stable,
                            }
                        )

                outcomes.append(outcome)
                history.append(("user", turn.question))
                history.append(("assistant", with_history.answer))

        stability_means = stability.means()
        self_means = self_contained.means()
        followup_means = followups.means()
        keyword_means = by_kind.get("keyword", Aggregate()).means()
        referent_means = by_kind.get("referent", Aggregate()).means()

        scores = ConversationScores(
            answer_stable=stability_means.get("AnswerStable", 0.0),
            citations_stable=stability_means.get("CiteStable", 0.0),
            self_contained_mrr=self_means.get("SelfMRR", 0.0),
            self_contained_correct=self_means.get("SelfCorrect", 0.0),
            followup_mrr=followup_means.get("FollowUpMRR", 0.0),
            followup_resolved_mrr=followup_means.get("ResolvedMRR", 0.0),
            followup_correct=followup_means.get("FollowUpCorrect", 0.0),
            keyword_followup_mrr=keyword_means.get("FollowUpMRR", 0.0),
            referent_followup_mrr=referent_means.get("FollowUpMRR", 0.0),
            referent_resolved_mrr=referent_means.get("ResolvedMRR", 0.0),
        )
        return scores.as_dict(), outcomes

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

        # Multi-turn needs an engine: stability is a property of the answer,
        # not of retrieval alone.
        if self.conversations is not None and engine is not None:
            result.conversation, result.turn_outcomes = self.run_conversations(
                retriever, engine
            )

        return result

    def run(self, arms: list[Arm]) -> list[ArmResult]:
        results = []
        for arm in arms:
            logger.info("Running arm: %s", arm.label)
            results.append(self.run_arm(arm))
        return results
