"""Retrieval and answer metrics.

Implemented from their definitions rather than pulled from a library, because
the exact variant matters when you publish a number. Where a metric has more
than one common form, the one used here is stated.

All retrieval metrics take `relevance`: a list of 0/1 flags in rank order,
where position 0 is the top-ranked chunk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def precision_at_k(relevance: list[int], k: int) -> float:
    """Fraction of the top k that are relevant.

    Denominator is k, not len(relevance). Returning fewer than k results is a
    real cost - it means the context the model sees is thinner - so it should
    not be rewarded by shrinking the denominator.
    """
    if k <= 0:
        return 0.0
    return sum(relevance[:k]) / k


def recall_at_k(relevance: list[int], total_relevant: int, k: int) -> float:
    """Fraction of all relevant chunks in the corpus found in the top k.

    Needs the true total from the corpus, not just what was retrieved -
    otherwise every system scores 1.0 and the metric says nothing.
    """
    if total_relevant <= 0:
        return 0.0
    return min(1.0, sum(relevance[:k]) / total_relevant)


def reciprocal_rank(relevance: list[int]) -> float:
    """1 / rank of the first relevant result, or 0 if there is none."""
    for index, flag in enumerate(relevance, start=1):
        if flag:
            return 1.0 / index
    return 0.0


def hit_at_k(relevance: list[int], k: int) -> float:
    """1.0 if any of the top k is relevant. The blunt 'did it work at all'."""
    return 1.0 if any(relevance[:k]) else 0.0


def dcg_at_k(relevance: list[int], k: int) -> float:
    """Discounted cumulative gain with binary gains and log2(rank+1) discount."""
    return sum(flag / math.log2(index + 1) for index, flag in enumerate(relevance[:k], start=1))


def ndcg_at_k(relevance: list[int], total_relevant: int, k: int) -> float:
    """DCG normalised by the best achievable ordering.

    The ideal list puts min(total_relevant, k) relevant chunks first. Using the
    corpus total rather than the retrieved count means a system that failed to
    retrieve relevant chunks is penalised instead of being graded against its
    own weak output.
    """
    ideal_hits = min(total_relevant, k)
    if ideal_hits <= 0:
        return 0.0
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg_at_k(relevance, k) / ideal if ideal else 0.0


@dataclass(slots=True)
class RetrievalScores:
    precision_at_1: float = 0.0
    precision_at_3: float = 0.0
    precision_at_5: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    ndcg_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    hit_at_3: float = 0.0

    @classmethod
    def compute(cls, relevance: list[int], total_relevant: int) -> RetrievalScores:
        return cls(
            precision_at_1=precision_at_k(relevance, 1),
            precision_at_3=precision_at_k(relevance, 3),
            precision_at_5=precision_at_k(relevance, 5),
            recall_at_5=recall_at_k(relevance, total_relevant, 5),
            recall_at_10=recall_at_k(relevance, total_relevant, 10),
            mrr=reciprocal_rank(relevance),
            ndcg_at_5=ndcg_at_k(relevance, total_relevant, 5),
            ndcg_at_10=ndcg_at_k(relevance, total_relevant, 10),
            hit_at_3=hit_at_k(relevance, 3),
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "P@1": self.precision_at_1,
            "P@3": self.precision_at_3,
            "P@5": self.precision_at_5,
            "R@5": self.recall_at_5,
            "R@10": self.recall_at_10,
            "MRR": self.mrr,
            "nDCG@5": self.ndcg_at_5,
            "nDCG@10": self.ndcg_at_10,
            "Hit@3": self.hit_at_3,
        }


@dataclass(slots=True)
class AnswerScores:
    """Answer-level quality.

    `faithfulness` here is a *structural* check, not a model-graded one: does
    every citation in the answer point at a document the ground truth says is
    relevant, and does the answer carry citations at all. It cannot detect a
    claim that is subtly wrong while citing a correct document. A full
    faithfulness evaluation needs either human judgement or an LLM judge;
    calling this one "faithfulness" without that caveat would overstate it.
    """

    answered: float = 0.0
    answer_correct: float = 0.0
    citation_precision: float = 0.0
    cited_expected_document: float = 0.0
    refused_correctly: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "Answered": self.answered,
            "Correct": self.answer_correct,
            "CitePrec": self.citation_precision,
            "CiteDoc": self.cited_expected_document,
            "Refused": self.refused_correctly,
        }


@dataclass
class Aggregate:
    """Mean of a metric across questions, with the sample size kept."""

    sums: dict[str, float] = field(default_factory=dict)
    count: int = 0

    def add(self, values: dict[str, float]) -> None:
        for key, value in values.items():
            self.sums[key] = self.sums.get(key, 0.0) + value
        self.count += 1

    def means(self) -> dict[str, float]:
        if not self.count:
            return dict.fromkeys(self.sums, 0.0)
        return {key: total / self.count for key, total in self.sums.items()}


@dataclass(slots=True)
class ConversationScores:
    """Multi-turn quality.

    Two independent things, kept separate because they have different causes
    and different fixes.

    **Stability** answers: does an earlier turn corrupt a later one? A
    self-contained question has one right answer whether asked cold or after
    three unrelated turns. Anything less than 1.0 means conversation state is
    leaking into a place it should not reach. `AnswerStable` is exact text
    equality, which is meaningful for the deterministic extractive provider
    and too strict for a sampling model; `CiteStable` compares the set of
    cited documents and is the metric to read with a hosted LLM.

    **Follow-up resolution** answers: can an elliptical question be answered
    at all? `FollowUpMRR` is retrieval on the question as asked ("and for
    directors?"); `ResolvedMRR` is retrieval on the fully specified form a
    query rewriter would produce. `ReferentGap` is the difference, and is the
    measured value of query rewriting - a feature this platform does not have.
    """

    answer_stable: float = 0.0
    citations_stable: float = 0.0
    self_contained_mrr: float = 0.0
    self_contained_correct: float = 0.0
    followup_mrr: float = 0.0
    followup_resolved_mrr: float = 0.0
    followup_correct: float = 0.0
    # Split by how much the question gives away on its own. Averaging the two
    # together hides the case query rewriting actually exists to fix.
    keyword_followup_mrr: float = 0.0
    referent_followup_mrr: float = 0.0
    referent_resolved_mrr: float = 0.0

    @property
    def referent_gap(self) -> float:
        """Retrieval quality lost to unresolved referents, over all follow-ups."""
        return self.followup_resolved_mrr - self.followup_mrr

    @property
    def hard_referent_gap(self) -> float:
        """The same, over referent-only follow-ups.

        This is the number that matters. A keyword follow-up often retrieves
        correctly by accident, which flatters the combined figure.
        """
        return self.referent_resolved_mrr - self.referent_followup_mrr

    def as_dict(self) -> dict[str, float]:
        return {
            "AnswerStable": self.answer_stable,
            "CiteStable": self.citations_stable,
            "SelfMRR": self.self_contained_mrr,
            "SelfCorrect": self.self_contained_correct,
            "FollowUpMRR": self.followup_mrr,
            "ResolvedMRR": self.followup_resolved_mrr,
            "KeywordMRR": self.keyword_followup_mrr,
            "ReferentMRR": self.referent_followup_mrr,
            "ReferentGap": self.hard_referent_gap,
        }
