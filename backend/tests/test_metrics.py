"""Evaluation metrics.

Expected values are worked out by hand in the comments rather than taken from
a reference implementation. These metrics decide every number the project
publishes, so a silent error here would make the whole evaluation wrong while
still looking plausible.
"""

from __future__ import annotations

import math

import pytest

from app.evaluation.metrics import (
    Aggregate,
    RetrievalScores,
    dcg_at_k,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class TestPrecision:
    def test_all_relevant(self):
        assert precision_at_k([1, 1, 1], 3) == 1.0

    def test_none_relevant(self):
        assert precision_at_k([0, 0, 0], 3) == 0.0

    def test_partial(self):
        # 2 relevant in the top 3 -> 2/3
        assert precision_at_k([1, 0, 1], 3) == pytest.approx(2 / 3)

    def test_denominator_is_k_not_result_count(self):
        """Returning 2 results for k=5 must score 2/5, not 2/2.

        Thin results are a real cost - the model sees less context - so the
        metric must not reward them by shrinking its own denominator.
        """
        assert precision_at_k([1, 1], 5) == pytest.approx(0.4)

    def test_zero_k(self):
        assert precision_at_k([1, 1], 0) == 0.0


class TestRecall:
    def test_finds_all(self):
        assert recall_at_k([1, 1, 0], total_relevant=2, k=3) == 1.0

    def test_finds_half(self):
        assert recall_at_k([1, 0, 0], total_relevant=2, k=3) == 0.5

    def test_uses_corpus_total_not_retrieved_total(self):
        # 1 found in the top 3, but 4 exist in the corpus -> 0.25
        assert recall_at_k([1, 0, 0], total_relevant=4, k=3) == 0.25

    def test_no_relevant_documents_exist(self):
        assert recall_at_k([0], total_relevant=0, k=3) == 0.0

    def test_cannot_exceed_one(self):
        assert recall_at_k([1, 1, 1], total_relevant=2, k=3) == 1.0


class TestReciprocalRank:
    @pytest.mark.parametrize(
        "relevance,expected",
        [([1, 0, 0], 1.0), ([0, 1, 0], 0.5), ([0, 0, 1], 1 / 3), ([0, 0, 0], 0.0)],
    )
    def test_first_hit_position(self, relevance, expected):
        assert reciprocal_rank(relevance) == pytest.approx(expected)


class TestNdcg:
    def test_dcg_applies_log2_discount(self):
        # rank 1 -> 1/log2(2) = 1.0 ; rank 2 -> 1/log2(3) = 0.63093
        assert dcg_at_k([1, 1], 2) == pytest.approx(1 + 1 / math.log2(3))

    def test_perfect_ordering_scores_one(self):
        assert ndcg_at_k([1, 1, 0], total_relevant=2, k=3) == pytest.approx(1.0)

    def test_known_value(self):
        # relevance [1,0,1], 2 relevant in corpus, k=3
        #   DCG   = 1/log2(2) + 0 + 1/log2(4) = 1 + 0.5          = 1.5
        #   IDEAL = 1/log2(2) + 1/log2(3)     = 1 + 0.63093      = 1.63093
        #   nDCG  = 1.5 / 1.630930                               = 0.9197208
        assert ndcg_at_k([1, 0, 1], total_relevant=2, k=3) == pytest.approx(0.9197208, abs=1e-6)

    def test_ranking_order_matters(self):
        """Same hits, better order must score strictly higher."""
        good = ndcg_at_k([1, 1, 0, 0], total_relevant=2, k=4)
        bad = ndcg_at_k([0, 0, 1, 1], total_relevant=2, k=4)
        assert good > bad

    def test_normalised_against_corpus_not_output(self):
        # Only 1 of 4 relevant chunks retrieved: must be penalised, not graded
        # against its own weak output.
        assert ndcg_at_k([1, 0, 0], total_relevant=4, k=3) < 0.5

    def test_no_relevant_documents(self):
        assert ndcg_at_k([0, 0], total_relevant=0, k=2) == 0.0


class TestHit:
    def test_hit_within_k(self):
        assert hit_at_k([0, 0, 1], 3) == 1.0

    def test_miss_outside_k(self):
        assert hit_at_k([0, 0, 1], 2) == 0.0


class TestRetrievalScores:
    def test_perfect_retrieval(self):
        scores = RetrievalScores.compute([1, 1, 1, 1, 1], total_relevant=5).as_dict()
        assert scores["P@1"] == 1.0
        assert scores["MRR"] == 1.0
        assert scores["R@5"] == 1.0
        assert scores["nDCG@5"] == pytest.approx(1.0)

    def test_complete_miss(self):
        scores = RetrievalScores.compute([0, 0, 0], total_relevant=3).as_dict()
        assert all(value == 0.0 for value in scores.values())


class TestAggregate:
    def test_means_over_questions(self):
        aggregate = Aggregate()
        aggregate.add({"MRR": 1.0})
        aggregate.add({"MRR": 0.0})
        aggregate.add({"MRR": 0.5})
        assert aggregate.count == 3
        assert aggregate.means()["MRR"] == pytest.approx(0.5)

    def test_empty_aggregate_is_zero_not_a_crash(self):
        assert Aggregate().means() == {}
