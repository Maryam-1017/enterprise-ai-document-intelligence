"""BM25 lexical search, rank fusion and reranking."""

from __future__ import annotations

import pytest

from app.rag.fusion import RRF_K, reciprocal_rank_fusion, weighted_fusion
from app.rag.lexical import Bm25Index, tokenize
from app.rag.vector_store import ScoredChunk
from app.reranking.base import NoopReranker
from app.reranking.lexical import LexicalReranker

CONTRACT_A = """\
SERVICE AGREEMENT - HARROW LOGISTICS
The Client shall pay a fixed monthly fee of 18,500 euros, invoiced in arrears.
The Supplier shall maintain a delivery success rate of at least 98.5 percent.
"""

CONTRACT_B = """\
SERVICE AGREEMENT - CASTELLAN FREIGHT
The Client shall pay a fixed monthly fee of 22,750 euros, invoiced in arrears.
The Supplier shall maintain a delivery success rate of at least 99.2 percent.
"""

POLICY = """\
Annual leave entitlement is 25 days per calendar year for permanent employees.
Leave requests must be submitted at least 14 days in advance.
"""


def chunk(chunk_id: str, content: str = "x", score: float = 0.0, document_id: str = "d1"):
    return ScoredChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_title="doc",
        content=content,
        page_start=1,
        page_end=1,
        section="",
        score=score,
    )


class TestTokenizer:
    def test_lowercases_and_splits(self):
        assert tokenize("Annual Leave Policy") == ["annual", "leave", "policy"]

    def test_keeps_identifiers_intact(self):
        """The whole point of BM25 here is exact tokens like these."""
        assert "e-1004" in tokenize("What is employee E-1004 doing?")
        assert "98.5" in tokenize("a rate of 98.5 percent")
        assert "inv-2024-0871" in tokenize("invoice INV-2024-0871 is overdue")

    def test_drops_stopwords_and_single_characters(self):
        tokens = tokenize("What is the a b leave")
        assert "the" not in tokens
        assert "is" not in tokens
        assert "leave" in tokens

    def test_keeps_thousands_separators_but_strips_trailing_punctuation(self):
        # "18,500" must survive as one rare token; the trailing stop goes.
        assert tokenize("the fee is 18,500.") == ["fee", "18,500"]


class TestBm25Index:
    def _index(self):
        return Bm25Index.build(
            [("a", CONTRACT_A), ("b", CONTRACT_B), ("c", POLICY)],
            fingerprint=(3, "t"),
        )

    def test_builds_over_all_chunks(self):
        index = self._index()
        assert index.size == 3
        assert index.average_length > 0

    def test_rare_term_discriminates_between_near_duplicates(self):
        """The two contracts are near-identical; the supplier name decides."""
        index = self._index()
        scores = index.search("Harrow Logistics monthly fee")
        assert scores
        assert max(scores, key=scores.get) == "a"

    def test_exact_number_finds_the_right_contract(self):
        index = self._index()
        scores = index.search("99.2 percent delivery")
        assert max(scores, key=scores.get) == "b"

    def test_unrelated_query_returns_nothing(self):
        index = self._index()
        assert index.search("quantum chromodynamics telescope") == {}

    def test_empty_query_returns_nothing(self):
        assert self._index().search("") == {}

    def test_empty_index_is_safe(self):
        assert Bm25Index.build([], fingerprint=(0, "")).search("anything") == {}

    def test_idf_is_never_negative(self):
        """A term in every document must contribute ~0, not a negative score.

        The classic BM25 IDF goes negative above 50% document frequency, which
        can rank a chunk below one that does not contain the term at all.
        """
        index = Bm25Index.build(
            [("a", "shared term here"), ("b", "shared term there"), ("c", "shared term everywhere")],
            fingerprint=(3, "t"),
        )
        assert all(score >= 0 for score in index.search("shared").values())


class TestReciprocalRankFusion:
    def test_known_values(self):
        # vector [A, B], lexical [B, C], k = 60
        #   A = 1/61                 = 0.016393
        #   B = 1/62 + 1/61          = 0.032522   <- agreed by both
        #   C = 1/62                 = 0.016129
        fused = reciprocal_rank_fusion([chunk("A"), chunk("B")], [chunk("B"), chunk("C")])
        assert [c.chunk_id for c in fused] == ["B", "A", "C"]
        by_id = {c.chunk_id: c.fused_score for c in fused}
        assert by_id["B"] == pytest.approx(1 / 62 + 1 / 61)
        assert by_id["A"] == pytest.approx(1 / 61)

    def test_agreement_between_signals_wins(self):
        """A chunk ranked 2nd by both beats one ranked 1st by only one."""
        fused = reciprocal_rank_fusion(
            [chunk("top_vector"), chunk("agreed")],
            [chunk("top_lexical"), chunk("agreed")],
        )
        assert fused[0].chunk_id == "agreed"

    def test_records_source_ranks(self):
        fused = reciprocal_rank_fusion([chunk("A")], [chunk("A")])
        assert fused[0].vector_rank == 1
        assert fused[0].lexical_rank == 1

    def test_merges_signals_onto_one_chunk(self):
        vector = chunk("A")
        vector.vector_score = 0.8
        lexical = chunk("A")
        lexical.lexical_score = 4.2
        fused = reciprocal_rank_fusion([vector], [lexical])
        assert len(fused) == 1
        assert fused[0].vector_score == 0.8
        assert fused[0].lexical_score == 4.2

    def test_survives_one_empty_list(self):
        assert [c.chunk_id for c in reciprocal_rank_fusion([chunk("A")], [])] == ["A"]
        assert [c.chunk_id for c in reciprocal_rank_fusion([], [chunk("B")])] == ["B"]

    def test_both_empty(self):
        assert reciprocal_rank_fusion([], []) == []

    def test_weighting_shifts_the_result(self):
        fused = reciprocal_rank_fusion(
            [chunk("V")], [chunk("L")], vector_weight=5.0, lexical_weight=1.0
        )
        assert fused[0].chunk_id == "V"

    def test_k_controls_rank_sensitivity(self):
        """A small k exaggerates the gap between rank 1 and rank 2."""
        tight = reciprocal_rank_fusion([chunk("A"), chunk("B")], [], k=1)
        wide = reciprocal_rank_fusion([chunk("A"), chunk("B")], [], k=1000)
        tight_gap = tight[0].fused_score - tight[1].fused_score
        wide_gap = wide[0].fused_score - wide[1].fused_score
        assert tight_gap > wide_gap
        assert RRF_K == 60


class TestWeightedFusion:
    def test_normalises_incomparable_scales(self):
        """BM25 scores in the tens must not swamp cosines below 1."""
        vector = [chunk("V1", score=0.9), chunk("V2", score=0.1)]
        lexical = [chunk("L1", score=42.0), chunk("L2", score=3.0)]
        fused = weighted_fusion(vector, lexical)
        # Each list's best is normalised to 1.0, so the two leaders tie at
        # 0.5 and neither scale dominates.
        assert {fused[0].chunk_id, fused[1].chunk_id} == {"V1", "L1"}

    def test_identical_scores_do_not_produce_nan(self):
        fused = weighted_fusion([chunk("A", score=0.5), chunk("B", score=0.5)], [])
        assert all(c.fused_score == c.fused_score for c in fused)  # NaN != NaN


class TestProximityReranker:
    def test_exact_phrase_beats_scattered_terms(self):
        scattered = chunk(
            "scattered",
            "The notice applies here. Separately, a period of grace is described at length.",
        )
        phrase = chunk("phrase", "The standard notice period is 30 days for all staff.")
        ranked = LexicalReranker().rerank("notice period", [scattered, phrase], top_k=2)
        assert ranked[0].chunk_id == "phrase"

    def test_promotes_the_correct_near_duplicate(self):
        harrow = chunk("harrow", CONTRACT_A)
        castellan = chunk("castellan", CONTRACT_B)
        ranked = LexicalReranker().rerank(
            "Harrow Logistics monthly fee", [castellan, harrow], top_k=2
        )
        assert ranked[0].chunk_id == "harrow"

    def test_truncates_to_top_k(self):
        chunks = [chunk(f"c{i}", POLICY) for i in range(10)]
        assert len(LexicalReranker().rerank("annual leave", chunks, top_k=3)) == 3

    def test_records_its_score(self):
        ranked = LexicalReranker().rerank("annual leave", [chunk("a", POLICY)], top_k=1)
        assert ranked[0].rerank_score is not None
        assert ranked[0].score == ranked[0].rerank_score

    def test_empty_input(self):
        assert LexicalReranker().rerank("anything", [], top_k=5) == []

    def test_query_of_only_stopwords_keeps_retrieval_order(self):
        chunks = [chunk("a", POLICY), chunk("b", CONTRACT_A)]
        ranked = LexicalReranker().rerank("the and is", chunks, top_k=2)
        assert [c.chunk_id for c in ranked] == ["a", "b"]

    def test_is_not_advertised_as_a_trained_model(self):
        assert LexicalReranker().neural is False


class TestNoopReranker:
    def test_preserves_order_and_truncates(self):
        chunks = [chunk("a"), chunk("b"), chunk("c")]
        ranked = NoopReranker().rerank("q", chunks, top_k=2)
        assert [c.chunk_id for c in ranked] == ["a", "b"]

    def test_declares_itself_as_doing_nothing(self):
        assert NoopReranker().name == "none"
        assert NoopReranker().neural is False


class TestRerankerInterface:
    """Every reranker must actually implement the interface.

    LexicalReranker shipped briefly without inheriting Reranker. It still had
    the right attributes, so the behavioural tests passed, and the break only
    surfaced as a 500 when the capabilities endpoint called describe().
    """

    @pytest.mark.parametrize("provider", ["none", "lexical", "auto"])
    def test_built_rerankers_satisfy_the_contract(self, provider):
        from app.reranking.base import Reranker
        from app.reranking.registry import build_reranker

        reranker = build_reranker(provider)
        assert isinstance(reranker, Reranker)

        described = reranker.describe()
        assert set(described) == {"provider", "model", "neural"}
        assert isinstance(described["neural"], bool)
        assert reranker.name and reranker.model_id

    def test_auto_resolves_to_the_measured_default(self):
        """auto must NOT silently pick the cross-encoder just because it is
        installed; evaluation/README.md records why."""
        from app.reranking.registry import build_reranker

        assert build_reranker("auto").name == "lexical-proximity"
