"""Hybrid retrieval end to end: strategy wiring, tenancy and the evaluation harness.

The isolation tests already run with hybrid as the default strategy, so BM25 is
covered there implicitly. These add the explicit cases: that the lexical store
cannot cross a tenant boundary on its own, and that the stage accounting is
accurate enough to trust when reading evaluation output.
"""

from __future__ import annotations

import pytest

from app.evaluation.dataset import EvalQuestion, RelevanceJudge
from app.rag.lexical import get_lexical_store, reset_lexical_store
from app.rag.retriever import Retriever

HARROW = """\
SERVICE AGREEMENT - HARROW LOGISTICS
The Client shall pay a fixed monthly fee of 18,500 euros, invoiced in arrears.
The Supplier shall maintain a delivery success rate of at least 98.5 percent.
"""

CASTELLAN = """\
SERVICE AGREEMENT - CASTELLAN FREIGHT
The Client shall pay a fixed monthly fee of 22,750 euros, invoiced in arrears.
The Supplier shall maintain a delivery success rate of at least 99.2 percent.
"""

LEAVE = """\
Annual Leave Policy
All permanent employees are entitled to 25 days of paid annual leave per calendar year.
A maximum of 5 unused days may be carried into the following year.
"""


@pytest.fixture(autouse=True)
def _fresh_lexical_index():
    """The BM25 index is cached per organization; start each test clean."""
    reset_lexical_store()
    yield
    reset_lexical_store()


class TestLexicalTenancy:
    def test_bm25_cannot_reach_another_organization(self, register, upload_text, db):
        alice = register("alice-hybrid@example.com")
        bob = register("bob-hybrid@example.com")
        upload_text(alice, "harrow.txt", HARROW)
        upload_text(bob, "leave.txt", LEAVE)

        # Bob searches for the exact text of Alice's contract. BM25 would
        # match it perfectly if the tenant filter were missing.
        hits = get_lexical_store().search(
            db,
            organization_id=bob["user"]["organization_id"],
            query="Harrow Logistics 18,500 euros monthly fee",
            top_k=10,
        )
        # Case-insensitive: the fixture text says "HARROW LOGISTICS", so a
        # case-sensitive check here would pass without testing anything.
        for hit in hits:
            assert "harrow" not in hit.content.lower()
            assert "18,500" not in hit.content

    def test_index_rebuilds_when_the_corpus_changes(self, register, upload_text, db):
        auth = register("rebuild@example.com")
        organization_id = auth["user"]["organization_id"]
        upload_text(auth, "leave.txt", LEAVE)

        store = get_lexical_store()
        first = store.search(db, organization_id=organization_id, query="annual leave", top_k=5)
        assert first

        upload_text(auth, "harrow.txt", HARROW)
        # A new document must be visible without an explicit invalidation.
        second = store.search(
            db, organization_id=organization_id, query="Harrow Logistics", top_k=5
        )
        assert second
        assert any("harrow" in hit.content.lower() for hit in second)


class TestHybridRetrieval:
    def test_exact_token_finds_the_right_near_duplicate(self, register, upload_text, db):
        auth = register("dupe-hybrid@example.com")
        upload_text(auth, "harrow.txt", HARROW)
        upload_text(auth, "castellan.txt", CASTELLAN)

        result = Retriever(strategy="hybrid").retrieve(
            db,
            organization_id=auth["user"]["organization_id"],
            query="What is the Castellan Freight monthly fee?",
        )
        assert not result.is_empty
        assert "22,750" in result.chunks[0].content

    def test_reports_its_stages(self, register, upload_text, db):
        auth = register("stages@example.com")
        upload_text(auth, "leave.txt", LEAVE)

        result = Retriever(strategy="hybrid").retrieve(
            db, organization_id=auth["user"]["organization_id"], query="annual leave entitlement"
        )
        assert result.strategy == "hybrid"
        assert result.fusion == "rrf"
        assert result.vector_candidates >= 1
        assert result.lexical_candidates >= 1
        assert result.scored_by in {"vector", "fusion", "rerank"}

    def test_vector_strategy_skips_the_lexical_stage(self, register, upload_text, db):
        auth = register("vectoronly@example.com")
        upload_text(auth, "leave.txt", LEAVE)

        result = Retriever(strategy="vector").retrieve(
            db, organization_id=auth["user"]["organization_id"], query="annual leave"
        )
        assert result.strategy == "vector"
        assert result.lexical_candidates == 0
        assert result.lexical_ms == 0

    def test_fused_chunks_carry_both_signals(self, register, upload_text, db):
        auth = register("signals@example.com")
        upload_text(auth, "leave.txt", LEAVE)

        result = Retriever(strategy="hybrid").retrieve(
            db, organization_id=auth["user"]["organization_id"], query="annual leave entitlement"
        )
        found_in_both = [
            c for c in result.chunks if c.vector_rank is not None and c.lexical_rank is not None
        ]
        assert found_in_both, "a clearly on-topic query should agree across both signals"
        assert found_in_both[0].fused_score is not None

    def test_a_failing_reranker_degrades_instead_of_erroring(self, register, upload_text, db):
        class Exploding:
            name = "exploding"

            def rerank(self, query, chunks, *, top_k):
                raise RuntimeError("model unavailable")

        auth = register("rerankfail@example.com")
        upload_text(auth, "leave.txt", LEAVE)

        result = Retriever(strategy="hybrid", reranker=Exploding()).retrieve(
            db, organization_id=auth["user"]["organization_id"], query="annual leave"
        )
        assert not result.is_empty
        assert result.reranker == "none"

    def test_empty_query_returns_nothing(self, register, db):
        auth = register("emptyq@example.com")
        result = Retriever().retrieve(
            db, organization_id=auth["user"]["organization_id"], query="   "
        )
        assert result.is_empty


class TestRelevanceJudge:
    def test_judges_by_document_and_page(self, register, upload_text, db):
        auth = register("judge@example.com")
        upload_text(auth, "leave.txt", LEAVE)
        judge = RelevanceJudge(db, auth["user"]["organization_id"])

        question = EvalQuestion(id="q", question="leave?", expected_documents=["leave"])
        assert judge.total_relevant(question) >= 1

        wrong = EvalQuestion(id="q", question="leave?", expected_documents=["nonexistent"])
        assert judge.total_relevant(wrong) == 0

    def test_page_filter_narrows_relevance(self, register, upload_text, db):
        auth = register("judgepage@example.com")
        upload_text(auth, "leave.txt", LEAVE)
        judge = RelevanceJudge(db, auth["user"]["organization_id"])

        on_page = EvalQuestion(
            id="q", question="leave?", expected_documents=["leave"], expected_pages=[1]
        )
        off_page = EvalQuestion(
            id="q", question="leave?", expected_documents=["leave"], expected_pages=[99]
        )
        assert judge.total_relevant(on_page) >= 1
        assert judge.total_relevant(off_page) == 0

    def test_relevance_vector_matches_retrieval_order(self, register, upload_text, db):
        auth = register("judgevec@example.com")
        upload_text(auth, "leave.txt", LEAVE)
        upload_text(auth, "harrow.txt", HARROW)
        judge = RelevanceJudge(db, auth["user"]["organization_id"])

        question = EvalQuestion(id="q", question="leave?", expected_documents=["leave"])
        relevant = sorted(judge.relevant_ids(question))
        irrelevant = [c["id"] for c in judge._chunks if c["id"] not in relevant]

        vector = judge.relevance_vector(question, relevant[:1] + irrelevant[:1])
        assert vector == [1, 0]


class TestQuestionSet:
    def test_ships_a_loadable_ground_truth_set(self):
        from app.evaluation.dataset import load_questions

        question_set = load_questions()
        assert len(question_set.answerable) >= 30
        assert len(question_set.unanswerable) >= 3

        # Every answerable question must name at least one document and give
        # something checkable, or it cannot be scored.
        for question in question_set.answerable:
            assert question.expected_documents, f"{question.id} names no document"
            assert question.answer_contains, f"{question.id} has no checkable answer"

        # Unanswerable questions must NOT name a document.
        for question in question_set.unanswerable:
            assert not question.expected_documents

    def test_families_are_balanced_enough_to_compare(self):
        from app.evaluation.dataset import load_questions

        counts: dict[str, int] = {}
        for question in load_questions().answerable:
            counts[question.family] = counts.get(question.family, 0) + 1
        # A set that is all one family would make the lexical/semantic
        # comparison meaningless.
        assert set(counts) >= {"lexical", "semantic", "mixed"}
        assert min(counts.values()) >= 5
