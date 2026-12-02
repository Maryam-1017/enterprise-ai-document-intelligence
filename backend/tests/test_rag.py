"""End-to-end RAG: upload, index, retrieve, answer, cite.

These run against the deterministic offline providers, so they assert on real
retrieval output. A retrieval regression fails a test here rather than quietly
degrading answer quality.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.embeddings.hashing import HashingEmbedder
from app.rag.engine import RAGEngine

LEAVE_POLICY = """\
## Annual Leave Policy

All permanent employees are entitled to 25 days of paid annual leave per calendar year.
Leave requests must be submitted at least 14 days in advance through the HR portal.

## Carry Over

A maximum of 5 unused leave days may be carried over into the following year.
Any days beyond that threshold are forfeited on 31 December.
"""

NOTICE_POLICY = """\
## Notice Period

Employees in their probation period must give 7 days of notice before resigning.
After probation, the standard notice period is 30 days for all staff.

## Termination Penalties

Early termination of a fixed-term contract incurs a penalty of one month of salary.
"""

EXPENSE_POLICY = """\
## Expense Reimbursement

Travel expenses are reimbursed within 30 days of a claim being submitted.
Receipts are mandatory for any claim above 50 euros.
"""


class TestHashingEmbedder:
    def test_vectors_are_normalised(self):
        embedder = HashingEmbedder(dimension=256)
        vectors = embedder.embed_documents(["annual leave policy", "notice period rules"])
        assert vectors.shape == (2, 256)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

    def test_deterministic(self):
        a = HashingEmbedder(dimension=128).embed_query("annual leave")
        b = HashingEmbedder(dimension=128).embed_query("annual leave")
        assert np.array_equal(a, b)

    def test_related_text_scores_above_unrelated(self):
        embedder = HashingEmbedder(dimension=512)
        query = embedder.embed_query("annual leave entitlement days")
        related = embedder.embed_query("employees receive 25 days of paid annual leave")
        unrelated = embedder.embed_query("the server runs on port 8000 in docker")
        assert float(query @ related) > float(query @ unrelated)

    def test_empty_text_is_a_zero_vector(self):
        vector = HashingEmbedder(dimension=64).embed_query("")
        assert np.allclose(vector, 0.0)
        assert not np.isnan(vector).any()


class TestIndexing:
    def test_upload_produces_chunks(self, client, register, upload_text):
        auth = register()
        document_id = upload_text(auth, "leave-policy.txt", LEAVE_POLICY)
        body = client.get(f"/api/v1/documents/{document_id}", headers=auth["headers"]).json()
        assert body["status"] == "ready"
        assert body["chunk_count"] >= 1
        assert body["character_count"] > 0

    def test_duplicate_upload_is_detected(self, client, register, upload_text):
        auth = register()
        first = upload_text(auth, "policy.txt", LEAVE_POLICY)
        response = client.post(
            "/api/v1/documents/upload",
            headers=auth["headers"],
            files={"files": ("policy-copy.txt", LEAVE_POLICY.encode(), "text/plain")},
        )
        result = response.json()["results"][0]
        assert result["status"] == "duplicate"
        assert result["document_id"] == first

    def test_unsupported_type_is_rejected_per_file(self, client, register):
        auth = register()
        response = client.post(
            "/api/v1/documents/upload",
            headers=auth["headers"],
            files=[
                ("files", ("good.txt", LEAVE_POLICY.encode(), "text/plain")),
                ("files", ("bad.zip", b"PK\x03\x04", "application/zip")),
            ],
        )
        body = response.json()
        # One bad file must not fail the good one.
        assert body["accepted"] == 1
        assert body["rejected"] == 1

    def test_empty_file_is_rejected(self, client, register):
        auth = register()
        response = client.post(
            "/api/v1/documents/upload",
            headers=auth["headers"],
            files={"files": ("empty.txt", b"", "text/plain")},
        )
        assert response.json()["results"][0]["status"] == "rejected"


class TestRetrieval:
    def test_finds_the_right_document(self, client, register, upload_text, db):
        auth = register()
        leave_id = upload_text(auth, "leave.txt", LEAVE_POLICY)
        upload_text(auth, "notice.txt", NOTICE_POLICY)
        upload_text(auth, "expenses.txt", EXPENSE_POLICY)

        from app.rag.retriever import Retriever

        result = Retriever().retrieve(
            db,
            organization_id=auth["user"]["organization_id"],
            query="how many days of annual leave do employees get",
        )
        assert not result.is_empty
        assert result.chunks[0].document_id == leave_id
        assert "25 days" in result.chunks[0].content

    def test_document_filter_narrows_the_search(self, client, register, upload_text, db):
        auth = register()
        upload_text(auth, "leave.txt", LEAVE_POLICY)
        notice_id = upload_text(auth, "notice.txt", NOTICE_POLICY)

        from app.rag.retriever import Retriever

        result = Retriever().retrieve(
            db,
            organization_id=auth["user"]["organization_id"],
            query="annual leave days",
            document_ids=[notice_id],
        )
        assert all(c.document_id == notice_id for c in result.chunks)

    def test_diversify_caps_chunks_per_document(self):
        from app.rag.vector_store import ScoredChunk

        chunks = [
            ScoredChunk(
                chunk_id=f"c{i}",
                document_id="doc-a" if i < 8 else "doc-b",
                document_title="t",
                content="x",
                page_start=1,
                page_end=1,
                section="",
                score=1.0 - i * 0.01,
            )
            for i in range(12)
        ]
        selected = RAGEngine().retriever._diversify(chunks, top_k=5, per_document=3)
        assert len(selected) == 5
        assert sum(1 for c in selected if c.document_id == "doc-a") <= 3

    def test_no_documents_means_no_retrieval(self, register, db):
        auth = register()
        from app.rag.retriever import Retriever

        result = Retriever().retrieve(
            db, organization_id=auth["user"]["organization_id"], query="anything at all"
        )
        assert result.is_empty


class TestAnswering:
    def test_answer_is_grounded_and_cited(self, client, register, upload_text):
        auth = register()
        upload_text(auth, "leave.txt", LEAVE_POLICY)

        response = client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": "How many days of annual leave are employees entitled to?"},
        )
        assert response.status_code == 200, response.text
        body = response.json()

        assert "25 days" in body["answer"]
        assert body["citations"], "an answer drawn from documents must cite them"
        citation = body["citations"][0]
        assert citation["document_title"]
        assert citation["page_start"] >= 1
        assert citation["snippet"]
        assert body["meta"]["grounded"] is True
        assert body["meta"]["evidence"] in {"strong", "moderate", "weak"}

    def test_every_citation_marker_appears_in_the_answer(self, client, register, upload_text):
        auth = register()
        upload_text(auth, "leave.txt", LEAVE_POLICY)
        upload_text(auth, "notice.txt", NOTICE_POLICY)

        body = client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": "What is the notice period after probation?"},
        ).json()
        for citation in body["citations"]:
            assert f"[{citation['marker']}]" in body["answer"]

    def test_unanswerable_question_is_declined_not_invented(self, client, register, upload_text):
        auth = register()
        upload_text(auth, "leave.txt", LEAVE_POLICY)

        body = client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": "What is the capital city of Mongolia?"},
        ).json()
        # It must not answer "Ulaanbaatar" from model knowledge.
        assert "ulaanbaatar" not in body["answer"].lower()

    def test_no_documents_gives_an_honest_empty_answer(self, client, register):
        auth = register()
        body = client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": "What is our leave policy?"},
        ).json()
        assert body["citations"] == []
        assert body["meta"]["evidence"] == "none"
        assert "could not find" in body["answer"].lower()

    def test_conversation_history_is_persisted(self, client, register, upload_text):
        auth = register()
        upload_text(auth, "leave.txt", LEAVE_POLICY)

        first = client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": "What is the annual leave entitlement?"},
        ).json()
        conversation_id = first["conversation_id"]

        client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": "How many days can be carried over?", "conversation_id": conversation_id},
        )

        detail = client.get(
            f"/api/v1/chat/conversations/{conversation_id}", headers=auth["headers"]
        ).json()
        assert len(detail["messages"]) == 4  # 2 user + 2 assistant
        assert [m["role"] for m in detail["messages"]] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]

    def test_unknown_document_filter_is_rejected(self, client, register, upload_text):
        auth = register()
        upload_text(auth, "leave.txt", LEAVE_POLICY)
        response = client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": "anything", "document_ids": ["does-not-exist"]},
        )
        assert response.status_code == 404


class TestCitationVerification:
    """The engine must not pass through citations that were never retrieved."""

    @pytest.mark.parametrize(
        "answer,valid,expected_used,expected_invalid",
        [
            ("Leave is 25 days [1].", 3, {1}, False),
            ("Both apply [1][2].", 3, {1, 2}, False),
            ("Invented source [9].", 3, set(), True),
            ("Mixed [1] and bogus [7].", 3, {1}, True),
            ("No citation at all.", 3, set(), False),
        ],
    )
    def test_marker_verification(self, answer, valid, expected_used, expected_invalid):
        cleaned, used, invalid = RAGEngine._verify_markers(answer, valid_count=valid)
        assert used == expected_used
        assert invalid is expected_invalid
        assert "[9]" not in cleaned and "[7]" not in cleaned

    def test_hallucinated_marker_is_stripped_from_the_text(self):
        cleaned, _, _ = RAGEngine._verify_markers("Fact one [1]. Fact two [8].", valid_count=2)
        assert "[1]" in cleaned
        assert "[8]" not in cleaned


class TestConversationHistoryIsolation:
    """Regression: chat history used to contaminate retrieval-time scoring.

    `build_user_message` concatenated prior turns into the question string, so
    the extractive provider scored candidate sentences against every earlier
    question in the conversation. Asking about leave and then about an
    employee id returned a leave answer. History is now a separate parameter
    that scoring providers ignore.
    """

    HEADCOUNT = (
        "employee_id | name | department | role\n\n"
        "employee_id: E-1004; name: Tomas Berg; department: Logistics; role: Operations Analyst\n\n"
        "employee_id: E-1005; name: Sofia Marchetti; department: Legal; role: Legal Counsel"
    )

    def test_earlier_turns_do_not_hijack_a_later_answer(self, client, register, upload_text):
        auth = register()
        upload_text(auth, "leave.txt", LEAVE_POLICY)
        upload_text(auth, "headcount.txt", self.HEADCOUNT)

        first = client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": "How many days of paid annual leave are employees entitled to?"},
        ).json()
        conversation_id = first["conversation_id"]

        second = client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": "What is employee E-1004's role?", "conversation_id": conversation_id},
        ).json()

        assert "Operations Analyst" in second["answer"], second["answer"]
        assert any(c["document_title"].startswith("headcount") for c in second["citations"])

    def test_same_question_answers_the_same_with_or_without_history(
        self, client, register, upload_text
    ):
        auth = register()
        upload_text(auth, "leave.txt", LEAVE_POLICY)
        upload_text(auth, "headcount.txt", self.HEADCOUNT)
        question = "What is employee E-1004's role?"

        standalone = client.post(
            "/api/v1/chat/ask", headers=auth["headers"], json={"question": question}
        ).json()

        primed = client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": "Tell me about sick leave and annual leave policy"},
        ).json()
        follow_up = client.post(
            "/api/v1/chat/ask",
            headers=auth["headers"],
            json={"question": question, "conversation_id": primed["conversation_id"]},
        ).json()

        assert standalone["answer"] == follow_up["answer"]
