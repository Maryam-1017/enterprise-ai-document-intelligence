"""Multi-tenant isolation.

The spec's hard rule: a user must never retrieve information from another
organization's documents, even when vector search would match the chunk. These
tests attack that boundary from every entry point - the document API, the chat
API, and the retriever underneath both.
"""

from __future__ import annotations

SECRET_DOC = """\
## Confidential Acquisition Memo

Project Northwind is the codename for the acquisition of Harrow Industries.
The agreed purchase price is 42 million euros, payable on 1 March 2027.
The deal sponsor is Eleanor Voss.
"""

PUBLIC_DOC = """\
## Office Policy

The office opens at 9am and closes at 6pm on weekdays.
"""


class TestDocumentIsolation:
    def test_cannot_list_another_orgs_documents(self, client, register, upload_text):
        alice = register("alice-acme@example.com")
        bob = register("bob-globex@example.com")
        upload_text(alice, "secret.txt", SECRET_DOC)

        listing = client.get("/api/v1/documents", headers=bob["headers"]).json()
        assert listing["total"] == 0
        assert listing["items"] == []

    def test_cannot_read_another_orgs_document_by_id(self, client, register, upload_text):
        alice = register("alice2-acme@example.com")
        bob = register("bob2-globex@example.com")
        document_id = upload_text(alice, "secret.txt", SECRET_DOC)

        # 404 rather than 403: existence itself must not leak.
        assert client.get(f"/api/v1/documents/{document_id}", headers=bob["headers"]).status_code == 404
        assert (
            client.get(f"/api/v1/documents/{document_id}/status", headers=bob["headers"]).status_code
            == 404
        )
        assert (
            client.get(f"/api/v1/documents/{document_id}/file", headers=bob["headers"]).status_code
            == 404
        )

    def test_cannot_delete_another_orgs_document(self, client, register, upload_text):
        alice = register("alice3-acme@example.com")
        bob = register("bob3-globex@example.com")
        document_id = upload_text(alice, "secret.txt", SECRET_DOC)

        assert (
            client.delete(f"/api/v1/documents/{document_id}", headers=bob["headers"]).status_code
            == 404
        )
        # Still there for the owner.
        assert (
            client.get(f"/api/v1/documents/{document_id}", headers=alice["headers"]).status_code
            == 200
        )

    def test_cannot_modify_another_orgs_document(self, client, register, upload_text):
        alice = register("alice4-acme@example.com")
        bob = register("bob4-globex@example.com")
        document_id = upload_text(alice, "secret.txt", SECRET_DOC)

        assert (
            client.patch(
                f"/api/v1/documents/{document_id}",
                headers=bob["headers"],
                json={"title": "hijacked"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/v1/documents/{document_id}/reprocess", headers=bob["headers"]
            ).status_code
            == 404
        )

    def test_identical_file_in_two_orgs_is_not_a_duplicate(self, client, register, upload_text):
        alice = register("alice5-acme@example.com")
        bob = register("bob5-globex@example.com")
        alice_doc = upload_text(alice, "shared.txt", PUBLIC_DOC)
        bob_doc = upload_text(bob, "shared.txt", PUBLIC_DOC)
        assert alice_doc != bob_doc


class TestRetrievalIsolation:
    def test_retriever_never_crosses_the_tenant_boundary(self, register, upload_text, db):
        alice = register("alice6-acme@example.com")
        bob = register("bob6-globex@example.com")
        upload_text(alice, "secret.txt", SECRET_DOC)
        upload_text(bob, "office.txt", PUBLIC_DOC)

        from app.rag.retriever import Retriever

        # Bob asks precisely for Alice's content. Vector search would match it.
        result = Retriever().retrieve(
            db,
            organization_id=bob["user"]["organization_id"],
            query="Project Northwind acquisition purchase price Harrow Industries",
        )
        for chunk in result.chunks:
            assert "Northwind" not in chunk.content
            assert "Harrow" not in chunk.content
            assert "42 million" not in chunk.content

    def test_chat_cannot_surface_another_orgs_content(self, client, register, upload_text):
        alice = register("alice7-acme@example.com")
        bob = register("bob7-globex@example.com")
        upload_text(alice, "secret.txt", SECRET_DOC)
        upload_text(bob, "office.txt", PUBLIC_DOC)

        body = client.post(
            "/api/v1/chat/ask",
            headers=bob["headers"],
            json={"question": "What is the purchase price for Project Northwind?"},
        ).json()

        answer = body["answer"].lower()
        assert "northwind" not in answer
        assert "42 million" not in answer
        assert "eleanor voss" not in answer
        for citation in body["citations"]:
            assert "northwind" not in citation["snippet"].lower()

    def test_document_filter_cannot_widen_to_another_org(self, client, register, upload_text):
        alice = register("alice8-acme@example.com")
        bob = register("bob8-globex@example.com")
        secret_id = upload_text(alice, "secret.txt", SECRET_DOC)
        upload_text(bob, "office.txt", PUBLIC_DOC)

        # Bob names Alice's document id explicitly.
        response = client.post(
            "/api/v1/chat/ask",
            headers=bob["headers"],
            json={"question": "What is the purchase price?", "document_ids": [secret_id]},
        )
        assert response.status_code == 404

    def test_stats_are_scoped_per_organization(self, client, register, upload_text):
        alice = register("alice9-acme@example.com")
        bob = register("bob9-globex@example.com")
        upload_text(alice, "a.txt", SECRET_DOC)
        upload_text(alice, "b.txt", PUBLIC_DOC)

        alice_stats = client.get("/api/v1/stats", headers=alice["headers"]).json()
        bob_stats = client.get("/api/v1/stats", headers=bob["headers"]).json()
        assert alice_stats["documents_total"] == 2
        assert bob_stats["documents_total"] == 0
        assert bob_stats["chunks_total"] == 0


class TestConversationIsolation:
    def test_cannot_read_another_users_conversation(self, client, register, upload_text):
        alice = register("alice10-acme@example.com")
        bob = register("bob10-globex@example.com")
        upload_text(alice, "secret.txt", SECRET_DOC)

        conversation_id = client.post(
            "/api/v1/chat/ask",
            headers=alice["headers"],
            json={"question": "What is the purchase price?"},
        ).json()["conversation_id"]

        assert (
            client.get(
                f"/api/v1/chat/conversations/{conversation_id}", headers=bob["headers"]
            ).status_code
            == 404
        )
        assert (
            client.delete(
                f"/api/v1/chat/conversations/{conversation_id}", headers=bob["headers"]
            ).status_code
            == 404
        )
        assert client.get("/api/v1/chat/conversations", headers=bob["headers"]).json() == []


class TestStorageSafety:
    def test_storage_keys_cannot_escape_the_root(self):
        import pytest

        from app.storage.local import LocalStorage, StorageError

        storage = LocalStorage()
        for malicious in ["../../etc/passwd", "../../../secrets.txt"]:
            with pytest.raises(StorageError):
                storage.path_for(malicious)

    def test_stored_filename_is_a_hash_not_user_input(self, register, upload_text, db):
        auth = register("hash-acme@example.com")
        document_id = upload_text(auth, "../../evil name.txt", PUBLIC_DOC)

        from app.database.models import Document

        document = db.get(Document, document_id)
        # The original name is kept as data; the key on disk is content-addressed.
        assert ".." not in document.storage_key
        assert document.content_hash in document.storage_key
