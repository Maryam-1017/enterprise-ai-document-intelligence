"""Test fixtures.

Every test runs against a throwaway SQLite file and a throwaway storage root,
with the deterministic offline providers forced on. That means the suite needs
no API key, no model download and no network, and asserts on real output rather
than on mocks of the thing being tested.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Must be set before app.config is imported anywhere.
_TMP = Path(tempfile.mkdtemp(prefix="docintel-tests-"))
os.environ.update(
    ENVIRONMENT="test",
    SECRET_KEY="test-secret-key-not-for-production-use",
    DATABASE_URL=f"sqlite:///{(_TMP / 'test.db').as_posix()}",
    STORAGE_DIR=str(_TMP / "storage"),
    EMBEDDING_PROVIDER="hashing",
    LLM_PROVIDER="mock",
    JOB_BACKEND="in-process",
    # Keep hashing cheap in tests; production defaults to 600k.
    PASSWORD_HASH_ITERATIONS="1000",
)

from fastapi.testclient import TestClient  # noqa: E402

from app.database.session import Base, SessionLocal, engine, init_db  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _schema():
    init_db()
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture(autouse=True)
def _clean_tables(_schema):
    """Truncate between tests so each one starts from an empty database."""
    yield
    with engine.begin() as connection:
        for table in reversed(Base.metadata.sorted_tables):
            connection.execute(table.delete())


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def register(client):
    """Create a workspace and return an authed helper bound to it."""

    counter = {"n": 0}

    def _register(email: str | None = None, password: str = "correct-horse-battery-7"):
        counter["n"] += 1
        email = email or f"user{counter['n']}@example.com"
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": email,
                "password": password,
                "full_name": "Test User",
                "organization_name": f"Org {counter['n']}",
            },
        )
        assert response.status_code == 201, response.text
        body = response.json()
        return {
            "token": body["access_token"],
            "headers": {"Authorization": f"Bearer {body['access_token']}"},
            "user": body["user"],
            "email": email,
            "password": password,
        }

    return _register


@pytest.fixture
def upload_text(client):
    """Upload an in-memory text document and wait for it to be indexed."""

    def _upload(auth, name: str, content: str, *, category: str = "") -> str:
        response = client.post(
            f"/api/v1/documents/upload?category={category}",
            headers=auth["headers"],
            files={"files": (name, content.encode("utf-8"), "text/plain")},
        )
        assert response.status_code == 202, response.text
        result = response.json()["results"][0]
        assert result["status"] == "accepted", result
        document_id = result["document_id"]

        _drain_jobs()

        status = client.get(
            f"/api/v1/documents/{document_id}/status", headers=auth["headers"]
        ).json()
        assert status["status"] == "ready", status
        return document_id

    return _upload


def _drain_jobs(timeout: float = 30.0) -> None:
    from app.jobs.queue import ThreadPoolJobQueue, get_queue

    queue = get_queue()
    if isinstance(queue, ThreadPoolJobQueue):
        queue.wait_for_idle(timeout)


@pytest.fixture
def drain_jobs():
    return _drain_jobs
