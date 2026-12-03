"""SQLAlchemy engine, session factory and schema bootstrap.

Works unchanged against SQLite (default, zero-setup) and PostgreSQL.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Generator, Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_schema_lock = threading.Lock()
_schema_ready = False


class Base(DeclarativeBase):
    pass


def _build_engine() -> Engine:
    url = settings.resolved_database_url
    kwargs: dict = {"pool_pre_ping": True, "future": True}
    if url.startswith("sqlite"):
        # check_same_thread=False: the background job workers touch the same
        # SQLite file from worker threads.
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


engine = _build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)


@event.listens_for(Engine, "connect")
def _sqlite_pragmas(dbapi_connection, connection_record) -> None:
    """Enable FK enforcement and WAL on SQLite; no-op elsewhere."""
    if type(dbapi_connection).__module__.startswith("sqlite3"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: one session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional session for background workers and scripts."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """Create any missing tables.

    Deliberately additive — it never drops or alters. Schema changes in a
    real deployment go through Alembic; see docs/database-design.md.

    Safe to call concurrently. `create_all` inspects the schema and then
    creates what is missing, as two separate steps: two callers starting
    together both see an empty database and both issue CREATE TABLE, and the
    loser fails with "table already exists". That is not hypothetical — it
    is exactly what happens when a process seeds data on one thread while
    the ASGI lifespan starts on another.

    The lock serialises callers inside this process. The exception guard
    covers the case the lock cannot: another process creating the same
    tables at the same moment.
    """
    global _schema_ready
    from app.database import models  # noqa: F401  (register mappers)

    with _schema_lock:
        if _schema_ready:
            return
        try:
            Base.metadata.create_all(bind=engine)
        except (OperationalError, ProgrammingError) as exc:
            if "already exists" not in str(exc).lower():
                raise
            logger.debug("Schema already present; create_all raced another creator.")
        _schema_ready = True
