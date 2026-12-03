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

# Long enough to outlast an indexing commit on a slow disk, short enough that
# a genuine deadlock still surfaces rather than hanging the request forever.
SQLITE_BUSY_TIMEOUT_SECONDS = 30.0


class Base(DeclarativeBase):
    pass


def _build_engine() -> Engine:
    url = settings.resolved_database_url
    kwargs: dict = {"pool_pre_ping": True, "future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {
            # The background job workers touch the same SQLite file from
            # worker threads.
            "check_same_thread": False,
            # How long a writer waits for the lock before giving up.
            #
            # WAL lets readers run alongside a writer, but writers still
            # serialise. Without a busy timeout SQLite does not queue them -
            # it fails the loser immediately with "database is locked". With
            # two indexing workers and a seeding thread all committing, that
            # is not an edge case, it is the normal path.
            "timeout": SQLITE_BUSY_TIMEOUT_SECONDS,
        }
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
        # Redundant with connect_args["timeout"], which sets the same thing,
        # but stated here so the intent survives a change to either one.
        cursor.execute(f"PRAGMA busy_timeout={int(SQLITE_BUSY_TIMEOUT_SECONDS * 1000)}")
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
