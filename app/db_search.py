"""
Mirror database for FTS5 full-text search.

This module manages a local SQLite database with FTS5 indexing for fast
full-text search of conversation contents. The mirror database is synced from
the OpenCode source database on application startup.

Archived state is NOT stored here — it lives in db.py (.db) so that a full
index rebuild never loses user intent data.
"""

import re

from contextlib import contextmanager
from typing import Optional

from sqlalchemy import Integer, String, Text, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from app.config import Config


def _make_engine():
    engine = create_engine(f"sqlite:///{Config.SEARCH_DB_PATH}")

    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()
        dbapi_connection.create_function("REGEXP", 2, _sqlite_regexp)

    return engine


_engine = _make_engine()


def get_search_session() -> Session:
    """Create a new SQLAlchemy session for the search database."""
    return Session(_engine)


class SearchBase(DeclarativeBase):
    pass


class SearchConversationIndex(SearchBase):
    """
    Lightweight copy of upstream conversation (opencode session) metadata for filtering.
    """

    __tablename__ = "conversation_index"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    directory: Mapped[Optional[str]] = mapped_column(String)
    title: Mapped[Optional[str]] = mapped_column(String)
    time_updated: Mapped[Optional[int]] = mapped_column(Integer)


class SearchPartIndex(SearchBase):
    """Index of parts with extracted text for FTS."""

    __tablename__ = "part_index"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    upstream_session_id: Mapped[str] = mapped_column(index=True)
    message_id: Mapped[str] = mapped_column(String, index=True)
    role: Mapped[str] = mapped_column(String)  # user or assistant
    content: Mapped[str] = mapped_column(Text)  # extracted text content
    time_created: Mapped[Optional[int]] = mapped_column(Integer)


class SearchSyncMetadata(SearchBase):
    """Tracks sync state."""

    __tablename__ = "sync_metadata"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    value: Mapped[str] = mapped_column(String)


def _sqlite_regexp(pattern: str, string: str) -> bool:
    """SQLite REGEXP function implementation using Python's re module."""
    if string is None:
        return False
    try:
        return re.search(pattern, string, re.IGNORECASE) is not None
    except re.error:
        # Invalid regex pattern
        return False


def delete_search_db():
    """Delete the search database file along with its WAL/SHM sidecar files.

    Pooled connections are closed first so nothing keeps writing to the deleted
    file. The sidecars must go too: a stale ``-wal`` left next to a freshly
    created database file can corrupt it.
    """
    _engine.dispose()
    db_path = Config.SEARCH_DB_PATH
    for path in (
        db_path,
        db_path.with_name(db_path.name + "-wal"),
        db_path.with_name(db_path.name + "-shm"),
    ):
        path.unlink(missing_ok=True)


# Triggers that keep the FTS5 index in sync with part_index, row by row.
_FTS_TRIGGERS = {
    "part_index_ai": """
        CREATE TRIGGER IF NOT EXISTS part_index_ai AFTER INSERT ON part_index BEGIN
            INSERT INTO part_fts(rowid, content)
            VALUES (NEW.rowid, NEW.content);
        END
    """,
    "part_index_ad": """
        CREATE TRIGGER IF NOT EXISTS part_index_ad AFTER DELETE ON part_index BEGIN
            INSERT INTO part_fts(part_fts, rowid, content)
            VALUES ('delete', OLD.rowid, OLD.content);
        END
    """,
    "part_index_au": """
        CREATE TRIGGER IF NOT EXISTS part_index_au AFTER UPDATE ON part_index BEGIN
            INSERT INTO part_fts(part_fts, rowid, content)
            VALUES ('delete', OLD.rowid, OLD.content);
            INSERT INTO part_fts(rowid, content)
            VALUES (NEW.rowid, NEW.content);
        END
    """,
}


def _create_fts_triggers(conn) -> None:
    for ddl in _FTS_TRIGGERS.values():
        conn.execute(text(ddl))


def init_search_db():
    """Initialize the search database with tables, the FTS5 virtual table and triggers.

    Idempotent. The triggers are (re)created on every call, so the index self-heals
    if a bulk sync was interrupted while they were temporarily dropped.
    """
    engine = _engine

    # Create regular tables
    SearchBase.metadata.create_all(engine)

    with engine.connect() as conn:
        # FTS5 virtual table for full-text search
        conn.execute(
            text(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS part_fts USING fts5(
                    content,
                    content='part_index',
                    content_rowid='rowid',
                    tokenize='porter unicode61'
                )
                """
            )
        )
        _create_fts_triggers(conn)
        conn.commit()


@contextmanager
def deferred_fts_indexing(db: Session):
    """Suspend per-row FTS maintenance, then rebuild the FTS index in a single pass.

    For large writes to part_index, rebuilding the whole FTS index once is several
    times faster than letting the triggers update it row by row. The caller is
    responsible for committing ``db`` afterwards.

    Note: Python's sqlite3 driver autocommits DDL, so the DROP TRIGGERs take effect
    immediately. If the block fails, the part_index changes are rolled back (leaving
    part_index and the FTS index consistent) and ``init_search_db`` restores the
    triggers on the next sync.
    """
    for name in _FTS_TRIGGERS:
        db.execute(text(f"DROP TRIGGER IF EXISTS {name}"))
    yield
    db.execute(text("INSERT INTO part_fts(part_fts) VALUES ('rebuild')"))
    _create_fts_triggers(db)
