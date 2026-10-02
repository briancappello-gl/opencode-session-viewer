"""
Sync service for copying data from the upstream OpenCode DB to the search index.

Performs incremental sync based on conversation (upstream: session) time_updated
timestamps. Only user and assistant text content is indexed for search.

Archived state is NOT managed here — it lives in db.py (.db) so that a full
index rebuild never loses user intent.
"""

import sys
import time

from typing import Optional, Sequence

from sqlalchemy import bindparam, delete, select, text
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.config import Config
from app.db import ensure_conversations_exist
from app.db_search import (
    SearchConversationIndex,
    SearchPartIndex,
    SearchSyncMetadata,
    deferred_fts_indexing,
    delete_search_db,
    get_search_session,
    init_search_db,
)
from app.db_upstream import (
    UpstreamPart,
    UpstreamSession,
    get_upstream_session,
)


def get_last_sync_time(search_db) -> Optional[int]:
    """Get the last sync timestamp from metadata."""
    result = search_db.execute(
        select(SearchSyncMetadata).where(SearchSyncMetadata.key == "last_sync_time")
    ).scalar_one_or_none()
    if result:
        return int(result.value)
    return None


def set_last_sync_time(search_db, timestamp: int):
    """Update the last sync timestamp."""
    existing = search_db.execute(
        select(SearchSyncMetadata).where(SearchSyncMetadata.key == "last_sync_time")
    ).scalar_one_or_none()

    if existing:
        existing.value = str(timestamp)
    else:
        search_db.add(SearchSyncMetadata(key="last_sync_time", value=str(timestamp)))


def extract_text_from_part(part: UpstreamPart) -> Optional[str]:
    """Extract searchable text content from a part.

    Only extracts text from 'text' type parts (user/assistant messages).
    Skips tool calls, tool results, and other part types.
    """
    if part.type != "text":
        return None
    return part.text


# Max number of session IDs per batched query (well under SQLite's bound-variable limit).
SYNC_BATCH_SIZE = 500

# Syncs touching at least this many conversations rebuild the FTS index in one pass
# instead of maintaining it row by row via triggers. A rebuild costs time proportional
# to the whole index, so it only pays off for large syncs (and always for full ones).
FTS_REBUILD_THRESHOLD = 500

# Fetch every indexable text part for a batch of sessions in a single query.
#
# The JSON filtering happens inside SQLite (json_extract, implemented in C), so the
# large tool-call/tool-result payloads that make up most of the upstream DB are never
# loaded into Python. json_valid() guards keep malformed rows from raising errors;
# they are skipped, as before.
_TEXT_PARTS_QUERY = text(
    """
    SELECT
        p.id AS id,
        m.session_id AS upstream_session_id,
        m.id AS message_id,
        json_extract(m.data, '$.role') AS role,
        json_extract(p.data, '$.text') AS content,
        p.time_created AS time_created
    FROM message AS m
    JOIN part AS p ON p.message_id = m.id
    WHERE m.session_id IN :session_ids
      AND (CASE WHEN json_valid(m.data) THEN json_extract(m.data, '$.role') END)
          IN ('user', 'assistant')
      AND (CASE WHEN json_valid(p.data) THEN json_extract(p.data, '$.type') END)
          = 'text'
    """
).bindparams(bindparam("session_ids", expanding=True))


def _batched(items: Sequence, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def sync_conversations(
    source_db, search_db, upstream_convs: Sequence[UpstreamSession]
) -> int:
    """Sync a batch of upstream conversations and their parts to the search index.

    Args:
        source_db: SQLAlchemy session for the upstream (read-only) database
        search_db: SQLAlchemy session for the search index database
        upstream_convs: The upstream UpstreamSession records to sync

    Returns:
        The number of parts indexed.
    """
    if not upstream_convs:
        return 0

    # Ensure a Conversation row exists in db.py (the canonical root) for each one.
    # Insert-or-ignore: user fields (title, slug, archived) are never touched.
    ensure_conversations_exist(conv.id for conv in upstream_convs)

    conv_table = SearchConversationIndex.__table__
    part_table = SearchPartIndex.__table__

    parts_indexed = 0
    for batch in _batched(upstream_convs, SYNC_BATCH_SIZE):
        session_ids = [conv.id for conv in batch]

        # Upsert conversations into the search index
        # (archived state lives in db.py, not here).
        conv_insert = sqlite_insert(conv_table)
        search_db.execute(
            conv_insert.on_conflict_do_update(
                index_elements=[conv_table.c.id],
                set_={
                    "directory": conv_insert.excluded.directory,
                    "title": conv_insert.excluded.title,
                    "time_updated": conv_insert.excluded.time_updated,
                },
            ),
            [
                {
                    "id": conv.id,
                    "directory": conv.directory,
                    "title": conv.title,
                    "time_updated": conv.time_updated,
                }
                for conv in batch
            ],
        )

        # Delete existing parts for these conversations (they are re-indexed below)
        search_db.execute(
            delete(part_table).where(part_table.c.upstream_session_id.in_(session_ids))
        )

        rows = [
            row
            for row in source_db.execute(
                _TEXT_PARTS_QUERY, {"session_ids": session_ids}
            ).mappings()
            if isinstance(row["content"], str) and row["content"].strip()
        ]
        if rows:
            search_db.execute(part_table.insert(), rows)
            parts_indexed += len(rows)

    return parts_indexed


def sync_conversation(source_db, search_db, upstream_conv: UpstreamSession) -> int:
    """Sync a single upstream conversation and its parts to the search index."""
    return sync_conversations(source_db, search_db, [upstream_conv])


def sync_search_index(force_full: bool = False):
    """Sync the search index from the upstream source database.

    Args:
        force_full: If True, perform a full rebuild instead of incremental sync.
    """
    if not Config.OPENCODE_DB_PATH.exists():
        print("Upstream database not found, skipping sync", file=sys.stderr)
        return

    # Initialize search database (creates tables if needed)
    init_search_db()

    start_time = time.time()
    conversations_synced = 0
    parts_indexed = 0

    with get_upstream_session() as source_db:
        with get_search_session() as search_db:
            last_sync = None if force_full else get_last_sync_time(search_db)

            if last_sync:
                # Incremental: only conversations updated since last sync
                stmt = select(UpstreamSession).where(
                    UpstreamSession.time_updated > last_sync
                )
            else:
                # Full sync: all conversations
                stmt = select(UpstreamSession)

            upstream_conversations = source_db.scalars(stmt).all()

            if not upstream_conversations:
                elapsed = time.time() - start_time
                print(
                    f"Search index up to date (checked in {elapsed:.2f}s)",
                    file=sys.stderr,
                )
                return

            conversations_synced = len(upstream_conversations)
            if last_sync is None or conversations_synced >= FTS_REBUILD_THRESHOLD:
                # Large sync: one FTS rebuild beats per-row trigger maintenance
                with deferred_fts_indexing(search_db):
                    parts_indexed = sync_conversations(
                        source_db, search_db, upstream_conversations
                    )
            else:
                parts_indexed = sync_conversations(
                    source_db, search_db, upstream_conversations
                )

            # Update sync timestamp to current time (in milliseconds)
            current_time_ms = int(time.time() * 1000)
            set_last_sync_time(search_db, current_time_ms)

            search_db.commit()

    elapsed = time.time() - start_time
    print(
        f"Search index synced: {conversations_synced} conversations, "
        f"{parts_indexed} parts indexed in {elapsed:.2f}s",
        file=sys.stderr,
    )


def rebuild_search_index():
    """Completely rebuild the search index from scratch.

    Archived state is preserved automatically because it lives in db.py, not here.
    """
    delete_search_db()
    sync_search_index(force_full=True)
