"""Which repository a memory was saved from, to keep same-named projects apart.

A project is its folder name, so `client-a/api` and `client-b/api` are both
"api". This table adds the git address and the folder the memory was saved in.
It is a table of its own, so replacing a memory's row (an edit, a sync pull, a
write by an older version) keeps the record. A memory without one was saved
before this, or arrived from a version or server that doesn't know the address,
and shows up in every folder of its name.

Sync sends the address but never the folder, so a memory that arrived through
sync has an empty folder here.
"""

from __future__ import annotations

import sqlite3

from poppy.models import Memory

ORIGINS_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_origins (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    origin TEXT NOT NULL,
    folder TEXT NOT NULL
)
"""


def has_origins(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_origins'").fetchone() is not None
    )


def record_origin(conn: sqlite3.Connection, memory: Memory, *, replaces: str | None = None) -> None:
    """Keep where ``memory`` was saved, or take it over from the memory it replaces."""
    origin = getattr(memory.project, "origin", None)
    if origin:
        conn.execute(
            # A pull that only confirms the address must not lose the folder.
            """INSERT INTO memory_origins (id, project, origin, folder) VALUES (?, ?, ?, ?)
               ON CONFLICT (id) DO UPDATE SET project = excluded.project, origin = excluded.origin,
                 folder = CASE WHEN excluded.folder = '' AND origin = excluded.origin
                          THEN folder ELSE excluded.folder END""",
            (memory.id, str(memory.project), origin, memory.project.folder),
        )
    elif replaces:
        conn.execute(
            """INSERT OR IGNORE INTO memory_origins (id, project, origin, folder)
               SELECT ?, project, origin, folder FROM memory_origins WHERE id = ?""",
            (memory.id, replaces),
        )
