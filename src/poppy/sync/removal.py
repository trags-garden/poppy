"""Take a left-out project off Trags, while this machine keeps its copies.

Only memories this machine holds are removed. Another machine can have synced its
own memories under the same project name, and deleting those here would destroy
copies nobody on this machine has seen.

Each removed id is recorded before its request goes out. If the project is
included again, the server calls these memories forgotten, and pull needs the
record to know that they must come back instead of going to Trash here.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from poppy.engine.interface import RetrievalEngine
from poppy.sync.choice import project_key
from poppy.sync.client import TragsClient, TragsRateLimitError
from poppy.sync.serializer import is_tombstone
from poppy.tombstones import TombstoneStore

MAX_WAITS = 5


def ids_here(engine: RetrievalEngine, keys: set[str]) -> set[str]:
    """This machine's memories in these projects."""
    return {m.id for m in engine.list_all(filters=None, limit=10**9) if project_key(m.project) in keys}


def still_on_server(client: TragsClient, ids: set[str]) -> list[str]:
    """Which of these the server holds now. Asks it, since sync's own record can lag behind."""
    if not ids:
        return []
    return sorted({row["id"] for row in client.iter_all_since(None) if row.get("id") in ids and not is_tombstone(row)})


def remove(
    ids: list[str],
    tombstones: TombstoneStore,
    client: TragsClient,
    *,
    on_wait: Callable[[float, int, int], None] | None = None,
) -> None:
    """Delete these on the server. Safe to run again after it was stopped halfway."""
    for done, memory_id in enumerate(ids):
        tombstones.note_removal(memory_id, client.base_url)
        for attempt in range(MAX_WAITS + 1):
            try:
                client.delete(memory_id)
                break
            except TragsRateLimitError as exc:
                if attempt == MAX_WAITS:
                    raise
                if on_wait is not None:
                    on_wait(exc.retry_after, done, len(ids))
                time.sleep(exc.retry_after)
