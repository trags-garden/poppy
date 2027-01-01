"""Trash and sync bookkeeping storage.

Owns Trash (forgotten memories for seven days, replaced ones for as long as the
memory that replaced them exists), the per-server record of known
memory IDs, the sent marks for deletions, and the deletions a server never took.
CLI, MCP, dashboard, write_flow, and sync all use this store.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from poppy.db import apply_row_factory, write_txn
from poppy.db import connect as connect_db
from poppy.engine._origins import has_origins, record_origin
from poppy.engine._timestamps import repush_stamp, utc_iso
from poppy.models import Memory, Source

TTL_DAYS = 7

# What Trags leaves in place of the text of a memory forgotten more than
# TTL_DAYS ago. The record still deletes, but there is nothing left to restore.
WIPED_CONTENT = "[redacted]"

SCHEMA = """
CREATE TABLE IF NOT EXISTS ui_tombstones (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    project TEXT,
    source_type TEXT NOT NULL,
    source_session_id TEXT,
    source_timestamp TEXT NOT NULL,
    confidence REAL NOT NULL,
    related_to TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    tombstoned_at TEXT NOT NULL,
    superseded_by TEXT,
    memory_expires_at TEXT,
    token TEXT
);

-- IDs known through successful pushes, live pulls, or the legacy backfill.
CREATE TABLE IF NOT EXISTS sync_remote_memories (
    id TEXT NOT NULL,
    remote_url TEXT NOT NULL,
    PRIMARY KEY (id, remote_url)
);

-- Deletions a remote holding the memory never acknowledged (it refused them, or
-- the user moved to another server), kept after their Trash entry ages out so
-- pull does not bring the memory back. Holds no memory text and never ages.
CREATE TABLE IF NOT EXISTS sync_suppressed_deletions (
    id TEXT NOT NULL,
    remote_url TEXT NOT NULL,
    deleted_at TEXT NOT NULL,
    PRIMARY KEY (id, remote_url)
);

-- When a person last restored a memory, here or on another device. Forgetting
-- beats any edit, so sync needs this to tell a restore from an edit.
CREATE TABLE IF NOT EXISTS sync_restores (
    id TEXT PRIMARY KEY,
    restored_at TEXT NOT NULL
);

-- Memories taken off a server because their project was left out of sync, while
-- this machine kept its copies. Lets sync put them back if it is included again.
CREATE TABLE IF NOT EXISTS sync_removals (
    id TEXT NOT NULL,
    remote_url TEXT NOT NULL,
    PRIMARY KEY (id, remote_url)
);
"""

# Any local write of a memory ID (a restore pulled from another device, an
# import, a re-create) ends its suppression, atomically with the write.
SUPPRESSION_TRIGGER = """
CREATE TRIGGER IF NOT EXISTS sync_suppressed_deletions_clear AFTER INSERT ON memories BEGIN
    DELETE FROM sync_suppressed_deletions WHERE id = new.id;
END
"""


def _migrate_columns(conn: sqlite3.Connection) -> None:
    """Idempotently add columns ui_tombstones gained after its first release.

    ``superseded_by`` came with lifecycle work; ``memory_expires_at`` is the
    tombstoned memory's own TTL. It is named apart from
    ``Tombstone.expires_at``, which is the restore-window deadline — two
    different clocks. Without the column a TTL'd memory came back permanent on
    restore and pushed ``expires_at: null`` to the cloud. ``token`` identifies
    one particular tombstone: ``tombstoned_at`` is a wall clock and two deletes
    of the same memory can land on the same value, so a conditional delete keyed
    on the timestamp can remove a replacement it never read. Rows written before
    the column get a token backfilled, so the conditional delete works for them
    too. ``kept_at`` is described on :class:`Tombstone`.
    """
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(ui_tombstones)").fetchall()}
    for name, definition in (
        ("superseded_by", "TEXT"),
        ("memory_expires_at", "TEXT"),
        ("token", "TEXT"),
        ("rejected_remotes", "TEXT NOT NULL DEFAULT '{}'"),
        ("kept_at", "TEXT"),
    ):
        if name in cols:
            continue
        try:
            conn.execute(f"ALTER TABLE ui_tombstones ADD COLUMN {name} {definition}")
        except Exception as exc:
            # The check and the ALTER are not atomic across processes: the UI,
            # the CLI and the autosync worker can open the store at the same
            # moment and all see the column missing. Whoever loses that race
            # gets "duplicate column name", which means the migration is done,
            # not that the store is broken.
            #
            # Matched on the message rather than on sqlite3.OperationalError: an
            # encrypted store runs on the SQLCipher driver, whose OperationalError
            # is a different class entirely, so a typed except would let the loser
            # abort startup on exactly the stores that can least afford it.
            if "duplicate column name" not in str(exc).lower():
                raise
    # Backfill tokens for rows written before the column existed, so the
    # conditional delete matches them too. Probed first: this runs on every store
    # open, and an unconditional UPDATE would take a write lock every time.
    if conn.execute("SELECT 1 FROM ui_tombstones WHERE token IS NULL LIMIT 1").fetchone() is not None:
        # randomblob gives each row its own token in one statement.
        with write_txn(conn):
            conn.execute("UPDATE ui_tombstones SET token = lower(hex(randomblob(16))) WHERE token IS NULL")


def stamp_after(memory: Memory) -> datetime:
    """When a change made here happens: now, but always later than the version it changes.

    That version can carry another device's clock, or the server's, and this
    device's clock can run behind both. An edit or deletion stamped earlier than
    what it changes would look like old news to the server.
    """
    return max(datetime.now(timezone.utc), utc(memory.updated_at) + timedelta(microseconds=1))


def utc(when: datetime) -> datetime:
    """A stored timestamp as UTC-aware. Naive ones, left by old builds, are UTC."""
    return when if when.tzinfo is not None else when.replace(tzinfo=timezone.utc)


@dataclass
class Tombstone:
    memory: Memory
    tombstoned_at: datetime
    superseded_by: str | None = None
    # Unique per write, unlike tombstoned_at: identifies THIS tombstone so a
    # conditional delete cannot remove a replacement written in the same tick.
    token: str | None = None
    sent_remotes: set[str] = field(default_factory=set)
    rejected_remotes: set[str] = field(default_factory=set)
    # Set when the deletion came from another device but the text is this
    # device's own, because the server's copy lacks it: an edit that lost to the
    # forget, or text the server has already wiped. The restore window starts
    # here, since the forget itself can be older than TTL_DAYS by then.
    kept_at: datetime | None = None

    @property
    def expires_at(self) -> datetime | None:
        """When the restore window closes. ``None`` for a replaced memory, which has none."""
        if self.superseded_by is not None:
            return None
        return (self.kept_at or self.tombstoned_at) + timedelta(days=TTL_DAYS)

    @property
    def wiped(self) -> bool:
        """The text is gone, so there is nothing to show or restore."""
        return self.memory.content == WIPED_CONTENT


class TombstoneStore:
    """Manages the `ui_tombstones` sidecar table in the Poppy SQLite DB."""

    def __init__(self, db_path: Path, *, connection: sqlite3.Connection | None = None) -> None:
        """Pass an engine connection to initialize and write within its transaction."""
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = connection if connection is not None else connect_db(db_path, check_same_thread=False)
        apply_row_factory(self._conn)
        with self._lock, write_txn(self._conn):
            # executescript commits an open transaction, so execute the schema
            # statements separately when joining an engine's supersede.
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    self._conn.execute(statement)
            _migrate_columns(self._conn)
            self._migrate_sync_provenance()
            # The engine owns `memories`. A store opened before it exists has no live
            # rows to clear yet; the next open adds the trigger.
            if self._conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories'").fetchone():
                self._conn.execute(SUPPRESSION_TRIGGER)

    def _migrate_sync_provenance(self) -> None:
        """Backfill once, atomically with the sent_remotes column as the marker.

        Before this version every deletion was sent regardless of provenance.
        Treat every pre-upgrade memory and tombstone as known to every remote
        present at upgrade, reproducing main's behavior for old data without a
        regression. Watermarks cannot reconstruct which IDs reached the cloud.
        Per-ID provenance applies in full to memories created after upgrade and to stores
        with no remote at upgrade, whose known IDs start empty.

        Unreadable state aborts before the marker is added, allowing a retry after
        repair. Absent state means no remotes. File-backed DBs load state beside
        the resolved database path; in-memory DBs never load sync state.
        """
        from poppy.sync.state import SyncState, load

        def columns(table: str) -> set[str]:
            return {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})")}

        if "sent_remotes" in columns("ui_tombstones"):
            return
        with write_txn(self._conn):
            cols = columns("ui_tombstones")
            if "sent_remotes" in cols:  # Another opener completed the migration.
                return
            state = SyncState()
            if str(self._db_path) != ":memory:":
                try:
                    state = load(self._db_path.resolve().parent, strict=True)
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    raise RuntimeError(
                        f"Cannot migrate sync provenance: unable to load {self._db_path.parent / 'sync_state.json'}. "
                        "Repair the sync state and reopen the store; migration has not been marked complete."
                    ) from exc
            self._conn.execute("ALTER TABLE ui_tombstones ADD COLUMN sent_remotes TEXT NOT NULL DEFAULT '{}'")
            if "sync_evidence" in cols:
                # Preserve acknowledgements from prerelease stores, not the
                # pending/unseen guesses that this design replaces.
                self._conn.execute("""UPDATE ui_tombstones SET sent_remotes = (
                    SELECT json_group_object(key, 1) FROM json_each(sync_evidence) WHERE value = 'sent'
                )""")
                self._conn.execute("ALTER TABLE ui_tombstones DROP COLUMN sync_evidence")
            live_cols = columns("memories")
            for url in state.remotes:
                self._conn.execute(
                    "INSERT OR IGNORE INTO sync_remote_memories (id, remote_url) SELECT id, ? FROM ui_tombstones",
                    (url,),
                )
                if live_cols:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO sync_remote_memories (id, remote_url) SELECT id, ? FROM memories",
                        (url,),
                    )
            # Never infer sent acknowledgements from legacy watermarks: older
            # clients could advance them incorrectly. Legacy deletions re-send
            # once; upserts are idempotent, as on main's watermark-reset replay.
            self._conn.execute("""INSERT OR IGNORE INTO sync_remote_memories (id, remote_url)
                SELECT t.id, sent.key FROM ui_tombstones t, json_each(t.sent_remotes) sent""")

    def add(
        self,
        memory: Memory,
        *,
        superseded_by: str | None = None,
        tombstoned_at: datetime | None = None,
        sent_to: str | None = None,
        kept_at: datetime | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> Tombstone:
        """Record a soft-delete.

        ``tombstoned_at`` is WHEN THE DELETION HAPPENED. A deletion this device
        is making leaves it None and gets now. A deletion PULLED from another
        device must pass the incoming one: stamping receipt time turns a delete
        that happened yesterday into a brand-new one, and push then sends it back
        up as newer than anything written in between — overwriting an
        independent note another device wrote while the pull was in flight.
        Pass ``sent_to`` for a pulled deletion so creation and its
        acknowledgement are atomic; it must never be re-announced to its source.
        Pass ``kept_at`` when a pulled deletion files this device's own text.
        Pass ``connection`` to join an engine transaction, including its rollback.
        """
        # Stored as UTC text: `purge_expired` compares this column with the
        # push watermark as strings, and one instant must have one spelling.
        now = (tombstoned_at or stamp_after(memory)).astimezone(timezone.utc)
        token = uuid.uuid4().hex
        conn = connection if connection is not None else self._conn
        with self._lock, write_txn(conn):
            # Never backwards. A local forget at 14:00 followed by a pull of an
            # older cloud deletion at 12:00 must leave the record saying 14:00 —
            # a downgraded deletion, once pushed, loses to another device's 13:00
            # recreation and lets the forgotten content come back on the next
            # pull. And the STRICTLY OLDER deletion's snapshot is not written
            # either: it describes an earlier life of the id, so replacing the
            # snapshot would put that older text in Trash in place of the memory
            # the user actually deleted at 14:00, restorable, and on the wire.
            # An equal or newer deletion replaces the row as before.
            # Only a PULLED deletion can be the older one: a deletion this device
            # is making now always snapshots the row it is about to remove, or
            # a clock-skewed record from elsewhere would leave the memory the
            # user just forgot with no way back.
            existing = conn.execute("SELECT tombstoned_at FROM ui_tombstones WHERE id = ?", (memory.id,)).fetchone()
            if (
                tombstoned_at is not None
                and existing is not None
                and datetime.fromisoformat(existing["tombstoned_at"]) > now
            ):
                kept = self.get(memory.id)
                if kept is not None:
                    return kept
            sent_remotes = {sent_to.rstrip("/")} if sent_to else set()
            conn.execute(
                """INSERT OR REPLACE INTO ui_tombstones (
                    id, content, memory_type, project, source_type, source_session_id,
                    source_timestamp, confidence, related_to, created_at, updated_at, tombstoned_at,
                    superseded_by, memory_expires_at, token, sent_remotes, kept_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    memory.id,
                    memory.content,
                    memory.memory_type,
                    memory.project,
                    memory.source.type,
                    memory.source.session_id,
                    # The snapshot's own stamps are normalised too: `restore`
                    # writes them straight back into `memories`, so a row that
                    # went into Trash with a non-UTC offset would come out of it
                    # carrying one.
                    utc_iso(memory.source.timestamp),
                    memory.confidence,
                    json.dumps(memory.related_to),
                    utc_iso(memory.created_at),
                    utc_iso(memory.updated_at),
                    now.isoformat(),
                    superseded_by,
                    utc_iso(memory.expires_at),
                    token,
                    json.dumps(dict.fromkeys(sent_remotes, 1)),
                    utc_iso(kept_at),
                ),
            )
            # A pulled deletion can be the first this computer hears of a memory,
            # and restoring it must not show it in another project's folder.
            if has_origins(conn):
                record_origin(conn, memory)
        return Tombstone(
            memory=memory,
            tombstoned_at=now,
            superseded_by=superseded_by,
            token=token,
            sent_remotes=sent_remotes,
            kept_at=kept_at,
        )

    def note_restore(self, memory_id: str, when: datetime) -> None:
        """Record that a person restored this memory. Never moves backwards."""
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT INTO sync_restores (id, restored_at) VALUES (?, ?)
                ON CONFLICT (id) DO UPDATE SET restored_at = MAX(restored_at, excluded.restored_at)""",
                (memory_id, utc_iso(when)),
            )

    def restored_at(self, memory_id: str) -> datetime | None:
        """When a person last restored this memory, or ``None`` if nobody has."""
        with self._lock:
            row = self._conn.execute("SELECT restored_at FROM sync_restores WHERE id = ?", (memory_id,)).fetchone()
        return datetime.fromisoformat(row["restored_at"]) if row else None

    def project_origin(self, memory: Memory) -> str | None:
        """The git address to sync with this memory, or ``None`` when there is none.

        An address that is a folder on this computer stays here, and so does one
        from before the memory moved to another project.
        """
        with self._lock:
            if not has_origins(self._conn):
                return None
            row = self._conn.execute(
                "SELECT origin FROM memory_origins WHERE id = ? AND project = ? AND origin NOT LIKE '/%'",
                (memory.id, memory.project),
            ).fetchone()
        # Never the shape of an address, but it could be a login.
        return row["origin"] if row and not re.search(r"[@:?%]", row["origin"].partition("#")[0]) else None

    def note_removal(self, memory_id: str, remote_url: str) -> None:
        """Record that this memory leaves the remote but stays here."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO sync_removals (id, remote_url) VALUES (?, ?)",
                (memory_id, remote_url.rstrip("/")),
            )

    def removals(self, remote_url: str) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT id FROM sync_removals WHERE remote_url = ?", (remote_url.rstrip("/"),))
            return {row["id"] for row in rows}

    def clear_removals(self, memory_ids: set[str], remote_url: str) -> None:
        if not memory_ids:
            return
        with self._lock, self._conn:
            self._conn.executemany(
                "DELETE FROM sync_removals WHERE id = ? AND remote_url = ?",
                [(mid, remote_url.rstrip("/")) for mid in memory_ids],
            )

    def known_ids(self, remote_url: str) -> set[str]:
        """IDs this remote is known to hold, independent of local edits/deletes."""
        with self._lock:
            return {
                row["id"]
                for row in self._conn.execute(
                    "SELECT id FROM sync_remote_memories WHERE remote_url = ?", (remote_url.rstrip("/"),)
                )
            }

    def note_remote_memories(self, memory_ids: set[str], remote_url: str) -> None:
        """Commit a push/pull's known IDs together, before its watermark."""
        if not memory_ids:
            return
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR IGNORE INTO sync_remote_memories (id, remote_url) VALUES (?, ?)",
                [(mid, remote_url.rstrip("/")) for mid in memory_ids],
            )

    def suppressed_deletion(self, memory_id: str, remote_url: str) -> datetime | None:
        """When this remote refused to delete the ID, if its Trash entry has since aged out."""
        with self._lock:
            row = self._conn.execute(
                "SELECT deleted_at FROM sync_suppressed_deletions WHERE id = ? AND remote_url = ?",
                (memory_id, remote_url.rstrip("/")),
            ).fetchone()
        return datetime.fromisoformat(row["deleted_at"]) if row else None

    def mark_sent(self, tombstones: list[Tombstone], remote_url: str) -> None:
        """Acknowledge a batch without clearing any concurrent replacements."""
        if not tombstones:
            return
        path = "$." + json.dumps(remote_url.rstrip("/"))
        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE ui_tombstones SET sent_remotes = json_set(sent_remotes, ?, 1) WHERE id = ? AND token = ?",
                [(path, ts.memory.id, ts.token) for ts in tombstones],
            )

    def mark_rejected(self, tombstones: list[Tombstone], remote_url: str) -> int:
        """Record permanent refusals for these deletions; count only new marks."""
        if not tombstones:
            return 0
        path = "$." + json.dumps(remote_url.rstrip("/"))
        with self._lock, self._conn:
            cursor = self._conn.executemany(
                """UPDATE ui_tombstones SET rejected_remotes = json_set(rejected_remotes, ?, 1)
                WHERE id = ? AND token = ? AND json_extract(rejected_remotes, ?) IS NULL""",
                [(path, ts.memory.id, ts.token, path) for ts in tombstones],
            )
            return cursor.rowcount

    def repush_stamp(self) -> str | None:
        """When the UTC rewrite moved a push candidate here, or None if it never did.

        Read through the store because that is where the fact lives: it is a
        property of this SQLite file, and both tables it concerns are in here. What
        each REMOTE has done about it lives in ``sync_state.json`` instead, keyed by
        URL — nothing here is ever cleared.
        """
        with self._lock:
            return repush_stamp(self._conn)

    def remove(self, memory_id: str, *, token: str | None = None) -> bool:
        """Delete a tombstone; returns whether a row was actually removed.

        Pass the ``token`` of the tombstone you read to make the delete
        conditional on it still being that one. Sync's pull needs that: between
        reading a tombstone and clearing it, a concurrent local delete can
        replace it, and a delete by id alone would silently swallow that fresh
        deletion. The token, not ``tombstoned_at``, is what makes the condition
        safe — two deletes of one memory can share a wall-clock timestamp.
        """
        with self._lock:
            if token is None:
                cursor = self._conn.execute("DELETE FROM ui_tombstones WHERE id = ?", (memory_id,))
            else:
                cursor = self._conn.execute(
                    "DELETE FROM ui_tombstones WHERE id = ? AND token = ?",
                    (memory_id, token),
                )
            self._conn.commit()
            return cursor.rowcount > 0

    def get(self, memory_id: str) -> Tombstone | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ui_tombstones WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_tombstone(row)

    def list_all(self) -> list[Tombstone]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM ui_tombstones ORDER BY tombstoned_at DESC").fetchall()
        return [self._row_to_tombstone(r) for r in rows]

    def list_restorable(self) -> list[Tombstone]:
        """What a person sees as Trash: every deletion that still has its text."""
        return [ts for ts in self.list_all() if not ts.wiped]

    def purge_expired(
        self,
        *,
        pushed_through: str | None,
        require_sent: bool = False,
        keep_unknown: bool = False,
        current_remote: str | None = None,
    ) -> int:
        """Age out records past the restore window. Returns ui tombstones purged.

        A replaced memory has no such window: nobody asked for it to go, so it
        stays while the memory that replaced it exists, live or in Trash, and
        leaves once that one is gone for good or its own expiry has passed.

        A tombstone is the ONLY thing that carries a deletion to the cloud: push
        sends deletions as tombstones and nothing else. Age alone must not remove
        one that may still need to reach a remote: a laptop offline for a
        fortnight, an unconfigured remote or a revoked key all leave week-old
        tombstones that have never been sent, and dropping them leaves the
        cloud row live for the next pull to
        re-ingest. The forgotten memory comes back.

        ``pushed_through`` is the point up to which deletions no longer need to
        be kept. Both callers pass the current time and set ``require_sent``:

        * ``sync``, after pull and push, purges deletions its own remote has
          acknowledged, independent of the live watermark. Its pull records
          remote-held IDs before the purge, so IDs that remote does not hold
          can age out after seven days.
        * the local dashboard, on startup, uses the same acknowledgements for
          the configured remote. With sync configured, it also sets
          ``keep_unknown`` to leave IDs that remote is not known to hold for
          sync's pull to discover: a lost upload response can leave a remote
          copy with no local record of it.

        ``current_remote`` is the sync server in use now. A deletion it has
        acknowledged, or refused for good, no longer waits on any other remote:
        servers the user stopped using keep their rows in
        ``sync_remote_memories`` (switching back still sends the deletion while
        it is in Trash) but no longer hold Trash open. Without it, as when the
        dashboard has no remote configured, every remote known to hold the
        memory has to acknowledge or refuse the deletion first.

        ``keep_unknown`` defaults to false. When true, IDs the current remote
        (or, without one, any remote) is not known to hold are kept regardless
        of age, until a sync to that remote records what it holds. A deletion
        known only to a server no longer in use therefore stays in Trash until
        the next sync. When no remote key is resolvable, the dashboard leaves
        ``keep_unknown`` false so unknown IDs age out after seven days; known
        but unsent deletions are still kept by ``require_sent``.

        A purged deletion leaves a content-free suppression record for every
        remote known to hold the memory that never acknowledged it (refused, or
        a server no longer in use), written in the same transaction, so pull
        does not bring the memory back from that remote.

        The argument is required, with no default. Passing ``None`` purges
        nothing, which is the safe answer for a caller that cannot tell which
        situation it is in, but it has to be said out loud, because a caller
        that silently got the no-op would believe it had aged Trash out.
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=TTL_DAYS)).isoformat()
        # The purge bound is compared with stored UTC text, so it gets the same
        # spelling: `12:00+02:00` is 10:00Z, and as raw text it would purge an
        # 11:00Z record that has not been acknowledged.
        pushed_through = utc_iso(pushed_through)
        if pushed_through is None:
            return 0
        current_remote = current_remote.rstrip("/") if current_remote else None
        replaced = ""
        if self._conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories'").fetchone():
            replaced = """AND (ui_tombstones.superseded_by IS NULL
                OR ui_tombstones.memory_expires_at <= ?
                OR NOT EXISTS (SELECT 1 FROM memories m WHERE m.id = ui_tombstones.superseded_by)
                AND ui_tombstones.superseded_by NOT IN (SELECT id FROM ui_tombstones))"""
        expired = f"""COALESCE(ui_tombstones.kept_at, ui_tombstones.tombstoned_at) < ?
            AND ui_tombstones.tombstoned_at <= ?
            {replaced}
            AND (? = 0 OR NOT EXISTS (
                SELECT 1 FROM sync_remote_memories known
                WHERE known.id = ui_tombstones.id AND (? IS NULL OR known.remote_url = ?)
                AND NOT EXISTS (
                    SELECT 1 FROM json_each(ui_tombstones.sent_remotes) sent
                    WHERE sent.key = known.remote_url)
                AND NOT EXISTS (
                    SELECT 1 FROM json_each(ui_tombstones.rejected_remotes) rejected
                    WHERE rejected.key = known.remote_url)))
            AND (? = 0 OR EXISTS (
                SELECT 1 FROM sync_remote_memories known
                WHERE known.id = ui_tombstones.id AND (? IS NULL OR known.remote_url = ?)))"""
        params = (
            cutoff,
            pushed_through,
            *([utc_iso(datetime.now(timezone.utc))] if replaced else []),
            require_sent,
            current_remote,
            current_remote,
            keep_unknown,
            current_remote,
            current_remote,
        )
        with self._lock, self._conn:
            self._conn.execute(
                f"""INSERT OR REPLACE INTO sync_suppressed_deletions (id, remote_url, deleted_at)
                SELECT ui_tombstones.id, unsent.remote_url, ui_tombstones.tombstoned_at
                FROM ui_tombstones JOIN sync_remote_memories unsent ON unsent.id = ui_tombstones.id
                WHERE NOT EXISTS (
                    SELECT 1 FROM json_each(ui_tombstones.sent_remotes) sent WHERE sent.key = unsent.remote_url)
                AND {expired}""",
                params,
            )
            purged = self._conn.execute(f"DELETE FROM ui_tombstones WHERE {expired}", params).rowcount
            # Kept while the memory was in Trash, so that a restore brings it back.
            if purged and has_origins(self._conn):
                self._conn.execute(
                    """DELETE FROM memory_origins WHERE id NOT IN (SELECT id FROM memories)
                    AND id NOT IN (SELECT id FROM ui_tombstones)"""
                )
            return purged

    @staticmethod
    def _row_to_tombstone(row: sqlite3.Row) -> Tombstone:
        keys = row.keys()
        raw_expiry = row["memory_expires_at"] if "memory_expires_at" in keys else None
        memory = Memory(
            id=row["id"],
            content=row["content"],
            memory_type=row["memory_type"],
            source=Source(
                type=row["source_type"],
                session_id=row["source_session_id"],
                timestamp=datetime.fromisoformat(row["source_timestamp"]),
            ),
            project=row["project"],
            related_to=json.loads(row["related_to"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            confidence=row["confidence"],
            expires_at=datetime.fromisoformat(raw_expiry) if raw_expiry else None,
        )
        return Tombstone(
            memory=memory,
            tombstoned_at=datetime.fromisoformat(row["tombstoned_at"]),
            superseded_by=row["superseded_by"] if "superseded_by" in keys else None,
            token=row["token"] if "token" in keys else None,
            sent_remotes=set(json.loads(row["sent_remotes"])),
            rejected_remotes=set(json.loads(row["rejected_remotes"])),
            kept_at=datetime.fromisoformat(row["kept_at"]) if row["kept_at"] else None,
        )
