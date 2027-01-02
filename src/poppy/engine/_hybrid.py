"""Shared hybrid retrieval over full memories, independent of the model runtime.

Subclasses supply embeddings and reranking. This module owns storage, full-text
indexing, and the two-stage retrieval pipeline.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from poppy.db import apply_row_factory, open_with_upgrades, write_txn
from poppy.engine._origins import ORIGINS_SCHEMA, has_origins, record_origin
from poppy.engine._timestamps import (
    TIMESTAMP_MIGRATION,
    InvalidTimestampError,
    chunked,
    expiry_passed,
    migration_applied,
    normalise_stored_timestamps,
    parse_stored_timestamp,
    unexpired_sql,
    utc_iso,
)
from poppy.engine.interface import ConsolidationResult, EngineStats, RetrievalEngine
from poppy.errors import ModelUnavailableError
from poppy.models import Filters, Memory, ScoredMemory, Source

logger = logging.getLogger(__name__)

FIRST_STAGE_K = 100
RRF_K = 60

STOPWORDS = frozenset(
    "a an the is was were be been being am are do does did have has had "
    "will would shall should may might can could of in to for on with at by "
    "from as into about between through during before after above below "
    "and or but not no nor so yet both either neither each every all any "
    "what which who whom whose when where why how that this these those "
    "i me my we us our you your he him his she her it its they them their".split()
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    enriched_content TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    project TEXT,
    source_type TEXT NOT NULL,
    source_session_id TEXT,
    source_timestamp TEXT NOT NULL,
    confidence REAL DEFAULT 1.0,
    related_to TEXT DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    id UNINDEXED,
    content
);

CREATE TRIGGER IF NOT EXISTS memory_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memory_fts(id, content) VALUES (new.id, new.enriched_content);
END;

CREATE TRIGGER IF NOT EXISTS memory_ad AFTER DELETE ON memories BEGIN
    DELETE FROM memory_fts WHERE id = old.id;
END;

CREATE TRIGGER IF NOT EXISTS memory_au AFTER UPDATE ON memories BEGIN
    DELETE FROM memory_fts WHERE id = old.id;
    INSERT INTO memory_fts(id, content) VALUES (new.id, new.enriched_content);
END;

CREATE TABLE IF NOT EXISTS memory_embeddings (
    id TEXT PRIMARY KEY,
    embedding BLOB NOT NULL
);
"""


def _tokenize_for_fts(query: str) -> str:
    words = re.findall(r"[a-zA-Z0-9]+", query.lower())
    terms = [w for w in words if w not in STOPWORDS and len(w) > 1]
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in terms)


def _speaker_of(turn: dict) -> str | None:
    speaker = turn.get("speaker")
    return speaker if isinstance(speaker, str) and speaker else None


def _text_of(turn: dict) -> str | None:
    text = turn.get("text")
    return text if isinstance(text, str) and text else None


def _enrich_full_content(content: str, session_timestamp: str | None = None) -> str:
    """Render turn lists with a preamble while preserving other list content."""
    try:
        turns = json.loads(content)
        if not isinstance(turns, list) or not any(isinstance(turn, dict) and _text_of(turn) for turn in turns):
            return content
    except (json.JSONDecodeError, TypeError):
        return content

    # Speaker metadata can be malformed; it must not prevent storing the text.
    speakers = []
    seen: set[str] = set()
    for turn in turns:
        if not isinstance(turn, dict) or _text_of(turn) is None:
            continue
        speaker = _speaker_of(turn) or "Unknown"
        if speaker not in seen:
            speakers.append(speaker)
            seen.add(speaker)

    date_str = ""
    if session_timestamp:
        try:
            dt = datetime.fromisoformat(session_timestamp)
            date_str = dt.strftime("%B %d, %Y at %I:%M %p")
        except ValueError:
            date_str = session_timestamp

    speaker_str = " and ".join(speakers) if len(speakers) <= 2 else ", ".join(speakers[:-1]) + f", and {speakers[-1]}"

    lines = []
    if date_str and speakers:
        lines.append(f"Conversation on {date_str} between {speaker_str}.")
    elif date_str:
        lines.append(f"Conversation on {date_str}.")
    elif speakers:
        lines.append(f"Conversation between {speaker_str}.")

    lines.append("")

    for turn in turns:
        if not isinstance(turn, dict) or _text_of(turn) is None:
            lines.append(turn if isinstance(turn, str) else json.dumps(turn, ensure_ascii=False))
            continue
        speaker = _speaker_of(turn) or "Unknown"
        dia_id = turn.get("dia_id", "")
        text = _text_of(turn)
        if dia_id and text:
            lines.append(f"{dia_id} {speaker}: {text}")
        elif text:
            lines.append(f"{speaker}: {text}")

    return "\n".join(lines) if lines else content


def _hybrid_store_is_current(conn: sqlite3.Connection) -> bool:
    """Whether a store already holds everything a hybrid open would write.

    Asked of a read-only probe before any lock is taken, so it answers from
    reads alone and is conservative: anything it cannot confirm counts as work
    owed, and the open takes the gate.
    """
    from poppy.engine.seed import _enriched_content_current  # noqa: PLC0415

    cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
    if "expires_at" not in cols:
        return False
    if not _enriched_content_current(conn):
        return False
    # An absent memory_embeddings table is not work: the model_id migration
    # skips it entirely, and the schema creates it with the column already there.
    embedding_cols = {row[1] for row in conn.execute("PRAGMA table_info(memory_embeddings)")}
    if embedding_cols and "model_id" not in embedding_cols:
        return False
    return has_origins(conn) and migration_applied(conn, TIMESTAMP_MIGRATION)


class HybridEngine(RetrievalEngine):
    """FTS5 and cosine retrieval followed by cross-encoder reranking."""

    apply_recall_score_floor = True

    # Subclasses override. ``model_id`` tags every BLOB this engine writes so a
    # later swap to a backend with different vectors never mixes incompatible
    # vector spaces in the shared memory_embeddings table.
    model_id: str | None = None
    _engine_name = "hybrid"
    _engine_version = "1.0.0"

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._model_error_sink: Callable[[ModelUnavailableError], None] | None = None
        # One connection, usable from any thread (the UI serves requests on a
        # pool, and sync runs on its own), so reads and write sequences are
        # serialized on this lock. Without it two threads mistake each other
        # for nested callers of ``write_txn``: the second one's write joins the first one's
        # transaction and reports success, and the first one's failure rolls it
        # back. Reentrant so a write path may call another one on the
        # same thread; seed holds the same discipline.
        self._lock = threading.RLock()
        # Opening a store that still owes its one-time upgrades is a write, and
        # several processes doing it at once collide; ``open_with_upgrades`` owns
        # that policy for both engines. A store that is already current takes no
        # lock at all, so the hook and read paths never wait on a writer.
        self._conn = open_with_upgrades(
            db_path,
            store_is_current=_hybrid_store_is_current,
            apply_upgrades=self._apply_open_time_work,
            check_same_thread=False,
        )

    @staticmethod
    def _apply_open_time_work(conn: sqlite3.Connection) -> None:
        """Bring a just-opened store up to date. Idempotent, and re-run inside the gate."""
        from poppy.engine.seed import (  # noqa: PLC0415
            _migrate_embedding_model_id,
            _migrate_enriched_content,
            _migrate_expires_at,
        )

        apply_row_factory(conn)
        conn.executescript(SCHEMA)
        conn.execute(ORIGINS_SCHEMA)
        # Order matters: expires_at and enriched_content are column-level schema
        # upgrades that must complete before any read path runs. The
        # enriched_content migration also rewires the FTS triggers to point at
        # the new column; the ingest/update paths rely on that.
        _migrate_expires_at(conn)
        _migrate_enriched_content(conn)
        _migrate_embedding_model_id(conn)
        normalise_stored_timestamps(conn)

    # --- embedding runtime seams (subclass responsibility) -----------------

    def _embed(self, text: str) -> np.ndarray:
        """Return a normalized float32 embedding for ``text``."""
        raise NotImplementedError

    def _rerank(self, query: str, docs: list[str]) -> list[float]:
        """Return one relevance score per doc (higher = more relevant)."""
        raise NotImplementedError

    @contextmanager
    def _keyword_fallback(self, exc: ModelUnavailableError) -> Iterator[RetrievalEngine]:
        from poppy.engine.seed import SeedEngine

        # Fall back per operation so the engine keeps its model identity for
        # backfill and retries lazy model loading on the next request.
        if self._model_error_sink is not None:
            self._model_error_sink(exc)
        seed = SeedEngine(self._db_path)
        try:
            yield seed
        finally:
            seed._conn.close()

    # --- row mapping / filtering ------------------------------------------

    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        expires_at_raw = row["expires_at"] if "expires_at" in row.keys() else None
        return Memory(
            id=row["id"],
            content=row["content"],
            memory_type=row["memory_type"],
            source=Source(
                type=row["source_type"],
                session_id=row["source_session_id"],
                timestamp=parse_stored_timestamp(row["source_timestamp"]),
            ),
            project=row["project"],
            related_to=json.loads(row["related_to"]),
            created_at=parse_stored_timestamp(row["created_at"]),
            updated_at=parse_stored_timestamp(row["updated_at"]),
            confidence=row["confidence"],
            expires_at=parse_stored_timestamp(expires_at_raw) if expires_at_raw else None,
        )

    def _row_to_memory_enriched(self, row: sqlite3.Row) -> Memory:
        expires_at_raw = row["expires_at"] if "expires_at" in row.keys() else None
        return Memory(
            id=row["id"],
            content=row["enriched_content"],
            memory_type=row["memory_type"],
            source=Source(
                type=row["source_type"],
                session_id=row["source_session_id"],
                timestamp=parse_stored_timestamp(row["source_timestamp"]),
            ),
            project=row["project"],
            related_to=json.loads(row["related_to"]),
            created_at=parse_stored_timestamp(row["created_at"]),
            updated_at=parse_stored_timestamp(row["updated_at"]),
            confidence=row["confidence"],
            expires_at=parse_stored_timestamp(expires_at_raw) if expires_at_raw else None,
        )

    def _passes_filters(self, mem: Memory, filters: Filters | None) -> bool:
        """Everything but the project, which the queries check themselves."""
        include_expired = bool(filters and filters.include_expired)
        if not include_expired and mem.expires_at is not None and mem.expires_at <= datetime.now(timezone.utc):
            return False
        if not filters:
            return True
        if filters.memory_type and mem.memory_type != filters.memory_type:
            return False
        if filters.since and mem.created_at < filters.since:
            return False
        if filters.min_confidence and mem.confidence < filters.min_confidence:
            return False
        return True

    # --- ingest ------------------------------------------------------------

    def embed_text_for(self, content: str, source_timestamp: str | None) -> str:
        """Render embedding text using the same UTC timestamp kept in storage."""
        return _enrich_full_content(content, utc_iso(source_timestamp))

    def _insert_memory(
        self,
        memory_id: str,
        raw_content: str,
        enriched: str,
        memory_type: str,
        project: str | None,
        source: Source,
        related_to: list[str],
        created_at: datetime,
        updated_at: datetime,
        confidence: float,
        expires_at: datetime | None = None,
        embedding: np.ndarray | None = None,
    ) -> None:
        # The vector is computed by the CALLER, outside the write transaction,
        # and passed in. Embedding is the one fallible non-database step in a
        # write: the encoder loads lazily, unloads when idle and can be missing
        # or offline, so raising it from in here aborted the write with the
        # transaction open. Still computed here when a caller omits
        # it, so a subclass or a future call site cannot write an unembedded row.
        emb_blob = (self._embed(enriched) if embedding is None else embedding).tobytes()
        # UTC text for every timestamp column, in the one canonical spelling.
        # These columns are compared AS TEXT by the push watermark filter, the
        # expiry purge and the `since` filter, so a row stamped `12:00+02:00` by
        # an importer or a research harness would sort above a later
        # `11:00+00:00` and make each of those answer wrongly.
        expires_iso = utc_iso(expires_at)
        # REPLACE resolves its conflict by deleting the old row WITHOUT firing
        # the ``memory_ad`` delete trigger (SQLite only fires it under
        # ``PRAGMA recursive_triggers``), while ``memory_ai`` still fires for the
        # new row — so a re-ingest used to leave the pre-edit enriched_content
        # standing in memory_fts next to the new text, and a redacted secret
        # stayed live in FTS/RRF retrieval. Clearing the id here is the
        # narrow fix: it is a no-op for a first insert, and it does not change
        # trigger semantics anywhere else in the store.
        self._conn.execute("DELETE FROM memory_fts WHERE id = ?", (memory_id,))
        self._conn.execute(
            """INSERT OR REPLACE INTO memories
               (id, content, enriched_content, memory_type, project, source_type,
                source_session_id, source_timestamp, confidence, related_to, created_at, updated_at,
                expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                memory_id,
                raw_content,
                enriched,
                memory_type,
                project,
                source.type,
                source.session_id,
                utc_iso(source.timestamp),
                confidence,
                json.dumps(related_to),
                utc_iso(created_at),
                utc_iso(updated_at),
                expires_iso,
            ),
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO memory_embeddings (id, embedding, model_id) VALUES (?, ?, ?)",
            (memory_id, emb_blob, self.model_id),
        )

    def supersede(
        self, old_id: str, memory: Memory, *, before_delete: Callable[[sqlite3.Connection], None] | None = None
    ) -> str:
        enriched = self.embed_text_for(memory.content, memory.source.timestamp.isoformat())
        try:
            embedding = self._embed(enriched)
        except ModelUnavailableError as exc:
            with self._keyword_fallback(exc) as seed:
                return seed.supersede(old_id, memory, before_delete=before_delete)
        with self._lock, write_txn(self._conn):
            if before_delete is not None:
                before_delete(self._conn)
            self.delete(old_id)
            self._ingest_prepared(memory, enriched, embedding)
            record_origin(self._conn, memory, replaces=old_id)
            return memory.id

    def ingest(self, memory: Memory, *, use_incoming_created_at: bool = False) -> str:
        """Store one memory with its full-content index and embedding."""
        enriched = self.embed_text_for(memory.content, memory.source.timestamp.isoformat())
        # Model loading may fail. Do it before taking the database write lock.
        try:
            embedding = self._embed(enriched)
        except ModelUnavailableError as exc:
            with self._keyword_fallback(exc) as seed:
                return seed.ingest(memory, use_incoming_created_at=use_incoming_created_at)
        return self._ingest_prepared(memory, enriched, embedding, use_incoming_created_at=use_incoming_created_at)

    def _ingest_prepared(
        self, memory: Memory, enriched: str, embedding: np.ndarray, *, use_incoming_created_at: bool = False
    ) -> str:
        with self._lock, write_txn(self._conn):
            prior = self._conn.execute("SELECT content, created_at FROM memories WHERE id = ?", (memory.id,)).fetchone()
            created_at = memory.created_at
            if not use_incoming_created_at and prior is not None and prior["content"] == memory.content:
                try:
                    created_at = datetime.fromisoformat(prior["created_at"])
                except (TypeError, ValueError):
                    pass
            self._insert_memory(
                memory.id,
                memory.content,
                enriched,
                memory.memory_type,
                memory.project,
                memory.source,
                memory.related_to,
                created_at,
                memory.updated_at,
                memory.confidence,
                memory.expires_at,
                embedding=embedding,
            )
            record_origin(self._conn, memory)
        return memory.id

    # --- retrieval ---------------------------------------------------------

    def retrieve(self, query: str, filters: Filters | None = None, limit: int = 10) -> list[ScoredMemory]:
        try:
            # Keep model inference outside the lock, but read both candidate
            # channels together so a writer cannot change rows between them.
            # shortcut: the lock also covers vector scoring and row mapping, so
            # writes wait for a full scan; fetch rows under the lock and score
            # outside it if large stores make writes noticeably slow.
            query_emb = self._embed(query)
            with self._lock:
                candidates = self._hybrid_retrieve(query, filters, k=FIRST_STAGE_K, query_emb=query_emb)
            if not candidates:
                return []

            scores = self._rerank(query, [c.memory.content for c in candidates])
        except ModelUnavailableError as exc:
            with self._keyword_fallback(exc) as seed:
                return seed.retrieve(query, filters=filters, limit=limit)

        reranked = [ScoredMemory(memory=c.memory, score=float(s)) for c, s in zip(candidates, scores)]
        reranked.sort(key=lambda x: x.score, reverse=True)
        return reranked[:limit]

    def _hybrid_retrieve(
        self, query: str, filters: Filters | None, k: int, *, query_emb: np.ndarray
    ) -> list[ScoredMemory]:
        fts_ranks: dict[str, int] = {}
        fts_query = _tokenize_for_fts(query)
        # In the queries, not in _passes_filters: in a large store, other
        # projects' matches could otherwise use up the whole LIMIT.
        clauses, params = filters.project_sql("m") if filters else ([], [])
        if filters and filters.memory_type:
            clauses.append("m.memory_type = ?")
            params.append(filters.memory_type)
        fts_limit = k * 5
        while fts_query:
            try:
                fts_rows = self._conn.execute(
                    f"""SELECT m.*, rank FROM memory_fts fts
                       JOIN memories m ON fts.id = m.id
                       WHERE {" AND ".join(["memory_fts MATCH ?", *clauses])}
                       ORDER BY rank
                       LIMIT ?""",
                    (fts_query, *params, fts_limit),
                ).fetchall()
            except Exception as exc:
                # Only FTS syntax errors mean the query cannot match anything.
                if type(exc).__name__ != "OperationalError" or not str(exc).startswith("fts5:"):
                    raise
                fts_rows = []
            fts_ranks = {}
            for row in fts_rows:
                try:
                    mem = self._row_to_memory_enriched(row)
                except InvalidTimestampError:
                    logger.debug("Skipping memory %s with an unreadable timestamp", row["id"], exc_info=True)
                    continue
                if self._passes_filters(mem, filters):
                    fts_ranks[row["id"]] = len(fts_ranks)
            # Expiry, age and confidence are checked above, after the LIMIT, so
            # read further when they removed too many of the best matches.
            if len(fts_ranks) >= k or len(fts_rows) < fts_limit:
                break
            fts_limit *= 2

        # Embedding-channel filter on engine fingerprint. Rows from another
        # engine's model are excluded from RRF here and only contribute via
        # FTS5 above until re-embedded.
        rows = self._conn.execute(
            "SELECT m.*, e.embedding FROM memories m JOIN memory_embeddings e ON m.id = e.id WHERE "
            + " AND ".join(["e.model_id = ?", *clauses]),
            (self.model_id, *params),
        ).fetchall()

        emb_scored: list[tuple[str, float, sqlite3.Row]] = []
        for row in rows:
            try:
                mem = self._row_to_memory_enriched(row)
            except InvalidTimestampError:
                logger.debug("Skipping memory %s with an unreadable timestamp", row["id"], exc_info=True)
                continue
            if not self._passes_filters(mem, filters):
                continue
            emb = np.frombuffer(row["embedding"], dtype=np.float32)
            score = float(np.dot(query_emb, emb))
            emb_scored.append((row["id"], score, row))

        emb_scored.sort(key=lambda x: x[1], reverse=True)
        emb_ranks: dict[str, int] = {mid: rank for rank, (mid, _, _) in enumerate(emb_scored)}

        all_ids = set(fts_ranks.keys()) | set(emb_ranks.keys())
        max_rank = len(all_ids) + 1

        rrf_scores: dict[str, float] = {}
        for mid in all_ids:
            fts_r = fts_ranks.get(mid, max_rank)
            emb_r = emb_ranks.get(mid, max_rank)
            rrf_scores[mid] = 1.0 / (RRF_K + fts_r) + 1.0 / (RRF_K + emb_r)

        row_map = {row["id"]: row for _, _, row in emb_scored}
        if fts_query:
            for mid in fts_ranks:
                if mid not in row_map:
                    r = self._conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()
                    if r:
                        row_map[mid] = r

        # all_ids is a set, so equal scores need a fixed order of their own.
        sorted_ids = sorted(rrf_scores, key=lambda mid: (-rrf_scores[mid], mid))[:k]
        results = []
        for mid in sorted_ids:
            row = row_map.get(mid)
            if row:
                mem = self._row_to_memory_enriched(row)
                results.append(ScoredMemory(memory=mem, score=rrf_scores[mid]))
        return results

    # --- single-item accessors / lifecycle --------------------------------

    def get(self, memory_id: str) -> Memory | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_memory(row)

    def delete(self, memory_id: str) -> bool:
        # One transaction: a failure between the row and its embedding would
        # otherwise leave a vector behind for text that is gone.
        with self._lock, write_txn(self._conn):
            cursor = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._conn.execute("DELETE FROM memory_embeddings WHERE id = ?", (memory_id,))
            return cursor.rowcount > 0

    def list_all(self, filters: Filters | None = None, limit: int = 50) -> list[Memory]:
        clauses: list[str] = []
        params: list = []
        if filters:
            project_clauses, project_params = filters.project_sql()
            clauses.extend(project_clauses)
            params.extend(project_params)
            if filters.memory_type:
                clauses.append("memory_type = ?")
                params.append(filters.memory_type)
            if filters.since:
                # created_at is stored as canonical UTC text, so the SQL string
                # comparison is only correct when the bound is spelled the same
                # way. Through the one helper that does it, so the bound and the
                # stored values can never drift apart; it also reads a naive bound
                # as UTC, the convention the rest of the store uses.
                clauses.append("created_at >= ?")
                params.append(utc_iso(filters.since))
            if filters.min_confidence:
                clauses.append("confidence >= ?")
                params.append(filters.min_confidence)
        if not (filters and filters.include_expired):
            clause, bound = unexpired_sql()
            clauses.append(clause)
            params.append(bound)
        query = "SELECT * FROM memories"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def purge_expired(self) -> int:
        """Hard-delete expired memories and their embeddings in one transaction."""
        now = datetime.now(timezone.utc)
        with self._lock, write_txn(self._conn):
            expired = [
                row[0]
                for row in self._conn.execute(
                    "SELECT id, expires_at FROM memories WHERE expires_at IS NOT NULL"
                ).fetchall()
                if expiry_passed(row[1], now)
            ]
            for batch in chunked(expired):
                placeholders = ",".join("?" * len(batch))
                self._conn.execute(f"DELETE FROM memory_embeddings WHERE id IN ({placeholders})", batch)
                self._conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", batch)
            return len(expired)

    def consolidate(self) -> ConsolidationResult:
        return ConsolidationResult(merged=0, removed=0, updated=0)

    def stats(self) -> EngineStats:
        # Counts what `list_all` shows, through the same clause: expired rows are
        # already invisible to every reader, so counting them would report a
        # total nothing in the UI or the CLI can account for.
        clause, bound = unexpired_sql()
        with self._lock:
            count = self._conn.execute(f"SELECT COUNT(*) FROM memories WHERE {clause}", (bound,)).fetchone()[0]
        storage = self._db_path.stat().st_size if self._db_path.exists() else 0
        return EngineStats(
            memory_count=count,
            storage_bytes=storage,
            engine_name=self._engine_name,
            engine_version=self._engine_version,
        )
