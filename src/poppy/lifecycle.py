"""Memory lifecycle helpers: TTL parsing, edit, supersede.

These compose the RetrievalEngine ABC with the UI's TombstoneStore so supersede
moves the old memory to Trash, where it stays restorable while its replacement
exists. CLI and MCP both call into here so the behavior stays identical.
"""

from __future__ import annotations

import sqlite3
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from poppy.engine.interface import RetrievalEngine
from poppy.models import Memory


def parse_ttl(text: str) -> timedelta:
    """Parse a TTL string like '30d', '12h', '1w3d', or a bare integer (days).

    Raises ValueError on negative, zero, or unparseable input.
    """
    s = text.strip().lower()
    echoed = text[:40] + ("..." if len(text) > 40 else "")
    if not s:
        raise ValueError("empty TTL")
    # Bound integer conversion and scanning for unusually large user input.
    if len(s) > 1024:
        raise ValueError(f"unparseable TTL: {echoed!r} (use forms like 30d, 12h, 1w3d)")

    if s.isdigit():
        try:
            days = int(s)
        except ValueError:
            # isdigit also accepts characters that int cannot convert.
            digits = echoed if len(text) > 40 else s
            raise ValueError(f"invalid literal for int() with base 10: {digits!r}") from None
        if days <= 0:
            raise ValueError(f"TTL must be positive: {echoed!r}")
        try:
            return timedelta(days=days)
        except OverflowError:
            raise ValueError(f"TTL too large: {echoed!r}") from None

    units = {"w": "weeks", "d": "days", "h": "hours", "m": "minutes", "s": "seconds"}
    matches = []
    valid = True
    i = 0
    while i < len(s):
        if s[i].isspace():
            i += 1
            continue
        if not s[i].isdecimal():
            valid = False
            i += 1
            continue
        start = i
        while i < len(s) and s[i].isdecimal():
            i += 1
        number = s[start:i]
        while i < len(s) and s[i].isspace():
            i += 1
        if i < len(s) and s[i] in units:
            matches.append((number, s[i]))
            i += 1
        else:
            valid = False

    # Keep scanning malformed input to distinguish no terms from stray text.
    if not matches:
        raise ValueError(f"unparseable TTL: {echoed!r} (use forms like 30d, 12h, 1w3d)")
    if not valid:
        raise ValueError(f"unparseable TTL: {echoed!r}")

    total = timedelta()
    try:
        for n, u in matches:
            total += timedelta(**{units[u]: int(n)})
    except OverflowError:
        raise ValueError(f"TTL too large: {echoed!r}") from None
    if total.total_seconds() <= 0:
        raise ValueError(f"TTL must be positive: {echoed!r}")
    return total


def parse_expires_at(text: str) -> datetime:
    """Parse an ISO-8601 datetime string. Naive datetimes are assumed UTC.

    Rejects a timestamp whose UTC form falls outside the representable range.
    ``fromisoformat`` accepts ``9999-12-31T23:59:59-05:00``, but that instant is
    year 10000 in UTC, so nothing downstream can normalise it — the store keeps it
    verbatim and every comparison against it is a wall-clock guess. This is the
    write boundary (``remember``, ``edit``, ``--expires-at``, ``--since``), so the
    value is refused here with a message the CLI turns into a BadParameter.
    """
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    try:
        dt.astimezone(timezone.utc)
    except OverflowError:
        raise ValueError(
            f"{text!r} is outside the range Poppy can store: its UTC form falls before year 1 or after year 9999"
        ) from None
    return dt


def parse_since(text: str, *, now: datetime | None = None) -> datetime:
    """Parse a --since value into an inclusive lower bound for created_at.

    Accepts either an ISO-8601 date/datetime ('2026-06-01',
    '2026-06-01T12:00:00') or a relative duration in TTL syntax ('7d',
    '12h', '1w3d', bare integer = days) meaning "the last N". Naive
    datetimes are assumed UTC. Raises ValueError on unparseable input.
    """
    s = text.strip()
    if not s:
        raise ValueError("empty --since value")
    try:
        return parse_expires_at(s)
    except ValueError:
        pass
    try:
        # A duration reaching back before year 1 is refused like unparseable input.
        return (now or datetime.now(timezone.utc)) - parse_ttl(s)
    except (ValueError, OverflowError):
        raise ValueError(
            f"invalid --since value: {text!r} (use an ISO date like 2026-06-01 or a duration like 7d, 12h, 1w3d)"
        ) from None


def resolve_expiry(
    ttl: str | None,
    expires_at: str | None,
    *,
    now: datetime | None = None,
) -> datetime | None:
    """Resolve --ttl / --expires-at into a datetime, or None if neither given.

    Mutually exclusive — caller should validate beforehand. Returns None if both
    are None so callers can pass through unchanged.
    """
    if ttl and expires_at:
        raise ValueError("--ttl and --expires-at are mutually exclusive")
    if ttl is None and expires_at is None:
        return None
    base = now or datetime.now(timezone.utc)
    if ttl is not None:
        # A --ttl far enough out runs off the end of the calendar. Refused like an
        # out-of-range --expires-at rather than escaping as an OverflowError the
        # CLI does not catch.
        try:
            return base + parse_ttl(ttl)
        except OverflowError:
            raise ValueError(f"--ttl {ttl!r} lands after year 9999, which Poppy cannot store") from None
    return parse_expires_at(expires_at)  # type: ignore[arg-type]


@dataclass
class EditResult:
    memory: Memory
    changed: bool


def edit_memory(
    engine: RetrievalEngine,
    memory_id: str,
    *,
    content: str | None = None,
    memory_type: str | None = None,
    project: str | None = None,
    expires_at: datetime | None = None,
    clear_expiry: bool = False,
    project_unset: bool = False,
    poppy_dir: Path | None = None,
) -> EditResult:
    """Apply a partial update to an existing memory. Preserves id, created_at, source.

    `project_unset=True` clears project to None (since `project=None` means "don't change").
    `clear_expiry=True` clears expires_at to None (since `expires_at=None` means "don't change").

    ``poppy_dir`` puts the read-decide-write under the store's write gate. A
    forget in another process landing between the read and the ingest would
    otherwise be undone: the edit writes the row it read back, so text the
    user just deleted is recallable again. Callers that
    know the store pass it; library callers without one run ungated as before.
    """
    from poppy.db import write_gate

    with write_gate(poppy_dir) if poppy_dir is not None else nullcontext():
        return _edit_memory(
            engine,
            memory_id,
            content=content,
            memory_type=memory_type,
            project=project,
            expires_at=expires_at,
            clear_expiry=clear_expiry,
            project_unset=project_unset,
        )


def _edit_memory(
    engine: RetrievalEngine,
    memory_id: str,
    *,
    content: str | None,
    memory_type: str | None,
    project: str | None,
    expires_at: datetime | None,
    clear_expiry: bool,
    project_unset: bool,
) -> EditResult:
    from poppy.tombstones import stamp_after

    existing = engine.get(memory_id)
    if existing is None:
        raise KeyError(f"memory not found: {memory_id}")

    if expires_at is not None and clear_expiry:
        raise ValueError("expires_at and clear_expiry are mutually exclusive")

    new_content = content if content is not None else existing.content
    new_type = memory_type if memory_type is not None else existing.memory_type
    if project_unset:
        new_project = None
    elif project is not None:
        new_project = project
    else:
        new_project = existing.project
    if clear_expiry:
        new_expires = None
    elif expires_at is not None:
        new_expires = expires_at
    else:
        new_expires = existing.expires_at

    changed = (
        new_content != existing.content
        or new_type != existing.memory_type
        or new_project != existing.project
        or new_expires != existing.expires_at
    )
    if not changed:
        return EditResult(memory=existing, changed=False)

    updated = Memory(
        id=existing.id,
        content=new_content,
        memory_type=new_type,
        source=existing.source,
        project=new_project,
        related_to=existing.related_to,
        created_at=existing.created_at,
        # Later than the version it edits, even when this device's clock is behind
        # the one that stamped it, or the server would ignore the edit as old.
        updated_at=stamp_after(existing),
        confidence=existing.confidence,
        expires_at=new_expires,
    )
    engine.ingest(updated)
    return EditResult(memory=updated, changed=True)


@dataclass
class SupersedeResult:
    new_id: str
    old_id: str
    tombstoned: bool


def supersede_memory(
    engine: RetrievalEngine,
    new_memory: Memory,
    old_id: str,
    *,
    poppy_dir: Path,
) -> SupersedeResult:
    """Tombstone the old memory and ingest the new, linking them via related_to.

    The tombstone makes supersede reversible: `poppy ui` or `poppy restore` can
    bring the old back for as long as the new one exists.
    """
    from poppy.db import write_gate

    # Under the write gate for the whole sequence: the snapshot, the delete of
    # the old row and the ingest of the new one. A restore or forget from
    # another process between any two of them would leave the old text
    # half-redacted.
    with write_gate(poppy_dir):
        return _supersede_memory(engine, new_memory, old_id)


def _supersede_memory(
    engine: RetrievalEngine,
    new_memory: Memory,
    old_id: str,
) -> SupersedeResult:
    from poppy.tombstones import TombstoneStore

    old = engine.get(old_id)
    if old is None:
        raise KeyError(f"memory not found: {old_id}")

    related = list(new_memory.related_to)
    if old_id not in related:
        related.append(old_id)
    new_memory.related_to = related

    def archive(conn: sqlite3.Connection) -> None:
        db_path = next(row["file"] for row in conn.execute("PRAGMA database_list") if row["name"] == "main")
        tombstones = TombstoneStore(Path(db_path or ":memory:"), connection=conn)
        tombstones.add(old, superseded_by=new_memory.id)

    engine.supersede(old_id, new_memory, before_delete=archive)

    return SupersedeResult(new_id=new_memory.id, old_id=old_id, tombstoned=True)
