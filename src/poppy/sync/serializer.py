"""Memory / Tombstone ↔ Trags wire-format conversions.

Mirrors the JSON body the Trags sync API expects for a memory row (that API is
implemented server-side, in a separate private repository, not this one):
  id, content, memory_type, project,
  source_type, source_session_id, source_timestamp,
  confidence, related_to, expires_at, superseded_by,
  created_at, updated_at, deleted_at, restored_at, project_origin

`restored_at` and `project_origin` are added by push, because they are not part
of the memory itself.

Mapping rules:
  Live Memory             → deleted_at=null, superseded_by=null
  Tombstone (plain)       → deleted_at=tombstoned_at, superseded_by=null
  Tombstone (superseded)  → deleted_at=tombstoned_at, superseded_by=<id>
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime

from poppy.engine._timestamps import utc_iso
from poppy.models import Memory, Source
from poppy.project import ProjectName
from poppy.tombstones import Tombstone


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def memory_to_wire(memory: Memory) -> dict:
    return {
        "id": memory.id,
        "content": memory.content,
        "memory_type": memory.memory_type,
        "project": memory.project,
        "source_type": memory.source.type,
        "source_session_id": memory.source.session_id,
        "source_timestamp": _iso(memory.source.timestamp),
        "confidence": memory.confidence,
        "related_to": list(memory.related_to),
        "expires_at": _iso(memory.expires_at),
        "superseded_by": None,
        "created_at": _iso(memory.created_at),
        "updated_at": _iso(memory.updated_at),
        "deleted_at": None,
    }


def restore_time(row: dict) -> datetime | None:
    """When a person last restored this memory, or ``None`` from a server that does not say."""
    return _parse_iso(row.get("restored_at"))


def live_version(memory: Memory) -> str:
    """Fingerprint the complete synced version, without keeping its text in state.

    Timestamp spelling changes on ingest, so compare instants in UTC. Including
    the body also catches edits that retain the same updated_at.
    """
    row = memory_to_wire(memory)
    for key in ("created_at", "updated_at", "source_timestamp", "expires_at"):
        row[key] = utc_iso(row[key])
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def tombstone_to_wire(tombstone: Tombstone) -> dict:
    """Serialize a tombstone as a soft-deleted Trags row.

    `updated_at` is bumped to `tombstoned_at` so the freshness check on pull
    treats the tombstone as a more recent state-change than the live row's
    original `updated_at`. This matches Trags' own `soft_delete()` semantics,
    which also bumps `updated_at` to `now()` on delete.
    """
    row = memory_to_wire(tombstone.memory)
    row["deleted_at"] = _iso(tombstone.tombstoned_at)
    row["updated_at"] = _iso(tombstone.tombstoned_at)
    row["superseded_by"] = tombstone.superseded_by
    return row


def is_tombstone(row: dict) -> bool:
    return row.get("deleted_at") is not None


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def deletion_time(row: dict) -> datetime | None:
    """When a soft-deleted wire row was DELETED, not when we heard about it.

    ``deleted_at`` is the deletion's own clock; ``updated_at`` is bumped to match
    it by every writer of a tombstone, so it is the fallback for a row that
    somehow carries only one of the two.
    """
    return _parse_iso(row.get("deleted_at")) or _parse_iso(row.get("updated_at"))


def _project(row: dict) -> str | None:
    """The project, with the git address it was saved under when the server knows it."""
    name, origin = row.get("project"), row.get("project_origin")
    if not name or not origin:
        return name
    project = ProjectName(name)
    project.origin = origin
    return project


def wire_to_memory(row: dict) -> Memory:
    """Always returns a Memory — caller checks row['deleted_at'] to decide
    whether to ingest live or write a tombstone."""
    timestamp = _parse_iso(row.get("source_timestamp"))
    created = _parse_iso(row.get("created_at"))
    if created is None:
        raise ValueError(f"Trags row missing created_at: {row.get('id')}")
    updated = _parse_iso(row.get("updated_at")) or created
    return Memory(
        id=row["id"],
        content=row["content"],
        memory_type=row["memory_type"],
        source=Source(
            type=row.get("source_type") or "trags-sync",
            session_id=row.get("source_session_id"),
            timestamp=timestamp or created,
        ),
        project=_project(row),
        related_to=list(row.get("related_to") or []),
        created_at=created,
        updated_at=updated,
        confidence=1.0 if row.get("confidence") is None else float(row["confidence"]),
        expires_at=_parse_iso(row.get("expires_at")),
    )
