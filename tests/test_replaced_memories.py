"""A replaced memory is hidden, and stays restorable while its replacement exists."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from click.testing import CliRunner

from poppy.cli.main import cli
from poppy.engine.seed import SeedEngine
from poppy.mcp_server.server import PoppyMcpServer, _close_note
from poppy.models import Memory, ScoredMemory, Source
from poppy.sync import _apply_pulled_row
from poppy.sync.serializer import tombstone_to_wire, wire_to_memory
from poppy.tombstones import WIPED_CONTENT, TombstoneStore
from poppy.write_flow import forget, restore

LONG_AGO = datetime.now(timezone.utc) - timedelta(days=60)
REMOTE = "https://trags.test"


def _mk(mid: str, content: str, **kwargs) -> Memory:
    return Memory(
        id=mid,
        content=content,
        memory_type="decision",
        source=Source(type="manual", session_id=None, timestamp=LONG_AGO),
        project="p",
        related_to=[],
        created_at=LONG_AGO,
        updated_at=LONG_AGO,
        **kwargs,
    )


@pytest.fixture
def engine(tmp_path) -> SeedEngine:
    engine = SeedEngine(db_path=tmp_path / "memories.db")
    engine.ingest(_mk("new", "deploy on Mondays"))
    return engine


@pytest.fixture
def store(tmp_path, engine) -> TombstoneStore:
    return TombstoneStore(tmp_path / "memories.db")


def _purge(store: TombstoneStore) -> int:
    return store.purge_expired(pushed_through=datetime.now(timezone.utc).isoformat())


def test_replaced_memory_outlives_the_seven_days(tmp_path, engine, store) -> None:
    store.add(_mk("old", "deploy on Fridays"), superseded_by="new", tombstoned_at=LONG_AGO)
    store.add(_mk("gone", "forgotten"), tombstoned_at=LONG_AGO)

    assert _purge(store) == 1
    assert store.get("gone") is None
    assert store.get("old").expires_at is None
    assert restore(engine, tmp_path, "old").memory.content == "deploy on Fridays"


def test_replaced_memory_leaves_with_its_replacement(tmp_path, engine, store) -> None:
    store.add(_mk("old", "deploy on Fridays"), superseded_by="new", tombstoned_at=LONG_AGO)
    forget(engine, tmp_path, "new")
    assert _purge(store) == 0, "the replacement can still be restored"
    store.add(_mk("new", "deploy on Mondays"), tombstoned_at=LONG_AGO)
    store._conn.execute("UPDATE ui_tombstones SET tombstoned_at = ? WHERE id = 'new'", (LONG_AGO.isoformat(),))
    store._conn.commit()
    _purge(store)
    _purge(store)
    assert store.list_all() == []


def test_replaced_memory_still_honours_its_own_expiry(store) -> None:
    old = _mk("old", "deploy on Fridays", expires_at=LONG_AGO + timedelta(days=1))
    store.add(old, superseded_by="new", tombstoned_at=LONG_AGO)
    assert _purge(store) == 1


def test_forgetting_a_replaced_memory_starts_the_normal_window(tmp_path, engine, store, monkeypatch) -> None:
    store.add(_mk("old", "deploy on Fridays"), superseded_by="new", tombstoned_at=LONG_AGO)
    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    result = CliRunner().invoke(cli, ["forget", "old", "--yes"])
    assert result.exit_code == 0, result.output
    assert store.get("old").superseded_by is None
    assert store.get("old").expires_at is not None


def test_wiped_server_copy_does_not_take_the_text_kept_here(engine, store) -> None:
    store.add(_mk("old", "deploy on Fridays"), superseded_by="new", tombstoned_at=LONG_AGO)
    row = {**tombstone_to_wire(store.get("old")), "content": WIPED_CONTENT}

    def pull() -> str:
        return _apply_pulled_row(
            engine,
            store,
            row,
            wire_to_memory(row),
            dry_run=False,
            remote_url=REMOTE,
            tombstone_preview={},
            seen_deletions=[],
            pulled_version=None,
        )

    pull()
    assert store.get("old").memory.content == "deploy on Fridays"
    assert pull() == "echo"


@pytest.mark.asyncio
async def test_agent_sees_close_memories_and_can_replace_one(tmp_path, engine, store, monkeypatch) -> None:
    server = PoppyMcpServer(poppy_dir=tmp_path, engine=engine)
    near, far = _mk("near", "deploy on Fridays"), _mk("far", "lint with ruff")
    engine.ingest(near)
    monkeypatch.setattr(
        engine, "retrieve", lambda *a, **k: [ScoredMemory(memory=near, score=6.0), ScoredMemory(memory=far, score=0.4)]
    )
    saved = await server.handle_remember("deploy on Tuesdays", memory_type="fact", project="p")

    assert [m["id"] for m in saved["close"]] == ["near"]
    assert "near" in _close_note([saved]) and "replaced_by" in _close_note([saved])
    assert await server.handle_forget("near", replaced_by=saved["id"]) == {"deleted": True}
    assert store.get("near").superseded_by == saved["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("replaced_by", ["missing", "new"])
async def test_replacing_needs_another_saved_memory(tmp_path, engine, replaced_by) -> None:
    server = PoppyMcpServer(poppy_dir=tmp_path, engine=engine)
    assert "error" in await server.handle_forget("new", replaced_by=replaced_by)
    assert engine.get("new") is not None
