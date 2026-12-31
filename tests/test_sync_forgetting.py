"""A forgotten memory stays forgotten across devices, until a person restores it.

Each device here is a real store running the real sync. The server is a stand-in
that keeps the rules that matter to a client: a forget beats an edit, a restore
says so in ``restored_at``, and both get a fresh ``updated_at`` on arrival so
every other device downloads them.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from click.testing import CliRunner

import poppy.sync.auto
import poppy.tombstones
import poppy.write_flow
from poppy.cli.main import cli
from poppy.engine.seed import SeedEngine
from poppy.lifecycle import edit_memory, supersede_memory
from poppy.models import Memory, Source
from poppy.sync import sync
from poppy.tombstones import WIPED_CONTENT, TombstoneStore
from poppy.write_flow import forget, restore

START = datetime.now(timezone.utc) - timedelta(hours=2)


def at(minutes: float) -> datetime:
    return START + timedelta(minutes=minutes)


def memory(memory_id: str, text: str, minutes: float) -> Memory:
    when = at(minutes)
    return Memory(
        id=memory_id,
        content=text,
        memory_type="fact",
        source=Source(type="manual", session_id=None, timestamp=when),
        project=None,
        related_to=[],
        created_at=when,
        updated_at=when,
    )


class Server:
    base_url = "https://trags.test"

    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}

    def ping(self) -> None:
        return None

    def _arrival(self) -> str:
        latest = max((datetime.fromisoformat(r["updated_at"]) for r in self.rows.values()), default=START)
        return max(datetime.now(timezone.utc), latest + timedelta(microseconds=1)).isoformat()

    def upsert(self, row: dict):
        old = self.rows.get(row["id"])
        forgets = row["deleted_at"] is not None and row["superseded_by"] is None
        restored = row.get("restored_at") or (old or {}).get("restored_at")
        if old is not None and forgets:
            if restored and restored > row["deleted_at"]:
                return row, False
            # The newer text stays on record, whichever side it came from.
            newest = row if row["updated_at"] >= old["updated_at"] else old
            row = {**newest, "deleted_at": row["deleted_at"], "superseded_by": None, "updated_at": self._arrival()}
        elif old is not None and old["deleted_at"] and old["superseded_by"] is None:
            if not (restored and restored > old["deleted_at"]):
                old["updated_at"] = self._arrival()
                return old, False
            row = {**row, "updated_at": self._arrival()}
        elif old is not None and row["updated_at"] < old["updated_at"]:
            return old, False
        self.rows[row["id"]] = {**row, "restored_at": restored}
        return row, old is None

    def iter_all_since(self, updated_since=None, **_):
        since = datetime.fromisoformat(updated_since) if updated_since else START - timedelta(days=99)
        rows = [r for r in self.rows.values() if datetime.fromisoformat(r["updated_at"]) >= since]
        yield from sorted(rows, key=lambda r: r["updated_at"], reverse=True)

    def wipe(self, memory_id: str = "m1") -> None:
        self.rows[memory_id]["content"] = WIPED_CONTENT


class Device:
    def __init__(self, path, server: Server, monkeypatch) -> None:
        path.mkdir()
        self.dir, self.server, self.monkeypatch = path, server, monkeypatch
        self.engine = SeedEngine(path / "memories.db")
        self.trash = TombstoneStore(path / "memories.db")

    def _clock(self, minutes: float) -> None:
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return at(minutes)

        for module in (poppy.tombstones, poppy.write_flow):
            self.monkeypatch.setattr(module, "datetime", Clock)

    def add(self, text: str, minutes: float) -> None:
        self.engine.ingest(memory("m1", text, minutes))

    def edit(self, text: str, minutes: float) -> None:
        self._clock(minutes)
        edit_memory(self.engine, "m1", content=text)

    def forget(self, minutes: float) -> None:
        self._clock(minutes)
        assert forget(self.engine, self.dir, "m1", tombstones=self.trash).deleted

    def restore(self, minutes: float):
        return restore(self.engine, self.dir, "m1", tombstones=self.trash, now=at(minutes))

    def sync(self) -> None:
        self.monkeypatch.setattr(poppy.tombstones, "datetime", datetime)
        sync(engine=self.engine, tombstones=self.trash, client=self.server, poppy_dir=self.dir)

    @property
    def text(self) -> str | None:
        memory = self.engine.get("m1")
        return memory.content if memory else None


@pytest.fixture
def devices(tmp_path, monkeypatch):
    """Two devices that both hold the memory, a third that does not yet, and the server."""
    monkeypatch.setattr(poppy.sync.auto, "trigger", lambda *_: None)
    server = Server()
    a, b, c = (Device(tmp_path / name, server, monkeypatch) for name in "abc")
    a.add("first", 0)
    a.sync()
    b.sync()
    assert b.text == "first"
    return a, b, c, server


def settle(*devices: Device) -> None:
    for _ in range(3):
        for device in devices:
            device.sync()


def test_offline_forget_beats_a_newer_edit_that_already_synced(devices):
    a, b, _, server = devices
    a.forget(8)
    b.edit("second", 10)
    b.sync()
    settle(a, b)
    assert a.text is None and b.text is None
    assert server.rows["m1"]["deleted_at"]


def test_edit_that_never_synced_goes_to_trash_when_a_forget_arrives(devices):
    a, b, _, _ = devices
    a.forget(8)
    a.sync()
    b.edit("second", 10)
    settle(b, a, b)
    assert a.text is None and b.text is None
    # Several syncs later it is still this device's own text, and restorable.
    assert b.trash.get("m1").memory.content == "second"
    b.restore(130)
    settle(b, a)
    assert a.text == "second" and b.text == "second"


def test_kept_edit_gets_its_own_seven_days(devices):
    a, b, _, server = devices
    a.forget(8)
    a.sync()
    b.edit("second", 10)
    # The forget is ten days old by the time this device is back, text wiped.
    server.rows["m1"]["deleted_at"] = (START - timedelta(days=10)).isoformat()
    server.wipe()
    settle(b)
    kept = b.trash.get("m1")
    assert kept.memory.content == "second"
    assert kept.expires_at > datetime.now(timezone.utc) + timedelta(days=6)


def test_newer_text_from_the_server_goes_to_trash_when_nothing_was_edited_here(devices):
    a, b, _, _ = devices
    b.sync()  # an unchanged copy that came from the server
    a.edit("second", 5)
    a.sync()
    a.forget(8)
    a.sync()
    b.sync()
    assert b.trash.get("m1").memory.content == "second"


def test_forget_with_a_clock_running_behind_still_counts(devices):
    a, b, _, server = devices
    b.edit("second", 10)
    b.sync()
    a.sync()
    a.forget(4)
    settle(a, b)
    assert a.text is None and b.text is None
    assert datetime.fromisoformat(server.rows["m1"]["deleted_at"]) > at(10)


def test_edit_with_a_clock_running_behind_is_not_lost(devices):
    a, b, _, _ = devices
    b.edit("second", 10)
    b.sync()
    a.sync()
    a.edit("third", 4)
    settle(a, b)
    assert a.text == "third" and b.text == "third"


def test_restore_reaches_every_device(devices):
    a, b, c, _ = devices
    a.forget(8)
    settle(a, b, c)
    a.restore(9)
    settle(a, b, c)
    assert [d.text for d in (a, b, c)] == ["first"] * 3


def test_restore_beats_an_older_forget_from_a_device_that_was_offline(devices):
    a, b, _, _ = devices
    b.forget(5)
    a.forget(8)
    a.sync()
    a.restore(9)
    a.sync()
    settle(b, a)
    assert a.text == "first" and b.text == "first"


def test_forget_after_a_restore_wins_again(devices):
    a, b, _, _ = devices
    a.forget(8)
    a.sync()
    a.restore(9)
    settle(a, b)
    b.edit("third", 200)
    b.sync()
    a.forget(150)
    settle(a, b)
    assert a.text is None and b.text is None


def test_replaced_memory_still_comes_back_with_a_newer_edit(devices):
    a, b, _, _ = devices
    a._clock(8)
    supersede_memory(a.engine, memory("m2", "new", 8), "m1", poppy_dir=a.dir)
    a.sync()
    b.edit("second", 10)
    settle(b, a)
    assert a.text == "second" and b.text == "second"


def test_wiped_memory_is_never_offered_for_restore(devices):
    a, _, c, server = devices
    a.forget(8)
    a.sync()
    server.wipe()
    c.sync()
    assert c.text is None
    assert c.trash.get("m1").wiped
    assert c.trash.list_restorable() == []
    assert not c.restore(9).found
    assert c.text is None


def test_a_device_that_still_has_the_text_can_restore_a_wiped_memory(devices):
    a, b, _, server = devices
    a.forget(8)
    a.sync()
    server.wipe()
    b.sync()
    assert b.text is None
    assert b.trash.get("m1").memory.content == "first"
    b.restore(130)
    settle(b, a)
    assert a.text == "first" and server.rows["m1"]["content"] == "first"


def test_dry_run_reports_the_forget_and_changes_nothing(devices):
    a, b, _, server = devices
    a.forget(8)
    a.sync()
    b.edit("second", 10)
    result = sync(engine=b.engine, tombstones=b.trash, client=server, poppy_dir=b.dir, dry_run=True)
    assert result.pull.applied_tombstones == 1
    assert b.text == "second"


def test_import_leaves_out_what_is_in_trash(tmp_path, monkeypatch):
    monkeypatch.setattr(poppy.sync.auto, "trigger", lambda *_: None)
    projects = tmp_path / "projects"
    memory_dir = projects / "-work-app" / "memory"
    memory_dir.mkdir(parents=True)
    (memory_dir / "tabs.md").write_text("---\nname: tabs\ndescription: d\ntype: feedback\n---\nUse tabs\n")
    hermes = tmp_path / "hermes"
    hermes.mkdir()
    (hermes / "MEMORY.md").write_text("Use tabs in hermes")

    store = tmp_path / "poppy"
    store.mkdir()
    env = {"POPPY_DIR": str(store), "POPPY_ENGINE": "seed"}
    commands = (
        ["import", "claude-memories", "--projects-dir", str(projects)],
        ["import", "hermes-memories", "--memories-dir", str(hermes)],
    )
    for command in commands:
        assert "Imported: 1 " in CliRunner().invoke(cli, command, env=env).output
    engine, trash = SeedEngine(store / "memories.db"), TombstoneStore(store / "memories.db")
    for imported in engine.list_all():
        forget(engine, store, imported.id, tombstones=trash)
    for command in commands:
        assert "Imported: 0 " in CliRunner().invoke(cli, command, env=env).output
    assert engine.list_all() == []
