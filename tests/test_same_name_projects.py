"""Two folders with the same name are two projects when their git addresses differ."""

import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import pytest
from click.testing import CliRunner
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from test_engine_contract import _FakeBiEncoder, _FakeCrossEncoder
from test_stdio_forwarder import _start_daemon, _stop_daemon
from test_sync import _FakeClient

from poppy.capture.reconciler import find_candidates
from poppy.cli.main import cli
from poppy.engine.bloom import BloomEngine
from poppy.engine.seed import SeedEngine
from poppy.lifecycle import edit_memory
from poppy.models import Filters, Memory, Source
from poppy.project import _address, project_from_cwd
from poppy.sync import sync
from poppy.sync.serializer import memory_to_wire, wire_to_memory
from poppy.tombstones import TombstoneStore
from poppy.write_flow import forget, remember, restore


def _git(folder, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(
        ["git", *identity, *args],
        cwd=folder,
        check=True,
        capture_output=True,
    )


def _repo(folder: Path, url: str | None) -> Path:
    folder.mkdir(parents=True)
    (folder / "package.json").write_text("{}")
    _git(folder, "init", "-q")
    if url:
        _git(folder, "remote", "add", "origin", url)
    return folder


@pytest.fixture
def folders(tmp_path):
    return [_repo(tmp_path / client / "api", f"git@github.com:{client}/api.git") for client in ("client-a", "client-b")]


@pytest.fixture(params=["seed", "bloom"])
def engine(request, tmp_path):
    return _open(request.param, tmp_path)


def _open(kind, tmp_path):
    db = tmp_path / "memories.db"
    if kind == "seed":
        return SeedEngine(db)
    return BloomEngine(db_path=db, bi_encoder=_FakeBiEncoder(), cross_encoder=_FakeCrossEncoder())


def _memory(id, project):
    now = datetime.now(timezone.utc)
    return Memory(id, "database", "fact", Source("test", None, now), project, [], now, now)


def _seen(engine, project):
    """What each way to look things up finds, which must be the same for all."""
    for filters in (Filters(project=project), Filters(current_project=project)):
        found = {r.memory.id for r in engine.retrieve("database", filters=filters)}
        assert found == {m.id for m in engine.list_all(filters=filters)}
    return found


@pytest.mark.parametrize(
    "url, address",
    [
        ("git@github.com:Client-A/API.git", "client-a/api"),
        ("github-work:client-a/api", "client-a/api"),
        ("https://user:token@github.com/client-a/api.git/", "client-a/api"),
        ("https://proxy.example/https://user:token@github.com/client-a/api.git", "client-a/api"),
        ("https://proxy.example/user:token@github.com/client-a/api.git", "client-a/api"),
        ("https://proxy.example/https:/user:token@github.com/client-a/api", "client-a/api"),
        ("https://proxy.example/https%3A%2F%2Fuser%3Atoken%40github.com%2Fclient-a%2Fapi", "client-a/api"),
        ("https://git.example/@client-a/api.git", "@client-a/api"),
        ("https://github.com/client-a/api.git?private_token=token#main", "client-a/api"),
        ("ssh://git@github.com:22/client-a/api.git", "client-a/api"),
        ("file:///srv/git/api.git", "/srv/git/api"),
        ("/srv/git/api.git", "/srv/git/api"),
        ("../api.git", "/../api"),
        (r"C:\git\api.git", r"/c:\git\api"),
    ],
)
def test_every_way_to_write_an_address_is_the_same_project(url, address):
    assert _address(url) == address


def test_no_part_of_a_password_is_kept():
    rng = random.Random(0)
    for _ in range(2000):
        password = "SECRET".join(rng.choices("/?#@:%&=+ ", k=rng.randint(2, 5)))
        url = f"https://user:{quote(password, safe='')}@github.com/client-a/api.git"
        proxied = (f"https://proxy.example/{url}", f"https://proxy.example/{quote(url, safe='')}")
        for address in map(_address, (url, *proxied)):
            assert address == "client-a/api", password


def test_origin_of_a_worktree_and_of_projects_inside_one_repository(tmp_path, folders):
    api = folders[0]
    _git(api, "commit", "-q", "--allow-empty", "-m", "start")
    _git(api, "worktree", "add", "-q", str(tmp_path / "feature"))
    (tmp_path / "feature" / "package.json").touch()
    for inner in ("apps/web", "sites/web"):
        (api / inner).mkdir(parents=True)
        (api / inner / "package.json").touch()

    main, worktree = project_from_cwd(str(api)), project_from_cwd(str(tmp_path / "feature"))
    assert (worktree, worktree.origin, worktree.folder) == (main, "client-a/api", main.folder)
    assert project_from_cwd(str(api / "apps/web")).origin == "client-a/api#apps/web"
    assert project_from_cwd(str(api / "sites/web")).origin == "client-a/api#sites/web"


def test_same_name_different_address_is_kept_apart(engine, folders):
    a, b = (project_from_cwd(str(folder)) for folder in folders)
    assert a == b == "api"
    engine.ingest(_memory("a", a))
    engine.ingest(_memory("b", b))
    engine.ingest(_memory("before-upgrade", "api"))
    engine.ingest(_memory("everywhere", None))

    assert _seen(engine, a) == {"a", "before-upgrade", "everywhere"}
    assert _seen(engine, b) == {"b", "before-upgrade", "everywhere"}
    # By the name alone, as `poppy list` and the sync choices use it.
    assert {m.id for m in engine.list_all(Filters(project="api"))} == {"a", "b", "before-upgrade"}


def test_a_folder_without_an_address_goes_by_name(engine, tmp_path, folders):
    plain = project_from_cwd(str(_repo(tmp_path / "plain" / "api", None)))
    engine.ingest(_memory("a", project_from_cwd(str(folders[0]))))
    engine.ingest(_memory("plain", plain))

    assert _seen(engine, plain) >= {"a", "plain"}
    assert "plain" in _seen(engine, project_from_cwd(str(folders[1])))


def test_another_copy_and_a_changed_address_keep_their_memories(engine, tmp_path, folders):
    engine.ingest(_memory("a", project_from_cwd(str(folders[0]))))
    copy = _repo(tmp_path / "copy" / "api", "https://github.com/client-a/api")
    assert "a" in _seen(engine, project_from_cwd(str(copy)))

    _git(folders[0], "remote", "set-url", "origin", "git@github.com:new-owner/api.git")
    moved = project_from_cwd(str(folders[0]))
    assert moved.origin == "new-owner/api"
    assert "a" in _seen(engine, moved)
    assert "a" not in _seen(engine, project_from_cwd(str(folders[1])))


def test_the_record_outlives_edits_sync_and_trash(engine, tmp_path, folders):
    a, b = (project_from_cwd(str(folder)) for folder in folders)
    saved = remember(engine, tmp_path, content="database", project=a).memory

    edit_memory(engine, saved.id, content="database two", poppy_dir=tmp_path)
    wire = memory_to_wire(engine.get(saved.id))
    # Part of the version fingerprint, so adding the address would upload everything again.
    assert "client-a" not in json.dumps(wire)
    engine.ingest(wire_to_memory(wire), use_incoming_created_at=True)
    forget(engine, tmp_path, saved.id)
    restore(engine, tmp_path, saved.id)
    assert saved.id in _seen(engine, a) and saved.id not in _seen(engine, b)

    # Replaced from somewhere that doesn't know the folder, such as the dashboard.
    newer = remember(engine, tmp_path, content="database", project="api", supersedes=saved.id).memory
    assert newer.id in _seen(engine, a) and newer.id not in _seen(engine, b)


def test_sync_keeps_the_folders_apart_on_another_computer(tmp_path, folders):
    def computer(name):
        (tmp_path / name).mkdir()
        return SeedEngine(tmp_path / name / "memories.db"), TombstoneStore(tmp_path / name / "memories.db")

    def synced(engine, trash, name):
        return sync(engine=engine, tombstones=trash, client=server, poppy_dir=tmp_path / name)

    server = _FakeClient(echo=True)
    a, b = (project_from_cwd(str(folder)) for folder in folders)
    on_disk = project_from_cwd(str(_repo(tmp_path / "disk" / "api", str(tmp_path / "bare.git"))))
    first, second = computer("first"), computer("second")
    for name, project in (("a", a), ("b", b), ("disk", on_disk), ("old", "api"), ("gone", a)):
        first[0].ingest(_memory(name, project))
    synced(*first, "first")
    forget(first[0], tmp_path / "first", "gone")
    synced(*first, "first")

    sent = {id: row.get("project_origin") for id, row in server.rows_by_id.items()}
    assert sent == {"a": "client-a/api", "b": "client-b/api", "disk": None, "old": None, "gone": "client-a/api"}
    assert str(tmp_path) not in json.dumps(list(server.rows_by_id.values()))

    synced(*second, "second")
    assert _seen(second[0], a) == {"a", "disk", "old"}
    assert _seen(second[0], b) == {"b", "disk", "old"}

    # The second computer only ever saw this one as deleted.
    restore(second[0], tmp_path / "second", "gone")
    assert "gone" in _seen(second[0], a) and "gone" not in _seen(second[0], b)

    # An edit on the second computer comes back, and the first still knows its folder.
    edit_memory(second[0], "a", content="database two", poppy_dir=tmp_path / "second")
    synced(*second, "second")
    assert server.rows_by_id["a"]["project_origin"] == "client-a/api"
    synced(*first, "first")
    assert first[0].get("a").content == "database two"
    _git(folders[0], "remote", "set-url", "origin", "git@github.com:new-owner/api.git")
    assert "a" in _seen(first[0], project_from_cwd(str(folders[0])))


def test_an_address_does_not_follow_a_memory_to_another_project(tmp_path, folders):
    engine = SeedEngine(tmp_path / "memories.db")
    engine.ingest(_memory("a", project_from_cwd(str(folders[0]))))
    store = TombstoneStore(tmp_path / "memories.db")
    assert store.project_origin(engine.get("a")) == "client-a/api"
    engine._conn.execute("UPDATE memory_origins SET origin = 'user:token@host/client-a/api'")
    engine._conn.commit()
    assert store.project_origin(engine.get("a")) is None
    engine._conn.execute("UPDATE memory_origins SET origin = 'client-a/api'")
    engine._conn.commit()
    edit_memory(engine, "a", project="web", poppy_dir=tmp_path)
    assert store.project_origin(engine.get("a")) is None


def test_the_record_goes_when_trash_is_emptied(tmp_path, folders):
    engine = SeedEngine(tmp_path / "memories.db")
    project = project_from_cwd(str(folders[0]))
    for name in ("gone", "kept"):
        engine.ingest(_memory(name, project))
    store = TombstoneStore(tmp_path / "memories.db")
    store.add(engine.get("gone"), tombstoned_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    engine.delete("gone")

    assert store.purge_expired(pushed_through=datetime.now(timezone.utc).isoformat()) == 1
    assert [row["id"] for row in engine._conn.execute("SELECT id FROM memory_origins")] == ["kept"]


@pytest.mark.parametrize("kind", ["seed", "bloom"])
def test_memories_from_before_the_upgrade_show_in_both_folders(tmp_path, folders, kind):
    engine = _open(kind, tmp_path)
    engine.ingest(_memory("old", "api"))
    engine._conn.execute("DROP TABLE memory_origins")
    engine._conn.commit()
    engine._conn.close()

    upgraded = _open(kind, tmp_path)
    for folder in folders:
        assert _seen(upgraded, project_from_cwd(str(folder))) == {"old"}


def test_a_new_memory_is_not_compared_with_the_other_folder(engine, folders):
    a, b = (project_from_cwd(str(folder)) for folder in folders)
    engine.ingest(_memory("a", a))
    assert find_candidates(engine, _memory("new", b)) == []
    assert [c.memory.id for c in find_candidates(engine, _memory("new", a))] == ["a"]


def test_hooks_and_cli_keep_the_folders_apart(tmp_path, monkeypatch, folders):
    store = tmp_path / "store"
    store.mkdir()
    (store / "config.json").write_text('{"engine": "seed"}')
    env = {"POPPY_DIR": str(store), "POPPY_TELEMETRY_OFF": "1"}
    runner = CliRunner()
    for folder in folders:
        monkeypatch.chdir(folder)
        saved = runner.invoke(
            cli, ["remember", f"database of {folder.parent.name}", "--project", "api", "--type", "decision"], env=env
        )
        assert saved.exit_code == 0, saved.output

    monkeypatch.chdir(folders[1])
    payload = json.dumps({"cwd": str(folders[1]), "session_id": "s", "prompt": "which database do we use"})
    outputs = [
        runner.invoke(cli, ["hook", "session-start"], input=payload, env=env).output,
        runner.invoke(cli, ["hook", "user-prompt-submit"], input=payload, env=env).output,
        runner.invoke(cli, ["recall", "database", "--project", "api"], env=env).output,
    ]
    for output in outputs:
        assert "database of client-b" in output
        assert "client-a" not in output


@pytest.mark.asyncio
@pytest.mark.parametrize("through_daemon", [True, False])
async def test_serve_keeps_the_folders_apart(tmp_path, folders, through_daemon):
    token = "same-name-test-token"
    store = tmp_path / "store"
    store.mkdir()
    (store / "daemon.token").write_text(f"{token}\n")
    (store / "config.json").write_text('{"engine": "seed"}')
    harness = _start_daemon(store, token) if through_daemon else None
    env = {
        "POPPY_DIR": str(store),
        "POPPY_DAEMON_PORT": str(harness.port if harness else 1),
        "POPPY_LAUNCH_AGENTS_DIR": str(tmp_path / "agents"),
        "POPPY_TELEMETRY_OFF": "1",
    }

    async def call(folder, *calls):
        params = StdioServerParameters(
            command=str(Path(sys.executable).parent / "poppy"), args=["serve"], env=env, cwd=folder
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            return [(await session.call_tool(tool, arguments)).content[0].text for tool, arguments in calls]

    try:
        for folder in folders:
            note = f"database of {folder.parent.name}"
            await call(
                folder,
                ("remember", {"content": note, "project": "api"}),
                ("consolidate", {"session_summary": f"summary, {note}", "facts": [], "project": "api"}),
            )
        found = await call(
            folders[1],
            ("recall", {"query": "database"}),
            ("recall", {"query": "database", "project": "api"}),
            ("recall_index", {"query": "database", "project": "api"}),
            ("context", {}),
        )
        [everything] = await call(folders[1], ("recall", {"query": "database", "all_projects": True}))
    finally:
        if harness:
            _stop_daemon(harness)

    for text in found:
        assert "summary, database of client-b" in text and "client-a" not in text
    assert "client-a" in everything
