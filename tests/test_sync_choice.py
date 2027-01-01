"""Nothing is uploaded before a person has said what may be, and a left-out project stays here."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from click.testing import CliRunner

import poppy.cli.sync_choice as cli_choice
import poppy.setup.trags
import poppy.sync
import poppy.sync.auto
from poppy.cli.main import cli
from poppy.config import load_config, update_config
from poppy.engine.seed import SeedEngine
from poppy.lifecycle import edit_memory, supersede_memory
from poppy.models import Memory, Source
from poppy.sync import TragsClient, TragsRateLimitError, sync
from poppy.sync import choice as sync_choice
from poppy.sync.choice import SyncChoice, SyncChoiceError
from poppy.sync.state import load, mutate_remote
from poppy.tombstones import TombstoneStore
from poppy.write_flow import forget

pytestmark = pytest.mark.sync_question

URL = "https://trags.test"
START = datetime.now(timezone.utc) - timedelta(hours=2)


def memory(memory_id: str, project: str | None, minutes: float = 0) -> Memory:
    when = START + timedelta(minutes=minutes)
    return Memory(
        id=memory_id,
        content=f"text of {memory_id}",
        memory_type="fact",
        source=Source(type="manual", session_id=None, timestamp=when),
        project=project,
        related_to=[],
        created_at=when,
        updated_at=when,
    )


class Server:
    base_url = URL

    def __init__(self, per_minute: int | None = None) -> None:
        self.rows: dict[str, dict] = {}
        self.upserts: list[dict] = []
        self.deletes: list[str] = []
        self.per_minute, self.writes = per_minute, 0
        self.on_upsert = lambda row: None

    def ping(self) -> None:
        return None

    def _count(self) -> None:
        if self.per_minute is not None and self.writes >= self.per_minute:
            raise TragsRateLimitError("slow down", retry_after=30)
        self.writes += 1

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def upsert(self, row: dict):
        self._count()
        old = self.rows.get(row["id"])
        if old and old["deleted_at"] and not (row["restored_at"] and row["restored_at"] > old["deleted_at"]):
            return old, False  # Forgotten, and nobody restored it since.
        self.upserts.append(row)
        self.rows[row["id"]] = {k: v for k, v in row.items() if k != "restored_at"}
        self.on_upsert(row)
        return row, True

    def delete(self, memory_id: str) -> bool:
        self._count()
        self.deletes.append(memory_id)
        row = self.rows.get(memory_id)
        if row is None:
            return False
        row["deleted_at"] = row["updated_at"] = datetime.now(timezone.utc).isoformat()
        return True

    def iter_all_since(self, updated_since=None, **_):
        rows = [r for r in self.rows.values() if not updated_since or r["updated_at"] >= updated_since]
        yield from sorted(rows, key=lambda r: r["updated_at"], reverse=True)


class Device:
    def __init__(self, path, server: Server) -> None:
        path.mkdir(exist_ok=True)
        self.dir, self.server = path, server
        self.engine = SeedEngine(path / "memories.db")
        self.trash = TombstoneStore(path / "memories.db")

    def add(self, memory_id: str, project: str | None, minutes: float = 0) -> None:
        self.engine.ingest(memory(memory_id, project, minutes))

    def sync(self, **kwargs):
        return sync(engine=self.engine, tombstones=self.trash, client=self.server, poppy_dir=self.dir, **kwargs)

    def answer(self, *left_out: str, no_project: bool = False) -> None:
        sync_choice.save_answer(self.dir, URL, SyncChoice(left_out=left_out, no_project=no_project))


@pytest.fixture
def server():
    return Server()


@pytest.fixture
def device(tmp_path, server, monkeypatch):
    monkeypatch.setattr(poppy.sync.auto, "trigger", lambda *_: True)
    monkeypatch.setenv("POPPY_DIR", str(tmp_path / "a"))
    return Device(tmp_path / "a", server)


# --- Nothing goes up before the answer ---------------------------------------


def test_nothing_is_uploaded_until_the_question_is_answered(device, server):
    server.rows["theirs"] = {
        **poppy.sync.memory_to_wire(memory("theirs", "website")),
    }
    device.add("mine", "client-acme")

    for _ in range(3):  # Not on a later round either, once sync has saved some state.
        result = device.sync()
        assert result.push.needs_answer
    assert server.upserts == []
    assert device.engine.get("theirs") is not None  # Downloading still works.

    device.answer()
    assert not device.sync().push.needs_answer
    assert set(server.rows) == {"mine", "theirs"}


def test_another_server_needs_its_own_answer(device):
    device.add("mine", "poppy")
    device.answer()
    device.server = Server()
    device.server.base_url = "https://other.test"
    assert device.sync().push.needs_answer
    assert device.server.upserts == []


@pytest.mark.parametrize("sign", ["last_pushed_at", "pushed_count", "push_watermark_v"])
def test_a_machine_that_already_uploads_keeps_going(device, server, sign):
    values = {"last_pushed_at": START.isoformat(), "pushed_count": 3, "push_watermark_v": 1}
    mutate_remote(device.dir, URL, lambda remote: setattr(remote, sign, values[sign]))
    device.add("new", "poppy", minutes=5)
    assert not device.sync().push.needs_answer
    assert "new" in server.rows
    assert load_config(device.dir).sync_choice["servers"] == [URL]


def test_a_machine_that_only_downloaded_has_not_answered(device):
    mutate_remote(device.dir, URL, lambda remote: setattr(remote, "last_pulled_at", START.isoformat()))
    assert device.sync().push.needs_answer


@pytest.mark.parametrize(
    "damaged",
    ["all", [], {"servers": [URL]}, {"servers": [URL], "left_out": "client-acme", "no_project": False}],
)
def test_a_damaged_answer_stops_sync_and_survives_other_settings(device, server, damaged):
    device.add("mine", "client-acme")
    (device.dir / "config.json").write_text(json.dumps({"sync_choice": damaged}))
    update_config(device.dir, lambda config: config.disable_project("x"))
    with pytest.raises(SyncChoiceError):
        device.sync()
    assert server.upserts == []
    device.answer()
    device.sync()
    assert "mine" in server.rows


def test_a_dry_run_saves_no_answer(device):
    device.add("mine", "poppy")
    assert device.sync(dry_run=True).push.sent_live == 0
    assert load_config(device.dir).sync_choice is None


# --- A left-out project -------------------------------------------------------


def test_only_a_delete_without_text_leaves_a_left_out_project(device, server):
    for memory_id in ("edited", "replaced", "secret"):
        device.add(memory_id, "client-acme")
    device.answer()
    device.sync()
    server.upserts.clear()

    sync_choice.leave_out(device.dir, ["Client-Acme/"])
    device.add("saved", "client-acme", minutes=1)
    edit_memory(device.engine, "edited", content="new text")
    supersede_memory(device.engine, memory("replacement", "client-acme", 2), "replaced", poppy_dir=device.dir)
    for memory_id in ("secret", "saved"):  # Trags never had the second one.
        assert forget(device.engine, device.dir, memory_id, tombstones=device.trash).deleted
    device.sync()
    device.sync()

    assert server.upserts == []
    assert server.deletes == ["secret"]


def test_no_project_can_be_left_out(device, server):
    device.add("loose", None)
    device.add("blank", " ")
    device.add("filed", "poppy")
    device.answer(no_project=True)
    device.sync()
    assert set(server.rows) == {"filed"}


def test_deleting_a_left_out_project_on_trags_keeps_it_here(device, server):
    device.add("kept", "client-acme")
    device.answer()
    device.sync()
    sync_choice.leave_out(device.dir, ["client-acme"])
    server.delete("kept")
    device.sync()
    assert device.engine.get("kept") is not None


def test_a_memory_moved_here_to_a_left_out_project_is_not_overwritten(device, server):
    device.answer("client-acme")
    device.add("moved", "client-acme")
    server.rows["moved"] = {**poppy.sync.memory_to_wire(memory("moved", "poppy", 30)), "content": "from Trags"}
    device.sync()
    assert device.engine.get("moved").content == "text of moved"


def test_including_a_project_sends_and_fetches_what_was_missed(device, server):
    device.answer("client-acme")
    device.add("old", "client-acme", minutes=1)
    device.add("other", "poppy", minutes=10)
    server.rows["theirs"] = poppy.sync.memory_to_wire(memory("theirs", "client-acme", 2))
    server.rows["later"] = poppy.sync.memory_to_wire(memory("later", "poppy", 20))
    device.sync()
    assert "old" not in server.rows and device.engine.get("theirs") is None
    marks = load(device.dir).remotes[URL]
    before = (marks.last_pushed_at, marks.last_pulled_at)
    server.upserts.clear()

    assert sync_choice.include(device.dir, URL, ["client-acme"])
    device.sync()
    assert [row["id"] for row in server.upserts] == ["old"]
    assert device.engine.get("theirs") is not None

    marks = load(device.dir).remotes[URL]
    assert not marks.owed_push and not marks.owed_pull
    assert (marks.last_pushed_at, marks.last_pulled_at) >= before
    device.sync()
    assert len(server.upserts) == 1


def test_the_catch_up_is_retried_until_it_worked(device, server):
    device.answer("client-acme")
    device.add("old", "client-acme", minutes=1)
    device.add("other", "poppy", minutes=10)
    device.sync()
    sync_choice.include(device.dir, URL, ["client-acme"])

    def fail(row):
        raise poppy.sync.TragsError("no", status_code=500)

    working, server.upsert = server.upsert, fail
    device.sync()
    assert "old" not in server.rows
    server.upsert = working
    device.sync()
    assert "old" in server.rows


def test_leaving_out_a_project_stops_a_running_upload(device, server):
    device.answer()
    for n in range(4):
        device.add(f"m{n}", "client-acme", minutes=n)
    server.on_upsert = lambda row: sync_choice.leave_out(device.dir, ["client-acme"])
    device.sync()
    assert list(server.rows) == ["m0"]

    server.on_upsert = lambda row: None
    sync_choice.include(device.dir, URL, ["client-acme"])
    device.sync()
    assert len(server.rows) == 4


# --- Removing a left-out project from Trags ----------------------------------


@pytest.fixture
def synced(device, server, monkeypatch):
    """Two client memories and one other are on Trags, and the CLI talks to the fake server."""
    url = load_config(device.dir).trags_api_url
    server.base_url = url
    monkeypatch.setenv("POPPY_TRAGS_API_KEY", "usr_x")
    monkeypatch.setattr(poppy.sync, "TragsClient", lambda **_: server)
    device.add("a1", "client-acme")
    device.add("a2", "client-acme", minutes=1)
    device.add("p1", "poppy", minutes=2)
    sync_choice.save_answer(device.dir, url, SyncChoice())
    device.sync()
    server.rows["theirs"] = poppy.sync.memory_to_wire(memory("theirs", "client-acme", 3))
    server.upserts.clear()
    return device


def leave_out(*options, typed=None, monkeypatch=None):
    return run("sync", "leave-out", "--project", "client-acme", *options, typed=typed, monkeypatch=monkeypatch)


def test_removing_from_trags_keeps_the_copies_here(synced, server, tmp_path, monkeypatch):
    other = Device(tmp_path / "b", server)
    other.sync()
    assert other.engine.get("a1") is not None

    result = leave_out(typed="y\n", monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert "2 memories from client-acme are already on Trags" in result.output
    assert "Your other synced machines lose" in result.output
    # Not the one from another machine, which this one holds no copy of.
    assert server.deletes == ["a1", "a2"]

    synced.sync()
    assert synced.engine.get("a1").content == "text of a1"
    other.sync()
    assert other.engine.get("a1") is None and other.trash.get("a1") is not None


@pytest.mark.parametrize(("typed", "expected"), [("\n", "They stay on Trags"), (None, "--remove-from-trags")])
def test_nothing_is_removed_without_a_yes(synced, server, monkeypatch, typed, expected):
    result = leave_out(typed=typed, monkeypatch=monkeypatch)
    assert result.exit_code == 0
    assert expected in result.output
    assert server.deletes == []


def test_choosing_again_offers_it_for_newly_left_out_projects(synced, server, monkeypatch):
    assert run("sync", "choose", typed="1\ny\n", monkeypatch=monkeypatch).exit_code == 0
    assert server.deletes == ["a1", "a2"]
    assert "Remove them" not in run("sync", "choose", typed="\n", monkeypatch=monkeypatch).output


def test_a_removal_that_stopped_halfway_can_be_run_again(synced, server, monkeypatch):
    server.per_minute, server.writes = 1, 0
    monkeypatch.setattr(poppy.sync.time, "sleep", lambda _s: None)
    result = leave_out("--remove-from-trags")
    assert result.exit_code == 1 and "--remove-from-trags" in result.output
    server.per_minute = None
    assert "Removed 1 memory" in leave_out("--remove-from-trags").output
    assert "None of" in leave_out("--remove-from-trags").output


def test_a_pull_already_running_keeps_the_copies_here(synced, server, monkeypatch):
    fetch = server.iter_all_since

    def leave_out_during_fetch(updated_since=None):
        monkeypatch.setattr(server, "iter_all_since", fetch)
        leave_out("--remove-from-trags")
        yield from fetch(updated_since)

    monkeypatch.setattr(server, "iter_all_since", leave_out_during_fetch)
    synced.sync()
    assert server.deletes == ["a1", "a2"]
    assert synced.engine.get("a1") is not None
    assert server.rows["a1"]["deleted_at"]


@pytest.mark.parametrize("push_first", [False, True])
def test_including_a_removed_project_puts_it_back(synced, server, push_first):
    leave_out("--remove-from-trags")
    synced.sync()
    # Trags's clock runs ahead, and the text there is wiped by now.
    ahead = (datetime.now(timezone.utc) + timedelta(minutes=3)).isoformat()
    server.rows["a1"].update(deleted_at=ahead, updated_at=ahead, content="")
    assert run("sync", "include", "--project", "client-acme").exit_code == 0
    if push_first:
        poppy.sync.push(
            engine=synced.engine, tombstones=synced.trash, client=server, state=load(synced.dir), poppy_dir=synced.dir
        )
    synced.sync()
    for memory_id in ("a1", "a2"):
        assert synced.engine.get(memory_id).content == f"text of {memory_id}"
        assert server.rows[memory_id]["deleted_at"] is None
        assert server.rows[memory_id]["content"] == f"text of {memory_id}"

    # From here on a forget on Trags counts again.
    assert synced.trash.removals(server.base_url) == set()
    later = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    server.rows["a2"].update(deleted_at=later, updated_at=later)
    synced.sync()
    assert synced.engine.get("a2") is None


def test_what_was_forgotten_elsewhere_meanwhile_stays_forgotten(synced, server):
    leave_out()
    server.delete("a1")
    run("sync", "include", "--project", "client-acme")
    synced.sync()
    assert synced.engine.get("a1") is None
    assert synced.trash.get("a1") is not None


# --- A large first sync -------------------------------------------------------


@pytest.fixture
def connected(monkeypatch):
    monkeypatch.setattr(poppy.sync, "remote_is_configured", lambda _dir: True)


def test_a_large_first_sync_finishes_by_itself(device, server, monkeypatch, connected):
    server.per_minute = 120
    waits, notes = [], []

    def sleep(seconds):
        waits.append(seconds)
        server.writes = 0

    monkeypatch.setattr(poppy.sync.time, "sleep", sleep)
    device.answer()
    for n in range(300):
        device.add(f"m{n}", "poppy", minutes=n / 10)
    result = device.sync(on_wait=lambda *args: notes.append(args))
    assert (result.push.sent_live, result.push.errors) == (300, 0)
    assert len(server.upserts) == 300
    assert waits == [30, 30]
    assert notes == [(30, 120, 300), (30, 240, 300)]


def test_a_sync_stopped_while_waiting_does_not_start_over(device, server, monkeypatch, connected):
    server.per_minute = 2

    def sleep(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(poppy.sync.time, "sleep", sleep)
    device.answer()
    for n in range(4):
        device.add(f"m{n}", "poppy", minutes=n)
    with pytest.raises(KeyboardInterrupt):
        device.sync()
    server.per_minute = None
    device.sync()
    assert [row["id"] for row in server.upserts] == ["m0", "m1", "m2", "m3"]


def test_disconnecting_while_waiting_stops_the_upload(device, server, monkeypatch):
    server.per_minute = 1
    monkeypatch.setattr(poppy.sync.time, "sleep", lambda _s: setattr(server, "writes", 0))
    monkeypatch.setattr(poppy.sync, "remote_is_configured", lambda _dir: False)
    device.answer()
    device.add("m0", "poppy")
    device.add("m1", "poppy", minutes=1)
    device.sync()
    assert list(server.rows) == ["m0"]
    server.per_minute = None
    device.sync()
    assert set(server.rows) == {"m0", "m1"}


def test_a_server_that_never_lets_up_ends_as_an_error(device, server, monkeypatch, connected):
    server.per_minute = 0
    waits = []
    monkeypatch.setattr(poppy.sync.time, "sleep", waits.append)
    device.answer()
    device.add("m0", "poppy")
    assert device.sync().push.errors == 1
    assert len(waits) == poppy.sync.MAX_RATE_LIMIT_WAITS


@pytest.mark.parametrize(
    ("header", "seconds"), [("7", 7), (None, 60), ("soon", 60), ("0", 1), ("9999", 60), ("nan", 60)]
)
def test_the_client_reads_how_long_to_wait(monkeypatch, header, seconds):
    response = httpx.Response(
        429,
        headers={"Retry-After": header} if header else {},
        json={"error": "slow"},
        request=httpx.Request("POST", URL),
    )
    client = TragsClient(base_url=URL, api_key="usr_x")
    monkeypatch.setattr(client, "_send", lambda *a, **k: response)
    with pytest.raises(TragsRateLimitError) as caught:
        client.upsert({"id": "x"})
    assert caught.value.retry_after == seconds


# --- The question -------------------------------------------------------------


@pytest.fixture
def paired(monkeypatch):
    """Setup without the browser. Holds the answers that were saved with the key."""
    answers = []

    def flow(api_url=None, *, choice=None):
        answers.append(choice)
        poppy.sync.choice.save_answer(
            cli_choice.get_poppy_dir(), load_config(cli_choice.get_poppy_dir()).trags_api_url, choice
        )

    monkeypatch.setattr(poppy.setup.trags, "run_device_code_flow", flow)
    return answers


def run(*args, typed: str | None = None, monkeypatch=None):
    if typed is not None:
        monkeypatch.setattr(cli_choice, "_interactive", lambda: True)
    return CliRunner().invoke(cli, list(args), input=typed)


@pytest.fixture
def projects(device):
    device.add("a1", "client-acme")
    device.add("a2", "client-acme")
    device.add("p1", "poppy")
    device.add("n1", None)
    return device


@pytest.mark.parametrize(
    ("typed", "left_out", "no_project", "count"),
    [
        ("\n", (), False, 4),
        ("1\n", ("client-acme",), False, 2),
        ("3\n", (), True, 3),
        ("9\nx\n1, 3\n", ("client-acme",), True, 1),
    ],
)
def test_setup_asks_before_it_connects(projects, paired, monkeypatch, typed, left_out, no_project, count):
    result = run("setup", "trags", typed=typed, monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert "Trags can read them" in result.output
    assert "4 memories in 2 projects, and some without a project." in result.output
    assert f"Syncing {count} " in result.output
    assert (paired[0].left_out, paired[0].no_project) == (left_out, no_project)


def test_q_connects_nothing(projects, paired, monkeypatch):
    assert run("setup", "trags", typed="q\n", monkeypatch=monkeypatch).exit_code == 1
    assert paired == []
    assert load_config(projects.dir).sync_choice is None


def test_without_a_terminal_setup_needs_an_option(projects, paired):
    result = run("setup", "trags")
    assert result.exit_code == 2
    assert "a person has to choose" in result.output
    assert paired == []


@pytest.mark.parametrize(
    ("options", "left_out", "no_project"),
    [
        (["--all"], (), False),
        (["--leave-out", "Client-ACME", "--leave-out-no-project"], ("Client-ACME",), True),
    ],
)
def test_options_answer_without_a_terminal(projects, paired, options, left_out, no_project):
    assert run("setup", "trags", *options).exit_code == 0
    assert (paired[0].left_out, paired[0].no_project) == (left_out, no_project)


def test_a_misspelled_project_connects_nothing(projects, paired):
    result = run("setup", "trags", "--leave-out", "client-acmee")
    assert result.exit_code == 2
    assert "client-acme, poppy" in result.output
    assert paired == []


def test_connecting_again_keeps_the_answer(projects, paired, monkeypatch):
    url = load_config(projects.dir).trags_api_url
    sync_choice.save_answer(projects.dir, url, SyncChoice(left_out=("client-acme",)))
    assert run("setup", "trags").exit_code == 0
    assert run("setup", "trags", "--leave-out", "poppy").exit_code == 0
    assert run("setup", "trags", typed="\n", monkeypatch=monkeypatch).exit_code == 0
    assert run("setup", "trags", typed="all\n", monkeypatch=monkeypatch).exit_code == 0
    assert [set(answer.left_out) for answer in paired] == [
        {"client-acme"},
        {"client-acme", "poppy"},
        {"client-acme", "poppy"},
        set(),
    ]


def test_a_key_set_by_hand_waits_for_the_answer(projects):
    assert "poppy sync choose" in run("config", "set", "trags-api-key", "usr_x").output
    assert "poppy sync choose" in run("sync", "status").output
    assert run("sync", "choose").exit_code == 2
    assert run("sync", "choose", "--leave-out", "client-acme").exit_code == 0
    assert "all but client-acme" in run("sync", "status").output


def test_manual_push_says_that_uploads_wait(projects, server, monkeypatch):
    monkeypatch.setenv("POPPY_TRAGS_API_KEY", "usr_x")
    monkeypatch.setattr(TragsClient, "ping", lambda self: None)
    monkeypatch.setattr(TragsClient, "upsert", lambda self, row: pytest.fail("uploaded"))
    result = run("sync", "push")
    assert result.exit_code == 1
    assert "poppy sync choose" in result.output


def test_leave_out_and_include_commands(projects, tmp_path, monkeypatch):
    url = load_config(projects.dir).trags_api_url
    sync_choice.save_answer(projects.dir, url, SyncChoice())
    folder = tmp_path / "client-acme"
    (folder / ".git").mkdir(parents=True)
    monkeypatch.chdir(folder)

    assert "client-acme no longer syncs" in run("sync", "leave-out").output
    assert run("sync", "leave-out", "--no-project").exit_code == 0
    listed = run("sync", "projects").output
    assert [line.split()[-1] for line in listed.splitlines()] == ["out", "syncs", "out"]

    assert "syncs again" in run("sync", "include").output
    assert "was not left out" in run("sync", "include").output
    assert run("sync", "include", "--no-project").exit_code == 0
    assert sync_choice.read(projects.dir).left_out_labels() == []

    monkeypatch.chdir(tmp_path)
    assert run("sync", "leave-out").exit_code == 2
