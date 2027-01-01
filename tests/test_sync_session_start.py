"""Opening a session syncs in the background, so changes from other devices arrive."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner
from test_sync_choice import URL, Device, Server, memory

import poppy.sync
from poppy.cli.hooks import hook
from poppy.config import TRAGS_API_KEY_ENV, update_config
from poppy.sync import auto


@pytest.fixture
def poppy_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "poppy"
    monkeypatch.setenv("POPPY_DIR", str(path))
    monkeypatch.setenv(TRAGS_API_KEY_ENV, "usr_test")
    monkeypatch.delenv("POPPY_AUTOSYNC_DISABLE", raising=False)
    monkeypatch.setattr(auto, "DEBOUNCE_S", 0)
    update_config(path, lambda config: config.set("trags-api-url", URL))
    return path


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The background syncs that were started, none of which runs."""
    spawned: list[Path] = []
    monkeypatch.setattr(auto, "_spawn_worker", spawned.append)
    return spawned


def _open_session(**payload) -> str:
    result = CliRunner().invoke(hook, ["session-start"], input=json.dumps({"session_id": "s1", **payload}))
    assert result.exit_code == 0
    return result.output


@pytest.mark.parametrize("app", ["claude-code", "codex", "cursor"])
def test_opening_a_session_starts_a_sync(poppy_dir: Path, started: list[Path], tmp_path: Path, app: str) -> None:
    first_row = {
        "claude-code": {"type": "user", "message": {"role": "user", "content": "hi"}},
        "codex": {"type": "session_meta", "payload": {}},
        "cursor": {"role": "user", "message": {"content": [{"type": "text", "text": "hi"}]}},
    }[app]
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(json.dumps(first_row))

    _open_session(transcript_path=str(transcript))

    assert started == [poppy_dir]
    assert (poppy_dir / auto.PENDING_FILENAME).exists()


def test_nothing_starts_without_a_key(poppy_dir: Path, started: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TRAGS_API_KEY_ENV)
    monkeypatch.setattr("poppy.keychain.get_secret", lambda account: None)
    _open_session()
    assert started == []
    assert not (poppy_dir / auto.PENDING_FILENAME).exists()


def test_nothing_starts_with_auto_sync_off(poppy_dir: Path, started: list[Path]) -> None:
    update_config(poppy_dir, lambda config: config.set("auto-sync", "off"))
    _open_session()
    assert started == []
    assert not (poppy_dir / auto.PENDING_FILENAME).exists()


def test_sessions_opened_together_share_one_sync(
    poppy_dir: Path, started: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [1_000_000.0]
    monkeypatch.setattr(auto.time, "time", lambda: now[0])
    _open_session()
    # The worker took the flag, so a second session setting it again would cost a second round.
    (poppy_dir / auto.PENDING_FILENAME).unlink()
    _open_session()
    assert started == [poppy_dir]
    assert not (poppy_dir / auto.PENDING_FILENAME).exists()

    now[0] += auto.SESSION_START_INTERVAL_S
    _open_session()
    assert len(started) == 2


def test_a_clock_that_was_set_back_does_not_stop_it(
    poppy_dir: Path, started: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _open_session()
    monkeypatch.setattr(auto.time, "time", lambda: 1_000.0)
    _open_session()
    assert len(started) == 2


@pytest.mark.sync_question
def test_a_memory_from_another_device_arrives(poppy_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """And nothing is uploaded, because nobody has said yet what may be."""
    server = Server()
    server.rows["phone"] = poppy.sync.memory_to_wire(memory("phone", "website"))
    device = Device(poppy_dir, server)
    device.add("mine", "client-acme")
    monkeypatch.setattr(poppy.sync, "TragsClient", lambda **_: server)
    monkeypatch.setattr("poppy.runtime.get_engine", lambda *_a, **_k: device.engine)
    monkeypatch.setattr(auto, "_spawn_worker", auto.run_worker)

    _open_session()

    assert device.engine.get("phone") is not None
    assert server.upserts == []


@pytest.mark.sync_question
def test_a_left_out_project_stays_out(poppy_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = Server()
    server.rows["theirs"] = poppy.sync.memory_to_wire(memory("theirs", "client-acme"))
    device = Device(poppy_dir, server)
    device.add("mine", "client-acme")
    device.add("open", "website")
    device.answer("client-acme")
    monkeypatch.setattr(poppy.sync, "TragsClient", lambda **_: server)
    monkeypatch.setattr("poppy.runtime.get_engine", lambda *_a, **_k: device.engine)
    monkeypatch.setattr(auto, "_spawn_worker", auto.run_worker)

    _open_session()

    assert [row["id"] for row in server.upserts] == ["open"]
    assert device.engine.get("theirs") is None


def test_the_session_does_not_wait_for_a_server_that_never_answers(
    poppy_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workers: list[subprocess.Popen] = []

    def spawn(path: Path) -> None:
        code = "import pathlib, sys; from poppy.sync import auto; auto.run_worker(pathlib.Path(sys.argv[1]))"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "POPPY_AUTOSYNC_DEBOUNCE": "0"}
        workers.append(subprocess.Popen([sys.executable, "-c", code, str(path)], env=env))

    monkeypatch.setattr(auto, "_spawn_worker", spawn)
    with socket.create_server(("127.0.0.1", 0)) as silent:
        silent.settimeout(30)
        update_config(
            poppy_dir, lambda config: config.set("trags-api-url", f"http://127.0.0.1:{silent.getsockname()[1]}")
        )
        try:
            output = _open_session()
            [worker] = workers
            request, _ = silent.accept()
            with request:
                # The session is open, while the sync still waits for its answer.
                assert worker.poll() is None
                assert "hook error" not in output
        finally:
            for worker in workers:
                worker.kill()
                worker.wait()
