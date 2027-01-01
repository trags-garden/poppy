"""Once disconnecting is done, a sync that was already running sends nothing more."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from click.testing import CliRunner
from test_sync_choice import memory

from poppy.cli.main import cli
from poppy.config import TRAGS_API_KEY_ENV, load_config, update_config
from poppy.engine.seed import SeedEngine
from poppy.errors import KeychainUnavailable
from poppy.sync import auto, connection_check
from poppy.sync.choice import SyncChoice, save_answer

KEY = "usr_first"


class SlowServer(ThreadingHTTPServer):
    """Keeps the first upload waiting until ``let_go`` is set."""

    daemon_threads = True

    def __init__(self) -> None:
        self.uploads: list[str] = []
        self.first_upload, self.let_go = threading.Event(), threading.Event()
        super().__init__(("127.0.0.1", 0), _Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def _answer(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._answer({"items": [], "next_cursor": None})

    def do_POST(self) -> None:
        row = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.uploads.append(row["id"])
        self.server.first_upload.set()
        self.server.let_go.wait(20)
        self._answer({"id": row["id"]})


@pytest.fixture
def server():
    slow = SlowServer()
    thread = threading.Thread(target=slow.serve_forever, daemon=True)
    thread.start()
    yield slow
    slow.let_go.set()
    slow.shutdown()
    slow.server_close()


@pytest.fixture
def poppy_dir(tmp_path, monkeypatch, server):
    """A connected install with three memories to upload, and no keychain."""
    path = tmp_path / "poppy"
    monkeypatch.setenv("POPPY_DIR", str(path))
    monkeypatch.delenv(TRAGS_API_KEY_ENV, raising=False)
    monkeypatch.delenv("POPPY_AUTOSYNC_DISABLE", raising=False)
    monkeypatch.setattr("poppy.keychain.available", lambda: False)

    def no_keychain(*_):
        raise KeychainUnavailable("no keychain in this test")

    for name in ("get_secret", "set_secret", "delete_secret"):
        monkeypatch.setattr(f"poppy.keychain.{name}", no_keychain)
    monkeypatch.setattr(auto, "DEBOUNCE_S", 0)
    path.mkdir()
    engine = SeedEngine(path / "memories.db")
    for n in range(3):
        engine.ingest(memory(f"m{n}", "poppy", minutes=n))
    monkeypatch.setattr("poppy.runtime.get_engine", lambda *_a, **_k: SeedEngine(path / "memories.db"))
    update_config(path, lambda config: (config.set("trags-api-key", KEY), config.set("trags-api-url", server.url)))
    save_answer(path, server.url, SyncChoice())
    return path


def _start_worker(poppy_dir, server) -> threading.Thread:
    auto._touch_pending(poppy_dir)
    worker = threading.Thread(target=auto.run_worker, args=(poppy_dir,), daemon=True)
    worker.start()
    assert server.first_upload.wait(20)
    return worker


@pytest.mark.parametrize(("setting", "value", "back"), [("trags-api-key", "", KEY), ("auto-sync", "off", "on")])
def test_turning_sync_off_waits_for_the_upload_in_progress_and_allows_no_other(poppy_dir, server, setting, value, back):
    worker = _start_worker(poppy_dir, server)
    # The upload in progress ends only after the setting was saved.
    release = threading.Timer(0.5, server.let_go.set)
    release.start()

    result = CliRunner().invoke(cli, ["config", "set", setting, value])

    assert server.let_go.is_set()
    assert result.exit_code == 0, result.output
    assert "Waiting for a sync that is still running" in result.output
    assert server.uploads == ["m0"]
    worker.join(20)
    assert not worker.is_alive()

    # A write that checked the setting just before it changed can still start a worker.
    auto._touch_pending(poppy_dir)
    auto.run_worker(poppy_dir)
    assert server.uploads == ["m0"]

    # Nothing was lost: the rest goes up once sync is on again.
    update_config(poppy_dir, lambda config: config.set(setting, back))
    auto._touch_pending(poppy_dir)
    auto.run_worker(poppy_dir)
    assert server.uploads[-2:] == ["m1", "m2"]


def test_another_key_ends_a_sync_that_uses_the_old_one(poppy_dir, server):
    worker = _start_worker(poppy_dir, server)
    update_config(poppy_dir, lambda config: config.set("trags-api-key", "usr_second"))
    server.let_go.set()
    worker.join(20)
    assert not worker.is_alive()
    assert server.uploads == ["m0"]


def test_an_unrelated_setting_does_not_stop_a_sync(poppy_dir, server):
    worker = _start_worker(poppy_dir, server)
    update_config(poppy_dir, lambda config: config.disable_project("x"))
    server.let_go.set()
    worker.join(20)
    assert server.uploads == ["m0", "m1", "m2"]


def test_it_says_so_when_the_running_sync_does_not_stop(poppy_dir, monkeypatch):
    monkeypatch.setattr(auto, "wait_for_worker", lambda *_a, **_k: False)
    result = CliRunner().invoke(cli, ["config", "set", "auto-sync", "off"])
    assert result.exit_code == 1
    assert "still running" in result.output
    assert load_config(poppy_dir).auto_sync == "off"


def test_nothing_waits_when_no_sync_is_running(poppy_dir):
    result = CliRunner().invoke(cli, ["config", "set", "auto-sync", "off"])
    assert result.exit_code == 0
    assert "Waiting" not in result.output


def test_a_manual_sync_goes_on_with_auto_sync_off_but_not_without_a_key(poppy_dir):
    manual, automatic = connection_check(poppy_dir), connection_check(poppy_dir, automatic=True)
    update_config(poppy_dir, lambda config: config.set("auto-sync", "off"))
    assert (manual(), automatic()) == (True, False)
    update_config(poppy_dir, lambda config: config.set("trags-api-key", ""))
    assert not manual()


def test_a_key_in_the_environment_keeps_the_machine_connected_and_it_says_so(poppy_dir, monkeypatch):
    monkeypatch.setenv(TRAGS_API_KEY_ENV, "usr_environment")
    monkeypatch.setattr(auto, "wait_for_worker", lambda *_a, **_k: pytest.fail("nothing to wait for"))
    result = CliRunner().invoke(cli, ["config", "set", "trags-api-key", ""])
    assert result.exit_code == 0, result.output
    assert "still connected to Trags" in result.output
    assert "It stopped" not in result.output
