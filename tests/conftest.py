"""Shared test fixtures.

Every test runs with POPPY_DIR pointed at a per-test temp directory and with
POPPY_TELEMETRY_OFF=1, so the suite can never read or write the real
``~/.poppy`` and never makes telemetry network calls. A few CLI tests used to
fall through to ``Path.home() / ".poppy"`` when they only set client-specific
env vars; this fixture closes that hole for good.

Tests that exercise telemetry-on behavior opt back in explicitly, either via
``monkeypatch.delenv("POPPY_TELEMETRY_OFF")`` or CliRunner's
``env={"POPPY_TELEMETRY_OFF": None}``.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

_AI_TOOLS = frozenset({"claude", "cursor-agent", "codex", "gemini"})
_real_which = shutil.which


@pytest.fixture(autouse=True)
def _available_doctor_models(monkeypatch):
    """Keep model construction deterministic without changing when models load."""
    from test_engine_bloom import _FakeBiEncoder, _FakeCrossEncoder

    from poppy.engine._fastembed_loader import FastembedModels

    original = FastembedModels.check_available

    monkeypatch.setattr(FastembedModels, "check_available", lambda self, **kwargs: None)
    monkeypatch.setattr("fastembed.TextEmbedding", lambda *args, **kwargs: _FakeBiEncoder())
    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", lambda *args, **kwargs: _FakeCrossEncoder())
    return original


@pytest.fixture
def real_model_health(monkeypatch, _available_doctor_models):
    """Let model-health tests exercise the real availability check."""
    monkeypatch.setattr("poppy.engine._fastembed_loader.FastembedModels.check_available", _available_doctor_models)


@pytest.fixture(autouse=True)
def _isolate_poppy_env(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    poppy_dir = tmp_path_factory.mktemp("poppy-dir")
    monkeypatch.setenv("POPPY_DIR", str(poppy_dir))
    monkeypatch.setenv("POPPY_TELEMETRY_OFF", "1")
    # A real sync worker is a detached process that outlives the test.
    monkeypatch.setenv("POPPY_AUTOSYNC_DISABLE", "1")
    monkeypatch.delenv("POPPY_TELEMETRY_HOST", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_PLUGIN_CACHE_DIR", raising=False)
    # A developer's own model settings must not decide where a test's text goes.
    for name in (
        "POPPY_CONSOLIDATE",
        "POPPY_CONSOLIDATE_MODEL",
        "POPPY_CONSOLIDATE_BASE_URL",
        "POPPY_CONSOLIDATE_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _hide_real_ai_tools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never let a test find the AI tools installed on this machine.

    The suite then behaves the same with and without them and can never start
    one. A stand-in that a test writes into its own ``tmp_path`` is still found.
    """

    def which(cmd: str, *args, **kwargs) -> str | None:
        found = _real_which(cmd, *args, **kwargs)
        if cmd in _AI_TOOLS and found and not Path(found).is_relative_to(tmp_path):
            return None
        return found

    monkeypatch.setattr("shutil.which", which)


@pytest.fixture
def ai_tools(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Make exactly these AI tools look installed: ``ai_tools("codex")``."""

    def install(*names: str) -> None:
        def which(cmd: str, *args, **kwargs) -> str | None:
            if cmd in _AI_TOOLS:
                return f"/usr/bin/{cmd}" if cmd in names else None
            return _real_which(cmd, *args, **kwargs)

        monkeypatch.setattr("shutil.which", which)

    return install


@pytest.fixture
def chosen_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A finished model choice, so a chat from any app has somewhere it may go.

    For tests about what happens around an extraction. They replace the model
    call itself, so nothing is ever sent to this address.
    """
    monkeypatch.setenv("POPPY_CONSOLIDATE_MODEL", "test-model")
    monkeypatch.setenv("POPPY_CONSOLIDATE_BASE_URL", "http://localhost:9/v1")


@pytest.fixture(autouse=True)
def _isolate_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let the test suite touch the real OS keychain.

    Installs a fresh in-memory keyring backend per test and clears the
    POPPY_DB_KEY env override so encryption tests start from a known state.
    ``keyring`` is a base dependency, so the backend swap runs everywhere; the
    ``ImportError`` guard below stays only for an ancient env that predates
    keyring being a base dep, where it degrades to a no-op.
    """
    monkeypatch.delenv("POPPY_DB_KEY", raising=False)
    monkeypatch.delenv("POPPY_TRAGS_API_KEY", raising=False)
    # The swap below only covers this process. Commands a test starts inherit this
    # instead, and Poppy treats the "fail" backend as having no keychain.
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.fail.Keyring")
    # The keychain read of an API key is cached per process; clear it so a value
    # cached in one test can never leak into the next.
    from poppy.config import _reset_key_cache

    _reset_key_cache()
    try:
        import keyring
        from keyring.backend import KeyringBackend
    except ImportError:
        yield
        return

    class _MemoryKeyring(KeyringBackend):
        priority = 1

        def __init__(self) -> None:
            super().__init__()
            self._store: dict[tuple[str, str], str] = {}

        def get_password(self, service: str, username: str) -> str | None:
            return self._store.get((service, username))

        def set_password(self, service: str, username: str, password: str) -> None:
            self._store[(service, username)] = password

        def delete_password(self, service: str, username: str) -> None:
            if (service, username) not in self._store:
                from keyring.errors import PasswordDeleteError

                raise PasswordDeleteError("not found")
            del self._store[(service, username)]

    previous = keyring.get_keyring()
    keyring.set_keyring(_MemoryKeyring())
    try:
        yield
    finally:
        keyring.set_keyring(previous)


@pytest.fixture
def synced_state():
    """Build state for a remote with prior upload evidence, without filtering rows."""
    from poppy.sync.state import PUSH_WATERMARK_VERSION, RemoteState, SyncState

    def make(url="https://trags.test", *, last_pushed_at="2020-01-01T00:00:00+00:00"):
        return SyncState(
            remotes={url: RemoteState(last_pushed_at=last_pushed_at, push_watermark_v=PUSH_WATERMARK_VERSION)}
        )

    return make


@pytest.fixture(autouse=True)
def _sync_question_answered(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Count "what may sync?" as answered, so sync tests can push from a bare store.

    Tests about the question itself ask for it with ``@pytest.mark.sync_question``.
    """
    if request.node.get_closest_marker("sync_question") is None:
        monkeypatch.setattr("poppy.sync.choice.SyncChoice.answered", lambda self, url: True)
