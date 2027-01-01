"""Where a chat may go: its own app's tool, or a model the user chose. Nothing else.

The receivers are stubbed at the process and HTTP boundary, so everything above
them is the production path, and a call that should not happen is recorded
rather than sent.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import poppy.consolidation
from poppy.capture import backend, journal
from poppy.capture.reconciler import detect_conflicts
from poppy.capture.watermark import get_watermark, set_watermark
from poppy.config import PoppyConfig, save_config
from poppy.consolidation import (
    call_llm,
    consolidate_capture_event,
    consolidate_compact_event,
    consolidate_stop_event,
)
from poppy.engine.seed import SeedEngine
from poppy.errors import ConflictCheckSkipped
from poppy.models import Memory, Source
from poppy.write_flow import remember

EXISTING = "Use all-MiniLM for embeddings."
REPLACEMENT = "Use bge-large for embeddings instead."
ANSWERS = {
    "extract": [{"type": "decision", "content": REPLACEMENT}],
    "verdict": [{"id": "existing", "confidence": 0.9, "lost": "", "reason": "replaces"}],
}


def _answer(prompt: str) -> str:
    """What a model says to either of the two prompts a capture pass sends."""
    return json.dumps(ANSWERS["verdict" if EXISTING in prompt else "extract"])


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Record every process start and request, and answer both like a working model."""
    log = SimpleNamespace(tools=[], requests=[], tool_works=True)

    def run(cmd, **kwargs):
        log.tools.append(cmd[0])
        if not log.tool_works:
            return SimpleNamespace(returncode=1, stdout="", stderr="login required")
        return SimpleNamespace(returncode=0, stdout=_answer(kwargs["input"]), stderr="")

    def respond(request: httpx.Request) -> httpx.Response:
        log.requests.append(request)
        prompt = json.loads(request.content)["messages"][0]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": _answer(prompt)}}]})

    real = poppy.consolidation._http_client
    monkeypatch.setattr(
        "poppy.consolidation.subprocess", SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)
    )
    monkeypatch.setattr(
        "poppy.consolidation._http_client", lambda **kw: real(**kw, transport=httpx.MockTransport(respond))
    )
    return log


def _codex_rows(n: int = 6) -> list[dict]:
    rows: list[dict] = [{"type": "session_meta", "payload": {"id": "s"}}]
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        kind = "input_text" if role == "user" else "output_text"
        content = [{"type": kind, "text": f"turn {i}: a substantive discussion of the embeddings model choice {i}"}]
        rows.append({"type": "response_item", "payload": {"type": "message", "role": role, "content": content}})
    return rows


def _claude_rows(n: int = 6) -> list[dict]:
    rows = []
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        text = f"turn {i}: a substantive discussion of the embeddings model choice {i}"
        rows.append({"type": role, "message": {"role": role, "content": text}})
    return rows


def _cursor_rows(n: int = 6) -> list[dict]:
    rows = []
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        text = f"turn {i}: a substantive discussion of the embeddings model choice {i}"
        rows.append({"role": role, "message": {"content": [{"type": "text", "text": text}]}})
    return rows


def _write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return path


def _memory(mid: str, content: str, *, source: str = "manual") -> Memory:
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    return Memory(
        id=mid,
        content=content,
        memory_type="decision",
        source=Source(type=source, session_id=None, timestamp=now),
        project=None,
        related_to=[],
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def poppy_dir(tmp_path: Path) -> Path:
    return tmp_path / "poppy"


@pytest.fixture
def store(poppy_dir: Path, monkeypatch: pytest.MonkeyPatch) -> SeedEngine:
    """A consented store holding one memory that the extracted one contradicts."""
    monkeypatch.setenv("POPPY_DIR", str(poppy_dir))
    save_config(PoppyConfig(poppy_dir=poppy_dir, consent="granted"))
    engine = SeedEngine(db_path=poppy_dir / "memories.db")
    engine.ingest(_memory("existing", EXISTING))
    monkeypatch.setattr("poppy.consolidation.get_engine", lambda *_a, **_k: engine)
    monkeypatch.setattr("poppy.sync.auto.trigger", lambda *_a, **_k: False)
    return engine


# --- which app a chat came from --------------------------------------------


@pytest.mark.parametrize(
    ("path", "rows", "app"),
    [
        (".claude/projects/p/s.jsonl", _claude_rows(), "claude-code"),
        (".cursor/projects/p/s.jsonl", _cursor_rows(), "cursor"),
        (".codex/sessions/s.jsonl", _codex_rows(), "codex"),
        # The records decide, whatever folder the file is in.
        (".claude/projects/p/s.jsonl", _codex_rows(), "codex"),
        (".codex/sessions/s.jsonl", _claude_rows(), "claude-code"),
        ("elsewhere/s.jsonl", _codex_rows(), "codex"),
        # Nothing in the file says, so its folder does.
        (".claude/projects/p/s.jsonl", [], "claude-code"),
        (".codex/sessions/s.jsonl", [], "codex"),
        (".cursor/projects/p/s.jsonl", [], "cursor"),
        (".gemini/tmp/s.jsonl", [{"kind": "unknown"}], "gemini"),
        ("elsewhere/s.jsonl", [], None),
    ],
)
def test_app_from_transcript(tmp_path: Path, path: str, rows: list[dict], app: str | None) -> None:
    assert backend.app_from_transcript(_write(tmp_path / path, rows)) == app


def test_app_from_transcript_without_a_file(tmp_path: Path) -> None:
    assert backend.app_from_transcript(tmp_path / ".codex" / "sessions" / "gone.jsonl") == "codex"
    assert backend.app_from_transcript(tmp_path / "gone.jsonl") is None
    assert backend.app_from_transcript(tmp_path) is None  # a folder, not a file
    assert backend.app_from_transcript(None) is None
    assert backend.app_from_transcript("") is None


def test_app_from_payload_trusts_cursors_own_marker(tmp_path: Path) -> None:
    transcript = str(_write(tmp_path / ".claude/projects/p/s.jsonl", _claude_rows()))
    assert backend.app_from_payload({"cursor_version": "1", "transcript_path": transcript}) == "cursor"
    assert backend.app_from_payload({"_poppy_host": "cursor"}) == "cursor"
    assert backend.app_from_payload({"transcript_path": transcript}) == "claude-code"
    assert backend.app_from_payload({}) is None


def test_own_tool_is_only_that_apps_tool(ai_tools) -> None:
    ai_tools("claude", "codex")
    assert backend.own_tool("claude-code") == "claude"
    assert backend.own_tool("codex") == "codex"
    assert backend.own_tool("cursor") is None
    assert backend.own_tool("some-other-app") is None
    assert backend.own_tool(None) is None


# --- what counts as a chosen model -----------------------------------------


def test_a_model_without_an_address_is_not_a_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    cfg = PoppyConfig(consolidate_model="gpt-test")
    assert backend.chosen_model(cfg) is None
    assert backend.choice_problem(cfg) == "the model gpt-test has no address"


@pytest.mark.parametrize(
    ("model", "url", "problem"),
    [
        (None, None, None),  # nothing started, so nothing to finish
        (None, "https://llm.test/v1", "no model is set for llm.test"),
        ("m", "https://llm.test/v1", "llm.test needs a key"),
        ("m", "ftp://llm.test/v1", "the address is not a valid http or https address"),
        ("m", "https://user:secret@llm.test/v1", "the address is not a valid http or https address"),
    ],
)
def test_an_incomplete_choice_is_explained(model: str | None, url: str | None, problem: str | None) -> None:
    cfg = PoppyConfig(consolidate_model=model, consolidate_base_url=url)
    assert backend.chosen_model(cfg) is None
    assert backend.choice_problem(cfg) == problem


def test_the_choice_can_come_from_poppys_own_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POPPY_CONSOLIDATE_MODEL", "m")
    monkeypatch.setenv("POPPY_CONSOLIDATE_BASE_URL", "https://llm.test:8443/v1")
    monkeypatch.setenv("POPPY_CONSOLIDATE_API_KEY", "poppy-key")
    chosen = backend.chosen_model(PoppyConfig())
    assert chosen is not None
    assert (chosen.model, chosen.host, chosen.receiver) == ("m", "llm.test", "llm.test:8443")
    assert chosen.api_key == "poppy-key"
    assert "poppy-key" not in repr(chosen)


@pytest.mark.parametrize(
    ("url", "key"),
    [
        ("https://api.openai.com/v1", "sk-openai"),
        ("https://API.OpenAI.com/v1", "sk-openai"),
        ("https://llm.test/v1", None),
        ("https://api.openai.com.evil.test/v1", None),
        ("https://eu.api.openai.com/v1", None),
    ],
)
def test_the_openai_key_only_goes_to_openai(monkeypatch: pytest.MonkeyPatch, url: str, key: str | None) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    chosen = backend.chosen_model(PoppyConfig(consolidate_model="m", consolidate_base_url=url))
    assert (chosen.api_key if chosen else None) == key


def test_the_openai_key_is_not_sent_to_a_local_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    chosen = backend.chosen_model(PoppyConfig(consolidate_model="m", consolidate_base_url="http://localhost:1/v1"))
    assert chosen is not None and chosen.api_key is None


@pytest.mark.parametrize(
    ("host", "local"),
    [
        ("localhost", True),
        ("LocalHost.", True),
        ("ollama.localhost", True),
        ("127.0.0.1", True),
        ("127.7.7.7", True),
        ("::1", True),
        ("0.0.0.0", True),
        ("192.168.1.9", False),
        ("localhost.evil.test", False),
        ("127.evil.test", False),
        ("127.0.0.1.evil.test", False),
    ],
)
def test_only_this_machine_is_local(host: str, local: bool) -> None:
    assert backend.is_loopback(host) is local


def test_the_keychain_is_not_read_without_a_model_and_an_address(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(_account):
        raise AssertionError("no key is needed yet")

    monkeypatch.setattr("poppy.config._keychain_get_key", unexpected)
    assert backend.chosen_model(PoppyConfig()) is None
    assert backend.chosen_model(PoppyConfig(consolidate_model="m")) is None
    assert backend.chosen_model(PoppyConfig(consolidate_base_url="https://llm.test/v1")) is None


@pytest.mark.parametrize(
    ("model", "url", "cloud"),
    [
        ("gpt-oss:120b-cloud", "http://localhost:11434/v1", True),
        ("some-model:cloud", "http://localhost:11434/v1", True),
        ("qwen3:8b", "http://localhost:11434/v1", False),
        ("cloudy", "http://localhost:11434/v1", False),
    ],
)
def test_ollama_cloud_models_are_recognised(model: str, url: str, cloud: bool) -> None:
    chosen = backend.chosen_model(PoppyConfig(consolidate_model=model, consolidate_base_url=url))
    assert chosen is not None and chosen.ollama_cloud is cloud


# --- the text that says saving is off --------------------------------------


def test_saving_off_text_names_the_app_the_tool_and_both_fixes() -> None:
    text = backend.saving_off_text("codex")
    assert "Codex" in text and "`codex`" in text
    assert "Nothing from these chats is sent or saved" in text
    assert "poppy autocapture model" in text
    assert "Claude Code" not in text


def test_saving_off_text_mentions_the_old_receiver_only_where_it_applied(ai_tools) -> None:
    earlier = "Earlier versions of Poppy sent these chats to Claude Code."
    ai_tools("claude")
    assert earlier in backend.saving_off_text("cursor")
    assert earlier in backend.saving_off_text(None)
    assert earlier not in backend.saving_off_text("claude-code")
    ai_tools()
    assert earlier not in backend.saving_off_text("cursor")


def test_saving_off_text_for_an_unidentified_app_says_so() -> None:
    assert "could not tell which app" in backend.saving_off_text(None)


# --- nothing leaves without permission -------------------------------------


@pytest.mark.parametrize("name", ["cursor", "codex", "gemini", "unidentified", "no transcript"])
def test_a_chat_from_another_app_never_goes_to_claude(tmp_path, ai_tools, sent, store, poppy_dir, capsys, name) -> None:
    ai_tools("claude")
    transcript = {
        "cursor": _write(tmp_path / ".cursor/projects/p/s.jsonl", _cursor_rows()),
        "codex": _write(tmp_path / ".codex/sessions/s.jsonl", _codex_rows()),
        "gemini": _write(tmp_path / ".gemini/tmp/s.jsonl", [{"kind": "unknown"}] * 6),
        "unidentified": _write(tmp_path / "elsewhere/s.jsonl", [{"kind": "unknown"}] * 6),
        "no transcript": None,
    }[name]
    path = str(transcript) if transcript else None
    payload = {"session_id": "s", "transcript_path": path, "cwd": str(tmp_path), "compact_summary": "We chose a model."}

    assert consolidate_stop_event(payload) == 0
    assert consolidate_capture_event(payload) == 0
    assert consolidate_compact_event(payload) == 0
    # The same holds one layer down, behind the switch that turned capture off.
    assert call_llm("extract", transcript_path=path, cfg=PoppyConfig()) == []

    assert sent.tools == [] and sent.requests == []
    assert "nothing sent" in capsys.readouterr().err
    assert get_watermark(poppy_dir, "s") == 0


@pytest.mark.parametrize("source", ["cursor", "codex", "gemini", "manual", "some-other-app"])
def test_a_conflict_check_on_another_apps_memory_never_goes_to_claude(ai_tools, sent, store, source) -> None:
    ai_tools("claude")
    with pytest.raises(ConflictCheckSkipped, match="poppy autocapture model"):
        detect_conflicts(store, _memory("new", REPLACEMENT, source=source), cfg=PoppyConfig())
    assert sent.tools == [] and sent.requests == []


def test_a_codex_chat_in_a_claude_folder_does_not_use_claude(tmp_path, ai_tools, sent, store) -> None:
    ai_tools("claude")
    transcript = _write(tmp_path / ".claude/projects/p/s.jsonl", _codex_rows())
    payload = {"session_id": "s", "transcript_path": str(transcript), "cwd": str(tmp_path)}
    assert consolidate_stop_event(payload) == 0
    assert sent.tools == [] and sent.requests == []


def test_model_without_an_address_sends_nothing(tmp_path, monkeypatch, sent, store, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("POPPY_CONSOLIDATE_MODEL", "gpt-test")
    transcript = _write(tmp_path / ".codex/sessions/s.jsonl", _codex_rows())
    payload = {"session_id": "s", "transcript_path": str(transcript), "cwd": str(tmp_path)}
    assert consolidate_stop_event(payload) == 0
    assert call_llm("extract", transcript_path=str(transcript), cfg=PoppyConfig()) == []
    assert sent.requests == []
    assert "the model gpt-test has no address" in capsys.readouterr().err


# --- the same receiver reads the chat and judges the conflict --------------


def test_a_codex_chat_uses_codex_for_both_steps(tmp_path, ai_tools, sent, store) -> None:
    ai_tools("claude", "codex")
    transcript = _write(tmp_path / ".codex/sessions/s.jsonl", _codex_rows())
    payload = {"session_id": "s", "transcript_path": str(transcript), "cwd": str(tmp_path)}

    assert consolidate_stop_event(payload) == 1

    assert sent.tools == ["codex", "codex"]
    assert sent.requests == []
    [kept] = store.list_all(limit=10)
    assert kept.content == REPLACEMENT  # the verdict was heard, not only asked for
    assert kept.source.type == "codex"


def test_an_unidentified_chat_is_stamped_as_before_but_judged_by_the_chosen_model(
    tmp_path, ai_tools, chosen_model, sent, store
) -> None:
    """The default stamp says claude-code; it must not send the conflict check to claude."""
    ai_tools("claude")
    payload = {"session_id": "s", "compact_summary": "We chose a model.", "cwd": str(tmp_path)}
    assert consolidate_compact_event(payload) == 1
    assert sent.tools == []
    assert len(sent.requests) == 2
    assert store.list_all(limit=10)[0].source.type == "claude-code"


@pytest.mark.parametrize(
    ("url", "key"), [("https://llm.test/v1", "test-key"), ("http://localhost:11434/v1", None)], ids=["hosted", "local"]
)
def test_a_chosen_model_reads_the_chat_when_no_tool_is_installed(tmp_path, monkeypatch, sent, store, url, key) -> None:
    monkeypatch.setenv("POPPY_CONSOLIDATE_MODEL", "test-model")
    monkeypatch.setenv("POPPY_CONSOLIDATE_BASE_URL", url)
    if key:
        monkeypatch.setenv("POPPY_CONSOLIDATE_API_KEY", key)
    transcript = _write(tmp_path / ".codex/sessions/s.jsonl", _codex_rows())
    payload = {"session_id": "s", "transcript_path": str(transcript), "cwd": str(tmp_path)}

    assert consolidate_stop_event(payload) == 1

    assert sent.tools == []
    assert [str(request.url) for request in sent.requests] == [f"{url}/chat/completions"] * 2
    for request in sent.requests:
        assert request.headers.get("Authorization") == (f"Bearer {key}" if key else None)
    # Provenance follows the app even though its tool was not there to read the chat.
    assert store.list_all(limit=10)[0].source.type == "codex"


def test_a_chosen_model_takes_over_when_the_own_tool_fails(tmp_path, ai_tools, chosen_model, sent, store) -> None:
    ai_tools("codex")
    sent.tool_works = False
    transcript = _write(tmp_path / ".codex/sessions/s.jsonl", _codex_rows())
    payload = {"session_id": "s", "transcript_path": str(transcript), "cwd": str(tmp_path)}
    assert consolidate_stop_event(payload) == 1
    assert sent.tools == ["codex", "codex"]
    assert len(sent.requests) == 2


@pytest.mark.parametrize("tools", [(), ("codex",)], ids=["nowhere to send", "own tool fails"])
def test_a_window_that_was_not_saved_keeps_its_watermark(tmp_path, ai_tools, sent, store, poppy_dir, tools) -> None:
    ai_tools("claude", *tools)
    sent.tool_works = False
    set_watermark(poppy_dir, "s", 1)
    transcript = _write(tmp_path / ".codex/sessions/s.jsonl", _codex_rows())
    payload = {"session_id": "s", "transcript_path": str(transcript), "cwd": str(tmp_path)}

    assert consolidate_stop_event(payload) == 0
    assert consolidate_capture_event(payload) == 0

    assert get_watermark(poppy_dir, "s") == 1
    assert journal.read_last(poppy_dir) is None
    assert set(sent.tools) == set(tools)
    # Once the app's tool works, the turns that were left are read after all.
    ai_tools("codex")
    sent.tool_works = True
    assert consolidate_stop_event(payload) == 1
    assert get_watermark(poppy_dir, "s") == 6


# --- a skipped conflict check is reported, and the save still happens ------


def test_a_skipped_check_is_reported_and_the_memory_is_saved(ai_tools, sent, store, poppy_dir) -> None:
    ai_tools("claude")
    result = remember(
        store, poppy_dir, content=REPLACEMENT, memory_type="decision", source="cursor", auto_supersede=True
    )
    assert result.wrote is True
    assert store.get(result.memory.id) is not None
    assert store.get("existing") is not None
    assert result.conflicts == []
    assert result.conflict_error is not None
    assert result.conflict_error.startswith("conflict check skipped")
    assert "poppy autocapture model" in result.conflict_error
    assert sent.tools == [] and sent.requests == []


def test_a_direct_save_is_judged_by_the_tool_it_was_saved_from(ai_tools, sent, store, poppy_dir) -> None:
    ai_tools("claude", "codex")
    result = remember(
        store, poppy_dir, content=REPLACEMENT, memory_type="decision", source="codex", auto_supersede=True
    )
    assert result.superseded_id == "existing"
    assert result.conflict_error is None
    assert sent.tools == ["codex"]


def test_nothing_to_compare_with_is_not_a_skipped_check(tmp_path, sent) -> None:
    engine = SeedEngine(db_path=tmp_path / "memories.db")
    assert detect_conflicts(engine, _memory("new", REPLACEMENT), cfg=PoppyConfig()) == []


def test_a_saved_key_does_not_follow_an_env_address_to_another_host(monkeypatch, tmp_path):
    cfg = PoppyConfig(
        poppy_dir=tmp_path,
        consolidate_model="m",
        consolidate_base_url="https://saved.example/v1",
        consolidate_api_key="saved-key",
    )
    assert backend.chosen_model(cfg).api_key == "saved-key"

    monkeypatch.setenv("POPPY_CONSOLIDATE_BASE_URL", "https://other.example/v1")
    assert backend.chosen_model(cfg) is None
    assert backend.choice_problem(cfg) == "other.example needs a key"

    monkeypatch.setenv("POPPY_CONSOLIDATE_API_KEY", "other-key")
    assert backend.chosen_model(cfg).api_key == "other-key"
