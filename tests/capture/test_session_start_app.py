"""What a session start says when the app's chats cannot be saved.

The line has to be about the app of this session: another app whose tool works
here must neither hide the problem nor cause a false alarm.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from poppy.cli.hooks import hook

CLAUDE = [{"type": "user", "message": {"role": "user", "content": "hello there"}}]
CODEX = [{"type": "session_meta", "payload": {"id": "s"}}]


@pytest.fixture
def poppy_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "poppy"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"consent": "granted", "engine": "seed"}))
    monkeypatch.setenv("POPPY_DIR", str(path))
    return path


def _transcript(tmp_path: Path, folder: str, rows: list[dict] | None) -> str:
    """A transcript path in ``folder``; ``None`` for rows means the file is not there yet."""
    path = tmp_path / folder / "s.jsonl"
    if rows is not None:
        path.parent.mkdir(parents=True)
        path.write_text("\n".join(json.dumps(row) for row in rows))
    return str(path)


def _start(tmp_path: Path, **payload):
    payload = {"cwd": str(tmp_path), "session_id": "s", "hook_event_name": "SessionStart", **payload}
    result = CliRunner().invoke(hook, ["session-start"], input=json.dumps(payload))
    assert result.exit_code == 0
    return result


@pytest.mark.parametrize(
    ("folder", "rows", "label", "tool", "other_tool"),
    [
        (".claude/projects/p", CLAUDE, "Claude Code", "claude", "codex"),
        (".claude/projects/p", None, "Claude Code", "claude", "codex"),
        (".codex/sessions", CODEX, "Codex", "codex", "claude"),
        (".codex/sessions", None, "Codex", "codex", "claude"),
        (".gemini/tmp", [], "Gemini", "gemini", "claude"),
        # A Codex chat resumed from a Claude Code folder is still a Codex chat.
        (".claude/projects/p", CODEX, "Codex", "codex", "claude"),
    ],
)
def test_the_person_is_told_which_app_is_not_saved(
    tmp_path, poppy_dir, ai_tools, folder, rows, label, tool, other_tool
) -> None:
    ai_tools(other_tool)
    envelope = json.loads(_start(tmp_path, transcript_path=_transcript(tmp_path, folder, rows)).stdout)
    for text in (envelope["systemMessage"], envelope["hookSpecificOutput"]["additionalContext"]):
        assert "INACTIVE" in text
        assert f"Saving from {label} is off" in text
        assert f"`{tool}`" in text
        assert "poppy autocapture model" in text


def test_the_app_whose_tool_works_is_not_bothered(tmp_path, poppy_dir, ai_tools) -> None:
    ai_tools("codex")
    transcript = _transcript(tmp_path, ".codex/sessions", CODEX)
    envelope = json.loads(_start(tmp_path, transcript_path=transcript).stdout)
    assert "active" in envelope["hookSpecificOutput"]["additionalContext"]
    assert "INACTIVE" not in json.dumps(envelope)


def test_cursor_hears_it_on_stderr_only(tmp_path, poppy_dir, ai_tools) -> None:
    ai_tools("claude")
    result = _start(tmp_path, cursor_version="1", transcript_path=None)
    assert result.stdout == ""
    assert "Saving from Cursor is off" in result.stderr
    assert "Earlier versions of Poppy sent these chats to Claude Code." in result.stderr


@pytest.mark.parametrize("payload", [{}, {"transcript_path": None}, {"transcript_path": "/elsewhere/s.jsonl"}])
def test_an_app_that_is_not_known_yet_is_not_called_off(tmp_path, poppy_dir, ai_tools, payload) -> None:
    ai_tools("codex")
    assert "INACTIVE" not in _start(tmp_path, **payload).stdout


def test_forcing_capture_on_does_not_make_an_app_active(tmp_path, poppy_dir, ai_tools, monkeypatch) -> None:
    ai_tools("claude")
    monkeypatch.setenv("POPPY_CONSOLIDATE", "1")
    transcript = _transcript(tmp_path, ".codex/sessions", CODEX)
    assert "Saving from Codex is off" in _start(tmp_path, transcript_path=transcript).stdout


@pytest.mark.usefixtures("chosen_model")
def test_a_chosen_model_makes_it_active(tmp_path, poppy_dir) -> None:
    transcript = _transcript(tmp_path, ".codex/sessions", CODEX)
    assert "INACTIVE" not in _start(tmp_path, transcript_path=transcript).stdout


@pytest.mark.parametrize(
    "settings",
    [{"consent": "denied"}, {"consent": "granted", "disabled_projects": ["repo"]}],
    ids=["opted out", "project off"],
)
def test_a_deliberate_off_is_not_reported_as_a_missing_tool(tmp_path, poppy_dir, settings) -> None:
    (poppy_dir / "config.json").write_text(json.dumps({"engine": "seed", **settings}))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("")
    transcript = _transcript(tmp_path, ".codex/sessions", CODEX)
    assert "Saving from" not in _start(tmp_path, cwd=str(repo), transcript_path=transcript).stdout


@pytest.mark.parametrize("command", ["session-end", "post-compact", "stop"])
def test_hooks_of_an_unsaved_app_start_no_worker_and_log_nothing(
    tmp_path, poppy_dir, ai_tools, monkeypatch, command
) -> None:
    ai_tools("claude")
    spawned: list = []
    monkeypatch.setattr("poppy.cli.hooks._spawn_detached_worker", lambda *args: spawned.append(args))
    payload = {
        "cwd": str(tmp_path),
        "session_id": "s",
        "compact_summary": "We chose a model.",
        "transcript_path": _transcript(tmp_path, ".codex/sessions", CODEX),
    }
    assert CliRunner().invoke(hook, [command], input=json.dumps(payload)).exit_code == 0
    assert spawned == []
    assert not list(poppy_dir.glob("*-debug.log"))
