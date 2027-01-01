"""Saving from Hermes Agent: which turns are sent, and what happens with the answer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from poppy import consolidation
from poppy.capture import _state, hermes
from poppy.capture.backend import HERMES, saving_off_text
from poppy.capture.orchestrator import CaptureOutcome
from poppy.capture.policy import CaptureStatus, evaluate
from poppy.cli.main import cli
from poppy.config import PoppyConfig, load_config, update_config
from poppy.project import ProjectName

ANSWER = json.dumps([{"type": "decision", "content": "Money is stored as integer cents."}])


@pytest.fixture
def poppy_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "poppy"
    monkeypatch.setenv("POPPY_DIR", str(path))
    monkeypatch.delenv("POPPY_CONSOLIDATE", raising=False)
    # Fast keyword-only engine: these tests are not about retrieval.
    from poppy.runtime import get_fast_engine

    monkeypatch.setattr(hermes, "get_engine", lambda path, **_: get_fast_engine(path))
    _allow(path)
    return path


def _allow(poppy_dir: Path, answer: str = "granted") -> None:
    update_config(poppy_dir, lambda cfg: setattr(cfg, "hermes_consent", answer))


def _chat(count: int, start: int = 0) -> list[dict[str, str]]:
    return [
        {"role": "assistant" if n % 2 else "user", "text": f"message number {n}"} for n in range(start, start + count)
    ]


def _prepare(messages: list[dict], session: str = "s1", **extra) -> dict:
    return hermes.prepare({"session_id": session, "messages": messages, **extra})


def _store(prepared: dict, reply: str | None = ANSWER, session: str = "s1", **extra) -> int:
    return hermes.store({"session_id": session, "reply": reply, **prepared, **extra})


def _memories(poppy_dir: Path):
    from poppy.runtime import get_fast_engine

    return get_fast_engine(poppy_dir).list_all(limit=50)


# --- What is sent ---------------------------------------------------------


def test_chat_is_sent_and_saved_with_its_source_and_project(poppy_dir: Path) -> None:
    prepared = _prepare(_chat(4), project="web")
    assert "message number 0" in prepared["prompt"]
    assert _store(prepared, project="web") == 1

    [memory] = _memories(poppy_dir)
    assert (memory.content, memory.project) == ("Money is stored as integer cents.", "web")
    assert (memory.source.type, memory.source.session_id) == ("hermes-agent", "s1")


def test_the_same_chat_handed_over_again_sends_only_new_turns(poppy_dir: Path) -> None:
    _store(_prepare(_chat(4)))
    assert _prepare(_chat(4)) == {}

    prompt = _prepare(_chat(9))["prompt"]
    assert "message number 3" not in prompt
    assert "message number 4" in prompt


def test_nothing_worth_keeping_still_counts_as_read(poppy_dir: Path) -> None:
    assert _store(_prepare(_chat(4)), reply="[]") == 0
    assert _prepare(_chat(4)) == {}


@pytest.mark.parametrize("session", ["s1", "s2"])
def test_turns_read_before_compaction_are_not_sent_again(poppy_dir: Path, session: str) -> None:
    _store(_prepare(_chat(12)))
    summary = {"role": "user", "text": "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted"}
    # Fewer messages than were read before: a turn count would skip the new ones.
    messages = [summary, *_chat(2, start=10), *_chat(4, start=12)]

    prompt = _prepare(messages, session=session, parent_session_id="s1")["prompt"]

    assert "COMPACTION" not in prompt
    assert "message number 11" not in prompt
    assert "message number 12" in prompt


def test_a_long_chat_is_read_from_the_end(poppy_dir: Path) -> None:
    messages = [{**turn, "text": turn["text"] + " " + "x" * 1000} for turn in _chat(100)]
    prompt = _prepare(messages)["prompt"]
    assert "message number 99" in prompt
    assert "message number 1 " not in prompt
    assert len(prompt) < hermes.MAX_TRANSCRIPT_CHARS + 2000


def test_memories_saved_during_the_chat_are_named_so_they_are_skipped(poppy_dir: Path) -> None:
    prompt = _prepare(_chat(4), saved=["Refunds need\ntwo people."])["prompt"]
    assert "Already stored during this session, skip these:\n- Refunds need two people.\n" in prompt
    assert "Already stored during" not in _prepare(_chat(4), saved=[])["prompt"]


@pytest.mark.parametrize(
    "messages",
    [
        [],
        None,
        _chat(3),
        [{"role": "assistant", "text": f"reminder {n}"} for n in range(6)],
        [{"role": "tool", "text": f"output {n}"} for n in range(6)],
    ],
)
def test_too_little_to_read_sends_nothing(poppy_dir: Path, messages) -> None:
    assert _prepare(messages) == {}


def test_the_last_messages_of_a_chat_read_before_are_sent(poppy_dir: Path) -> None:
    _store(_prepare(_chat(4)))
    assert "message number 4" in _prepare(_chat(5))["prompt"]

    only_an_answer = [*_chat(4), {"role": "assistant", "text": "a scheduled reminder"}]
    assert _prepare(only_an_answer) == {}


# --- The answer -----------------------------------------------------------


@pytest.mark.parametrize("reply", [None, "", "Sorry, I cannot do that."])
def test_no_answer_and_no_chosen_model_sends_nothing_and_retries_later(poppy_dir: Path, monkeypatch, reply) -> None:
    monkeypatch.setattr(consolidation, "call_host_cli", lambda *a, **k: pytest.fail("used another app's tool"))
    monkeypatch.setattr(consolidation, "call_openai_compat", lambda *a, **k: pytest.fail("sent the chat somewhere"))
    monkeypatch.setattr("poppy.capture.backend.shutil.which", lambda name: f"/bin/{name}")

    assert _store(_prepare(_chat(4)), reply=reply) == 0
    assert _prepare(_chat(4)) != {}


def test_no_answer_uses_the_chosen_model(poppy_dir: Path, monkeypatch) -> None:
    def choose(cfg: PoppyConfig) -> None:
        cfg.consolidate_model, cfg.consolidate_base_url = "small", "http://localhost:11434/v1"

    update_config(poppy_dir, choose)
    receivers = []

    def answer(prompt, *, base_url, **_):
        receivers.append(base_url)
        return ANSWER

    monkeypatch.setattr(consolidation, "call_openai_compat", answer)
    assert _store(_prepare(_chat(4)), reply=None) == 1
    assert receivers == ["http://localhost:11434/v1"]
    assert _prepare(_chat(4)) == {}


def test_a_failed_save_leaves_the_turns_for_next_time(poppy_dir: Path, monkeypatch) -> None:
    prepared = _prepare(_chat(4))

    def fail(self, plan) -> CaptureOutcome:
        self._extract(plan)
        raise OSError("disk full")

    monkeypatch.setattr(hermes.CaptureOrchestrator, "run", fail)
    with pytest.raises(OSError):
        _store(prepared)
    assert _prepare(_chat(4)) == prepared


def test_the_same_answer_handed_over_twice_is_saved_once(poppy_dir: Path) -> None:
    prepared = _prepare(_chat(4))
    assert _store(prepared) == 1
    assert _store(prepared, reply=json.dumps([{"type": "fact", "content": "Something else entirely."}])) == 0


def test_secrets_in_the_answer_are_masked(poppy_dir: Path) -> None:
    key = "ghp_" + "a1B2" * 9
    _store(_prepare(_chat(4)), reply=json.dumps([{"type": "fact", "content": f"The deploy token is {key}"}]))
    assert key not in _memories(poppy_dir)[0].content


# --- Consent --------------------------------------------------------------


@pytest.mark.parametrize(
    ("consent", "answer", "status"),
    [
        ("pending", "granted", CaptureStatus.ACTIVE),
        ("granted", "granted", CaptureStatus.ACTIVE),
        # A yes to the coding tools named other receivers, so it says nothing about Hermes.
        ("granted", "pending", CaptureStatus.INERT_PENDING),
        ("granted", "denied", CaptureStatus.DISABLED_OPT_OUT),
        ("denied", "granted", CaptureStatus.DISABLED_OPT_OUT),
    ],
)
def test_hermes_has_its_own_consent(poppy_dir: Path, consent: str, answer: str, status: CaptureStatus) -> None:
    cfg = PoppyConfig(poppy_dir=poppy_dir, consent=consent, hermes_consent=answer)
    assert evaluate(cfg, app=HERMES, host_cli=True, backend_broken=False) is status


def test_a_yes_for_hermes_does_not_turn_on_other_apps(poppy_dir: Path) -> None:
    assert evaluate(load_config(poppy_dir), app="codex", host_cli=True) is CaptureStatus.INERT_PENDING


def test_nothing_is_read_without_consent_or_in_a_disabled_project(poppy_dir: Path) -> None:
    update_config(poppy_dir, lambda cfg: cfg.disable_project("secret"))
    assert _prepare(_chat(4), project="secret", folders=["/tmp"]) == {}
    _allow(poppy_dir, "pending")
    assert _prepare(_chat(4)) == {}


@pytest.mark.parametrize("position", [0, 1])
def test_a_chat_held_in_a_disabled_project_is_not_read(poppy_dir: Path, tmp_path: Path, position: int) -> None:
    secret, other = tmp_path / "secret", tmp_path / "other"
    for folder in (secret / "src", other):
        folder.mkdir(parents=True)
    (secret / "pyproject.toml").touch()
    folders = [str(other), str(other)]
    # Saved under the profile's own project, so only the folder tells.
    prepared = _prepare(_chat(4), project="web", folders=folders)
    update_config(poppy_dir, lambda cfg: cfg.disable_project("secret"))
    assert _prepare(_chat(4), project="web", folders=folders) == prepared

    folders[position] = str(secret / "src")
    assert _prepare(_chat(4), project="web", folders=folders) == {}
    assert _store(prepared, project="web", folders=folders) == 0
    assert _memories(poppy_dir) == []


@pytest.mark.parametrize("folders", [[], ["", ""], ["", "/other"], ["/other", ""]])
def test_an_unknown_folder_is_not_read_while_a_project_is_disabled(poppy_dir: Path, folders: list[str]) -> None:
    assert _prepare(_chat(4), folders=folders) != {}
    update_config(poppy_dir, lambda cfg: cfg.disable_project("secret"))
    assert _prepare(_chat(4), folders=folders) == {}


def test_a_worktree_switched_off_by_its_folder_name_is_not_read(poppy_dir: Path, monkeypatch) -> None:
    worktree = ProjectName("web")
    worktree.worktree_folder = "web-secret"
    monkeypatch.setattr(hermes, "project_from_cwd", lambda folder: worktree)
    update_config(poppy_dir, lambda cfg: cfg.disable_project("web-secret"))
    # The profile saves under the main checkout, whose name equals the worktree's project.
    assert _prepare(_chat(4), project="web", folders=["/w", "/w"]) == {}


def test_consent_taken_back_while_the_model_answers_saves_nothing(poppy_dir: Path) -> None:
    prepared = _prepare(_chat(4))
    _allow(poppy_dir, "denied")
    assert _store(prepared) == 0
    assert _memories(poppy_dir) == []


def test_an_unknown_stored_answer_counts_as_no_answer(poppy_dir: Path) -> None:
    config = poppy_dir / "config.json"
    config.write_text(json.dumps({"hermes_consent": "maybe"}))
    assert load_config(poppy_dir).hermes_consent == "pending"


def test_off_text_names_hermes_and_not_an_earlier_claude_fallback(monkeypatch) -> None:
    monkeypatch.setattr("poppy.capture.backend.shutil.which", lambda name: f"/bin/{name}")
    text = saving_off_text(HERMES)
    assert "Hermes Agent" in text
    assert "poppy autocapture model" in text
    assert "Claude" not in text


# --- The commands the plugin runs -----------------------------------------


def test_prepare_command_prints_the_prompt_as_json(poppy_dir: Path) -> None:
    chat = json.dumps({"session_id": "s1", "messages": _chat(4)})
    result = CliRunner().invoke(cli, ["hook", "hermes-prepare"], input=chat)
    assert result.exit_code == 0, result.output
    assert set(json.loads(result.stdout)) == {"prompt", "marker"}

    result = CliRunner().invoke(cli, ["hook", "hermes-prepare"], input="")
    assert json.loads(result.stdout) == {}


def test_store_command_saves_in_a_detached_worker(poppy_dir: Path, monkeypatch) -> None:
    spawned = []
    monkeypatch.setattr("poppy.cli.hooks._spawn_detached_worker", lambda *args: spawned.append(args))
    payload = {"session_id": "s1", "reply": ANSWER, **_prepare(_chat(4))}
    assert CliRunner().invoke(cli, ["hook", "hermes-store"], input=json.dumps(payload)).exit_code == 0
    assert spawned == [("_hermes-store-worker", payload, "hermes-worker.log")]
    assert _memories(poppy_dir) == []

    monkeypatch.setattr("poppy.sync.auto.trigger", lambda path: None)
    result = CliRunner().invoke(cli, ["hook", "_hermes-store-worker"], input=json.dumps(payload))
    assert result.exit_code == 0, result.output
    assert len(_memories(poppy_dir)) == 1
    assert _state.load(poppy_dir)["s1"] == {"hermes_marker": payload["marker"]}
