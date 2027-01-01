"""What the extraction model is sent: chat text with the secrets masked, on every capture path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from poppy import consolidation
from poppy.capture import hermes
from poppy.capture.redaction import MASK, redact_secrets
from poppy.capture.watermark import set_watermark
from poppy.config import update_config
from poppy.engine.seed import SeedEngine

PEM_BODY = "MIIEowIBAAKCAQEA" + "q7Zx" * 600  # longer than one turn may be in a prompt
SECRETS = {
    "aws": ("AKIAIOSFODNN7EXAMPLE", "the deploy key is {}"),
    "api": ("sk-abcDEF0123456789abcDEF0123", "call it with {}"),
    "pem": (PEM_BODY, "-----BEGIN RSA PRIVATE KEY-----\nmoreBase64LinesHere\n{}\n-----END RSA PRIVATE KEY-----"),
    "url": ("hunter2hunter2", "staging is postgres://admin:{}@db.internal/app"),
    "bearer": ("abcDEF012345_678-ghiJKL", "send Authorization: Bearer {}"),
    "custom": ("bespoke-value", "our own one is {}"),
}
SECRET_TEXTS = [template.format(value) for value, template in SECRETS.values()]
PLAIN_TEXTS = [f"turn {n} settles a durable choice about module {n} with {{braces}}" for n in range(6)]


@pytest.fixture
def prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chosen_model: None) -> list[str]:
    """Every prompt handed to the model, with capture on and a fast local store."""
    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    monkeypatch.setenv("POPPY_CONSOLIDATE", "1")
    update_config(tmp_path, lambda cfg: setattr(cfg, "redaction_literals", ["bespoke-value"]))
    update_config(tmp_path, lambda cfg: setattr(cfg, "hermes_consent", "granted"))
    engine = SeedEngine(db_path=tmp_path / "memories.db")
    monkeypatch.setattr("poppy.consolidation.get_engine", lambda *_a, **_k: engine)
    seen: list[str] = []
    monkeypatch.setattr("poppy.consolidation.call_llm", lambda prompt, **_k: seen.append(prompt) or [])
    return seen


def _rows(host: str, texts: list[str]) -> list[dict]:
    roles = ["assistant" if n % 2 else "user" for n in range(len(texts))]
    if host == "codex":
        return [{"type": "session_meta", "payload": {}}] + [
            {
                "type": "response_item",
                "payload": {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]},
            }
            for role, text in zip(roles, texts, strict=True)
        ]
    if host == "cursor":
        return [
            {"role": role, "message": {"content": [{"type": "text", "text": text}]}}
            for role, text in zip(roles, texts, strict=True)
        ]
    return [{"type": role, "message": {"role": role, "content": text}} for role, text in zip(roles, texts, strict=True)]


def _run(path: str, texts: list[str], tmp_path: Path, prompts: list[str]) -> str:
    """Send ``texts`` through one capture path and return the prompt it produced."""
    event, _, host = path.partition(":")
    if event == "hermes":
        messages = [{"role": "assistant" if n % 2 else "user", "text": text} for n, text in enumerate(texts)]
        return hermes.prepare({"session_id": "s1", "messages": messages})["prompt"]
    payload = {"session_id": "s1", "cwd": str(tmp_path / "proj")}
    if event == "compact":
        consolidation.consolidate_compact_event({**payload, "compact_summary": "\n".join(texts)})
    else:
        transcript = tmp_path / "transcript.jsonl"
        transcript.write_text("\n".join(json.dumps(row) for row in _rows(host, texts)))
        payload["transcript_path"] = str(transcript)
        if event == "periodic":
            consolidation.consolidate_capture_event(payload)
        else:
            consolidation.consolidate_stop_event({**payload, "hook_event_name": "SessionEnd"})
    [prompt] = prompts
    return prompt


TRANSCRIPT_PATHS = [f"{event}:{host}" for event in ("periodic", "end") for host in ("claude-code", "codex", "cursor")]
PATHS = [*TRANSCRIPT_PATHS, "compact", "hermes"]


@pytest.mark.parametrize("path", PATHS)
def test_no_secret_is_in_the_prompt(path: str, tmp_path: Path, prompts: list[str]) -> None:
    prompt = _run(path, [*SECRET_TEXTS, *PLAIN_TEXTS], tmp_path, prompts)

    assert prompt.count(MASK) == len(SECRETS)
    assert [name for name, (value, _) in SECRETS.items() if value[:16] in prompt] == []
    assert "staging is postgres://admin:" in prompt  # the text around a secret stays


@pytest.mark.parametrize("path", PATHS)
def test_a_secret_where_the_text_is_cut_is_masked(path: str, tmp_path: Path, prompts: list[str]) -> None:
    """The cut falls inside the password, so what is left of the URL no longer looks like one."""
    limit = 12_000 if path == "compact" else 1_500
    start = "postgres://admin:hunter2"
    long_text = "x" * (limit - len(start) - 1) + " " + start + "hunter2@db.internal/app"
    texts = [long_text] if path == "compact" else [long_text, *PLAIN_TEXTS]

    assert "hunter2" not in _run(path, texts, tmp_path, prompts)


@pytest.mark.parametrize("repeat", [20, 600], ids=["short", "longer than a turn may be"])
@pytest.mark.parametrize("path", [*TRANSCRIPT_PATHS, "hermes"])
def test_a_private_key_split_over_two_turns_is_masked(
    path: str, repeat: int, tmp_path: Path, prompts: list[str]
) -> None:
    first = "here it is\n-----BEGIN PRIVATE KEY-----\nmoreBase64LinesHere\n" + "Ab3d" * repeat
    second = "Zy9x" * repeat + "\n-----END PRIVATE KEY-----\nkeep it safe"

    prompt = _run(path, [first, second, *PLAIN_TEXTS], tmp_path, prompts)

    assert "Ab3dAb3d" not in prompt
    assert "Zy9xZy9x" not in prompt
    assert "here it is" in prompt
    assert "keep it safe" in prompt


def test_the_second_half_of_a_key_is_masked_when_the_first_was_read_before(tmp_path: Path, prompts: list[str]) -> None:
    set_watermark(tmp_path, "s1", 1)
    first = "-----BEGIN PRIVATE KEY-----\nmoreBase64LinesHere\n" + "Ab3d" * 20
    second = "Zy9x" * 20 + "\n-----END PRIVATE KEY-----"

    prompt = _run("end:claude-code", [first, second, *PLAIN_TEXTS], tmp_path, prompts)

    assert MASK in prompt
    assert "Zy9xZy9x" not in prompt


@pytest.mark.parametrize(
    "text",
    [
        "Never commit a file with -----BEGIN PRIVATE KEY----- in it.",
        "The parser stops at -----END PRIVATE KEY----- and ignores the rest.",
    ],
)
def test_a_key_marker_in_prose_is_left_alone(text: str) -> None:
    assert redact_secrets(text) == text


def test_memories_the_hermes_bot_saved_are_masked_before_they_are_shortened(tmp_path: Path, prompts: list[str]) -> None:
    start = "postgres://admin:hunter2"
    saved = ["x" * (hermes.MAX_SAVED_CHARS - len(start) - 1) + " " + start + "hunter2@db.internal/app"]
    messages = [{"role": "assistant" if n % 2 else "user", "text": text} for n, text in enumerate(PLAIN_TEXTS)]

    prompt = hermes.prepare({"session_id": "s1", "messages": messages, "saved": saved})["prompt"]

    assert "Already stored during this session" in prompt
    assert "hunter2" not in prompt


@pytest.mark.parametrize("path", PATHS)
def test_a_chat_without_secrets_is_sent_unchanged(path: str, tmp_path: Path, prompts: list[str]) -> None:
    prompt = _run(path, PLAIN_TEXTS, tmp_path, prompts)

    if path == "compact":
        template, text = consolidation.COMPACT_CONSOLIDATION_PROMPT, "\n".join(PLAIN_TEXTS)
    else:
        template = consolidation.CONSOLIDATION_PROMPT
        text = "\n\n".join(f"{'ASSISTANT' if n % 2 else 'USER'}: {turn}" for n, turn in enumerate(PLAIN_TEXTS))
    assert prompt == template.format(max_items=5, text=text)


def test_a_custom_entry_does_not_change_the_instructions(tmp_path: Path, prompts: list[str]) -> None:
    update_config(tmp_path, lambda cfg: setattr(cfg, "redaction_literals", ["JSON array"]))

    prompt = _run("end:claude-code", [*PLAIN_TEXTS, "the JSON array is private"], tmp_path, prompts)

    assert "Output strict JSON: an array" in prompt
    assert "Respond with ONLY the JSON array" in prompt
    assert f"the {MASK} is private" in prompt


def test_changing_redaction_does_not_send_a_read_hermes_chat_again(tmp_path: Path, prompts: list[str]) -> None:
    messages = [{"role": "assistant" if n % 2 else "user", "text": text} for n, text in enumerate(PLAIN_TEXTS)]
    prepared = hermes.prepare({"session_id": "s1", "messages": messages})
    hermes._set_marker(tmp_path, "s1", prepared["marker"])
    update_config(tmp_path, lambda cfg: setattr(cfg, "redaction_literals", ["module"]))

    assert hermes.prepare({"session_id": "s1", "messages": messages}) == {}
