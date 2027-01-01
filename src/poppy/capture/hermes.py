"""Saving from Hermes Agent, read by the model Hermes itself uses.

Hermes has no command line tool that answers one prompt without starting a whole
agent, so Poppy cannot call its model. The Poppy plugin inside Hermes can. A chat
that ends therefore takes two commands with the model call between them:

1. ``prepare``: the plugin hands over the chat; Poppy checks consent, picks the
   turns it has not read yet and returns the prompt.
2. The plugin sends that prompt through Hermes, on the person's own Hermes model.
3. ``store``: the plugin hands back the answer; Poppy redacts, checks for
   duplicates and saves, like any other capture.

When Hermes gives no usable answer, only the model the person chose in Poppy may
read the chat instead (see ``capture.backend``).

Hermes ends a "session" more than once: when a long chat is compacted and when an
idle one is unloaded, each time with every message so far. Compaction also drops
old messages, so a turn count would point at the wrong turn afterwards. The marker
for what was already read is a digest of the last turns read instead.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path

from poppy import consolidation
from poppy.capture import _state
from poppy.capture.backend import HERMES
from poppy.capture.lock import SESSION_END_POLL_S, SESSION_END_RETRY_S, single_flight
from poppy.capture.orchestrator import CaptureOrchestrator, CapturePlan
from poppy.capture.policy import is_capture_enabled
from poppy.capture.redaction import redactor
from poppy.capture.transcript import DEFAULT_PER_MESSAGE_CHARS, MIN_TURN_CHARS, Turn, clip_turn
from poppy.config import PoppyConfig, load_config, resolved_consolidate_settings
from poppy.project import project_from_cwd
from poppy.runtime import get_engine, get_poppy_dir
from poppy.sources import source_from_capture_host

# The most of one chat that is sent. A chat with more unread text than this is read
# from the end, where its conclusions are.
MAX_TRANSCRIPT_CHARS = 32_000

# The most of one memory the bot saved itself that is listed in the prompt.
MAX_SAVED_CHARS = 500

# How Hermes starts the message that replaces the turns it compacted. Those turns
# were read before they were dropped.
_COMPACTION_PREFIXES = ("[CONTEXT COMPACTION", "[CONTEXT SUMMARY]:")

_MARKER_KEY = "hermes_marker"


def prepare(payload: dict) -> dict:
    """The prompt for the unread part of a chat, or {} when there is nothing to send."""
    session_id = payload.get("session_id")
    cfg = load_config(get_poppy_dir())
    if not session_id or not _may_capture(cfg, payload, hermes_answers=True):
        return {}

    turns = _read_turns(payload.get("messages"))
    state = _state.load(get_poppy_dir())
    # Compaction can move a chat to a new session id, so its marker may sit under the old one.
    markers = {state.get(key, {}).get(_MARKER_KEY) for key in (session_id, payload.get("parent_session_id")) if key}
    unread = _unread(turns, markers - {None})
    # A chat this short was never worth a request, but what follows a part that was read
    # is its end, and may not come back.
    minimum = 1 if len(unread) < len(turns) else consolidation.MIN_BACKSTOP_TURNS
    if len(unread) < minimum or not any(turn["role"] == "user" for turn in unread):
        return {}

    # Redacted apart from the turns above, so that the marker of a turn stays the same
    # when the redaction settings change.
    redact = redactor(cfg)
    sendable = _read_turns(payload.get("messages"), redact)[len(turns) - len(unread) :]
    transcript = consolidation.format_transcript(_newest(sendable), char_budget=MAX_TRANSCRIPT_CHARS)
    saved = payload.get("saved")
    if saved:
        # The bot saves memories during the chat too. Without a chosen model nothing
        # else would notice the same memory in other words.
        # Redacted before it is shortened, like the turns.
        texts = (" ".join(redact(str(text)).split()) for text in saved)
        listed = "\n".join(f"- {clip_turn(text, MAX_SAVED_CHARS)}" for text in texts)
        transcript = f"Already stored during this session, skip these:\n{listed}\n\n{transcript}"
    prompt = consolidation.extraction_prompt(
        consolidation.CONSOLIDATION_PROMPT,
        transcript,
        max_items=resolved_consolidate_settings(cfg).max_items,
        redact=redact,
    )
    return {"prompt": prompt, "marker": _marker(turns)}


def store(payload: dict) -> int:
    """Save what Hermes' model found in a prepared chat. Returns the number of memories stored."""
    session_id, prompt, marker = (payload.get(key) for key in ("session_id", "prompt", "marker"))
    if not session_id or not prompt or not marker:
        return 0
    poppy_dir = get_poppy_dir()
    cfg = load_config(poppy_dir)
    project = payload.get("project") or None
    items = _parse(payload.get("reply"))
    # The answer took a while, so consent is checked again before anything is saved or sent.
    if not _may_capture(cfg, payload, hermes_answers=items is not None):
        return 0

    with single_flight(poppy_dir, session_id, retry_s=SESSION_END_RETRY_S, poll_s=SESSION_END_POLL_S) as acquired:
        if not acquired:
            sys.stderr.write("poppy capture: another capture of this Hermes chat is still running; skipping\n")
            return 0
        if _state.load(poppy_dir).get(session_id, {}).get(_MARKER_KEY) == marker:
            return 0  # the same chat was handed over twice and is already saved

        def extract(prompt: str, **kwargs) -> list[dict[str, str]]:
            nonlocal items
            if items is None:
                items = consolidation.call_llm(prompt, **kwargs) or None
            return items or []

        plan = CapturePlan(
            session_id=session_id,
            prompt=prompt,
            source_type=source_from_capture_host(HERMES),
            project=project,
            app=HERMES,
            max_items=resolved_consolidate_settings(cfg).max_items,
        )
        engine = get_engine(poppy_dir, delegate_models_to_daemon=True)
        stored = CaptureOrchestrator(engine=engine, cfg=cfg, poppy_dir=poppy_dir, llm=extract).run(plan).stored
        # Unlike the other apps, "nothing worth keeping" counts as read too. Hermes hands
        # over the same chat again, and asking twice would cost the person tokens twice.
        if items is not None:
            _set_marker(poppy_dir, session_id, marker)
        return stored


def _may_capture(cfg: PoppyConfig, payload: dict, *, hermes_answers: bool) -> bool:
    """Whether this chat may be read, judged by every project it belongs to.

    The project memories are saved under is a setting of the Hermes profile, and the
    chat may have been held in the folder of another project that is switched off.
    """
    folders = payload.get("folders") or []
    if cfg.disabled_projects and not (folders and all(folders)):
        return False  # it could have been held in a project that is switched off
    # A list, not a set: a worktree's project equals the plain name of its main checkout,
    # and a set could keep the one that no longer knows the worktree's own folder name.
    projects = [payload.get("project") or None, *map(project_from_cwd, folders)]
    return all(is_capture_enabled(cfg, project=name, app=HERMES, host_cli=hermes_answers) for name in projects)


def _parse(reply: object) -> list[dict[str, str]] | None:
    """The memories in the model's answer, or None when it is no answer at all."""
    if not isinstance(reply, str):
        return None
    items = consolidation.parse_json_array(reply)
    return items if items or consolidation._find_json_array(reply) == [] else None


def _read_turns(messages: object, redact: Callable[[str], str] | None = None) -> list[Turn]:
    turns: list[Turn] = []
    for message in messages if isinstance(messages, list) else []:
        role, text = message.get("role"), message.get("text")
        if role not in ("user", "assistant") or not isinstance(text, str):
            continue
        text = text.strip()
        if len(text) < MIN_TURN_CHARS or text.startswith(_COMPACTION_PREFIXES):
            continue
        turns.append({"role": role, "text": clip_turn(text, DEFAULT_PER_MESSAGE_CHARS, redact)})
    return turns


def _marker(turns: list[Turn]) -> str:
    # Two turns, because a single "ok" or "thanks" says little about where it was said.
    tail = json.dumps([[turn["role"], turn["text"]] for turn in turns[-2:]])
    return hashlib.sha256(tail.encode("utf-8", errors="replace")).hexdigest()[:16]


def _unread(turns: list[Turn], markers: set[str]) -> list[Turn]:
    """The turns after the last marked one, or all of them when no marker is found."""
    if markers:
        for end in range(len(turns), 0, -1):
            if _marker(turns[:end]) in markers:
                return turns[end:]
    return turns


def _newest(turns: list[Turn]) -> list[Turn]:
    """The last turns that fit in the prompt, oldest first."""
    used, start = 0, len(turns)
    while start and used + len(turns[start - 1]["text"]) + 20 <= MAX_TRANSCRIPT_CHARS:
        start -= 1
        used += len(turns[start]["text"]) + 20  # 20: room for the role label format_transcript adds
    return turns[start:]


def _set_marker(poppy_dir: Path, session_id: str, marker: str) -> None:
    _state.update(poppy_dir, lambda data: data.setdefault(session_id, {}).update({_MARKER_KEY: marker}))
