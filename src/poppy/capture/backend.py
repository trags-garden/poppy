"""Where conversation text may go: the one place that decides it.

Poppy sends parts of a chat to an AI model to find what is worth remembering.
Only two receivers are ever allowed:

1. **The app's own tool.** The command line tool of the app the chat was held
   in, on the login the person already uses there (``APPS``). Hermes Agent has
   no such tool: there the Poppy plugin asks the model Hermes itself uses, from
   inside Hermes (``capture.hermes``).
2. **A model the person chose in Poppy**, by setting both a model and an address
   (``chosen_model``). It is used when the app's own tool is missing or fails.

Nothing else counts. Another AI tool that happens to be installed is a different
company reading the chat, so its presence never makes it a receiver, and neither
does an ``OPENAI_*`` variable that was set for another program. When neither
receiver is available nothing is sent, and ``saving_off_text`` says so.

Supporting another app is one more entry in ``APPS``.
"""

from __future__ import annotations

import ipaddress
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from poppy.capture.transcript import detect_transcript_host
from poppy.config import (
    CONSOLIDATE_KEY,
    PoppyConfig,
    model_address_host,
    model_address_origin,
    resolve_stored_key,
    resolved_consolidate_settings,
)


@dataclass(frozen=True)
class AppTool:
    """An app Poppy can save from, and the tool that reads its chats."""

    label: str
    cli: str
    # Part of the path the app keeps its transcripts under. Only consulted when
    # the records inside the file do not say which app wrote them.
    transcript_dir: str


APPS: dict[str, AppTool] = {
    "claude-code": AppTool("Claude Code", "claude", "/.claude/projects/"),
    "codex": AppTool("Codex", "codex", "/.codex/"),
    "cursor": AppTool("Cursor", "cursor-agent", "/.cursor/"),
    "gemini": AppTool("Gemini", "gemini", "/.gemini/"),
}

# Hermes Agent. Not in APPS, because Poppy cannot run its model from the outside.
HERMES = "hermes-agent"

# "Is there any app this could work for?", asked by status and doctor, which are
# not about one chat. Distinct from None, which is a chat from an unknown app.
ANY_APP = "any-app"

OPENAI_ORIGIN = "https://api.openai.com:443"

CHOOSE_COMMAND = "poppy autocapture model"


# --- Which app a chat came from -------------------------------------------


def app_from_transcript(path: str | Path | None) -> str | None:
    """The app that wrote a transcript, or None when nothing identifies it.

    The records decide. The path is only a fallback for a file that is empty,
    missing or not recognised, since one app's transcript can sit in a folder
    that another app's path marker matches.
    """
    if not path:
        return None
    try:
        host = detect_transcript_host(Path(path))
    except (OSError, ValueError, TypeError):  # unreadable, not text, or not a path at all
        host = None
    if host:
        return host
    return next((app for app, tool in APPS.items() if tool.transcript_dir in str(path)), None)


def app_from_payload(payload: dict) -> str | None:
    """The app that fired a hook: named by the payload itself, else its transcript."""
    if payload.get("_poppy_host") == "cursor" or "cursor_version" in payload:
        return "cursor"
    return app_from_transcript(payload.get("transcript_path"))


# --- Receiver 1: the app's own tool ---------------------------------------


def own_tool(app: str | None) -> str | None:
    """The command line tool of ``app`` if it is on PATH, else None."""
    tool = APPS.get(app) if app else None
    return tool.cli if tool is not None and shutil.which(tool.cli) else None


# --- Receiver 2: the model the person chose -------------------------------


@dataclass(frozen=True)
class ChosenModel:
    """A model the person picked in Poppy, complete enough to be called."""

    model: str
    base_url: str
    host: str
    # Whether the address is on this machine. It says nothing about where the
    # model runs: see ``ollama_cloud``.
    is_local: bool
    api_key: str | None = field(default=None, repr=False)

    @property
    def receiver(self) -> str:
        """The address as shown to the person: host, plus the port when one is given."""
        return urlsplit(self.base_url).netloc

    @property
    def ollama_cloud(self) -> bool:
        """Whether a local address passes the text on to Ollama's cloud.

        Ollama serves its cloud models through the same local address as the
        ones on disk, and marks them only in the model name.
        """
        return self.is_local and self.model.endswith((":cloud", "-cloud"))


def is_loopback(host: str) -> bool:
    """Whether a hostname names this machine, judged on the literal form alone.

    A fully qualified name may carry a trailing root dot, and the unspecified
    addresses reach this machine too. Deliberately no DNS: a lookup here would
    be a network call on the path that decides whether the network is trusted.
    """
    host = host.lower().removesuffix(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:  # a name, including one that merely starts with "127."
        return False
    return address.is_loopback or address.is_unspecified


def _key_for(base_url: str, cfg: PoppyConfig) -> str | None:
    origin = model_address_origin(base_url)
    key = os.environ.get(CONSOLIDATE_KEY.env)
    if not key and cfg.consolidate_key_origin == origin:
        key = resolve_stored_key(CONSOLIDATE_KEY, cfg)
    if not key and origin == OPENAI_ORIGIN:
        # Set for OpenAI, so it may go to OpenAI and nowhere else.
        key = os.environ.get("OPENAI_API_KEY")
    return key or None


def resolve_choice(model: str | None, base_url: str | None, cfg: PoppyConfig) -> tuple[ChosenModel | None, str | None]:
    """The usable model behind these settings, or what is missing from them.

    ``(None, None)`` means nothing was chosen at all. The key is only looked up
    once a model and a valid address are there, so nobody without a model gets
    a keychain read.
    """
    model, base_url = (model or "").strip(), (base_url or "").strip()
    if not model and not base_url:
        return None, None
    if not base_url:
        return None, f"the model {model} has no address"
    host = model_address_host(base_url)
    if host is None:
        return None, "the address is not a valid http or https address"
    if not model:
        return None, f"no model is set for {host}"
    local = is_loopback(host)
    # A local server may want a key as well, so a stored one is still sent to it.
    api_key = _key_for(base_url, cfg)
    if not api_key and not local:
        if cfg.consolidate_key_origin == model_address_origin(base_url):
            return None, f"the saved key for {host} cannot be read from the keychain in this session"
        return None, f"{host} needs a key"
    return ChosenModel(model=model, base_url=base_url, host=host, is_local=local, api_key=api_key), None


def _current_choice(cfg: PoppyConfig) -> tuple[ChosenModel | None, str | None]:
    settings = resolved_consolidate_settings(cfg)
    return resolve_choice(settings.model, settings.base_url, cfg)


def chosen_model(cfg: PoppyConfig) -> ChosenModel | None:
    """The model the person chose in Poppy, or None until the choice is complete."""
    return _current_choice(cfg)[0]


def choice_problem(cfg: PoppyConfig) -> str | None:
    """What is missing from a choice that was started, or None when there is nothing to fix."""
    return _current_choice(cfg)[1]


# --- Telling the person ---------------------------------------------------


def saving_off_text(app: str | None, cfg: PoppyConfig | None = None) -> str:
    """Why nothing is saved for ``app``, and the two ways to change that."""
    tool = APPS.get(app) if app else None
    choose = f"run `{CHOOSE_COMMAND}` to choose a model"
    if tool is not None:
        text = (
            f"Saving from {tool.label} is off: Poppy could not find its command line tool (`{tool.cli}`). "
            f"Nothing from these chats is sent or saved. To turn saving on, install `{tool.cli}` or {choose}."
        )
    elif app == ANY_APP:
        tools = ", ".join(f"`{entry.cli}`" for entry in APPS.values())
        text = (
            f"Saving is off: Poppy could not find any of the tools it can use ({tools}). "
            "Nothing from your chats is sent or saved. "
            f"To turn saving on, install the tool of the app you use or {choose}."
        )
    elif app == HERMES:
        text = (
            "Hermes Agent's model gave Poppy no answer it could use, and only Hermes can ask that model. "
            f"To give Poppy a second one for such cases, {choose}."
        )
    else:
        text = (
            "Saving is off for this chat: Poppy could not tell which app it came from. "
            f"Nothing from it is sent or saved. To save chats like this one, {choose}."
        )
    problem = choice_problem(cfg) if cfg is not None else None
    if problem:
        text += f" Your model choice is not finished: {problem}."
    if app not in ("claude-code", HERMES, ANY_APP) and own_tool("claude-code"):
        text += " Earlier versions of Poppy sent these chats to Claude Code."
    return text
