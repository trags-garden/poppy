"""ConsolidationPolicy — the consent and default-on precedence rule.

Auto-capture is **enabled by default but inert until a one-time consent is
recorded.** This module owns the single source of truth for "is capture on right
now, and if not, why" so the SessionEnd/PostCompact backstops, the mid-session
loop, `poppy doctor`, and the SessionStart notice all agree.

Consent and default-on precedence:

    explicit env ON          -> FORCED_ENV    (operator override; implies consent)
    explicit env ON + every extraction failing -> WARN_BACKEND_BROKEN (still forced on, but broken)
    explicit env ON + nowhere the chat may go -> NEEDS_MODEL (consent is implied, a receiver is not)
    explicit env OFF         -> DISABLED_ENV
    project on the deny-list -> DISABLED_PROJECT (per-project off switch)
    consent not yet given    -> INERT_PENDING  (prompt/notice shown; nothing captured)
    explicit opt-out         -> DISABLED_OPT_OUT (persisted; survives a default change)
    consent + nowhere the chat may go -> NEEDS_MODEL (nothing is sent until the user chooses)
    consent + every extraction failing -> WARN_BACKEND_BROKEN (still enabled, but broken)
    consent + own tool or chosen model -> ACTIVE (default-on)

Where a chat may go is decided by ``capture.backend``: the own tool of the app it
was held in, or a model the user chose in Poppy. Consent to capture never stands
in for that choice, whether it was recorded or implied by the env override.

The per-project deny-list is a scoping control layered on top of the
global consent, not per-project consent: consent stays one-time and global. It
sits just below the ``POPPY_CONSOLIDATE`` env escape hatch — the env override is
the documented operator control and stays the top precedence — and above the
consent branches, so a sensitive repo stays out of capture regardless of consent
state. An allowlist mode was explicitly rejected.

Hermes Agent has its own yes or no (``hermes_consent``), because the question the
other apps ask names their tools and not the model Hermes uses, which can cost
money per chat. Opting out globally turns Hermes off as well.

Consent is tri-state and lives in config (``consent``). Legacy installs are
migrated on load (``config.load_config``): an explicit ``consolidate-enabled
true`` is grandfathered as granted, an explicit ``false`` becomes an opt-out, and
unset becomes pending. Both consent and opt-out persist permanently, so a later
default change can never silently re-enable capture someone turned off.
"""

from __future__ import annotations

import os
from enum import Enum

from poppy.capture.backend import ANY_APP, APPS, HERMES, chosen_model, own_tool, saving_off_text
from poppy.capture.health import backend_failing
from poppy.config import PoppyConfig

_ENV_VAR = "POPPY_CONSOLIDATE"
_ENV_ON = {"1", "true", "yes", "on"}
_ENV_OFF = {"0", "false", "no", "off"}


class Consent(str, Enum):
    # Consent evidence record (GDPR Art 7(1)); never rename with CLI surface changes.
    PENDING = "pending"
    GRANTED = "granted"
    DENIED = "denied"


class CaptureStatus(str, Enum):
    ACTIVE = "active"
    FORCED_ENV = "forced_env"
    INERT_PENDING = "inert_pending"
    DISABLED_OPT_OUT = "disabled_opt_out"
    DISABLED_ENV = "disabled_env"
    DISABLED_PROJECT = "disabled_project"
    NEEDS_MODEL = "needs_model"
    WARN_BACKEND_BROKEN = "warn_backend_broken"


# Statuses under which capture actually runs. WARN_BACKEND_BROKEN is in the set on
# purpose: the tool or model is failing, not switched off, so capture must keep
# firing — that is what lets a re-login clear the failure record by itself.
ENABLED_STATUSES = frozenset({CaptureStatus.ACTIVE, CaptureStatus.FORCED_ENV, CaptureStatus.WARN_BACKEND_BROKEN})


def _env_override() -> str | None:
    """'on' / 'off' / None from the POPPY_CONSOLIDATE escape hatch."""
    raw = os.environ.get(_ENV_VAR, "").strip().lower()
    if raw in _ENV_ON:
        return "on"
    if raw in _ENV_OFF:
        return "off"
    return None


def host_cli_available() -> bool:
    """True if the own tool of at least one supported app is on PATH."""
    return any(own_tool(app) for app in APPS)


def effective_consent(cfg: PoppyConfig) -> Consent:
    """Resolve consent, honouring the legacy ``consolidate_enabled`` bool.

    An explicit opt-out always wins. A directly-set legacy ``consolidate_enabled
    true`` (config not yet migrated) is treated as granted so grandfathered users
    are never re-prompted.
    """
    if cfg.consent == Consent.DENIED.value:
        return Consent.DENIED
    if cfg.consent == Consent.GRANTED.value:
        return Consent.GRANTED
    # pending (or unrecognised): grandfather a legacy explicit-true.
    if cfg.consolidate_enabled:
        return Consent.GRANTED
    return Consent.PENDING


def hermes_consent(cfg: PoppyConfig) -> Consent:
    """Consent for Hermes Agent chats: its own answer, unless capture was refused everywhere."""
    if effective_consent(cfg) is Consent.DENIED:
        return Consent.DENIED
    return Consent(cfg.hermes_consent)


def evaluate(
    cfg: PoppyConfig,
    *,
    project: str | None = None,
    app: str | None = ANY_APP,
    host_cli: bool | None = None,
    model: bool | None = None,
    backend_broken: bool | None = None,
) -> CaptureStatus:
    """Resolve capture status from the consent and default-on precedence rule.

    ``project`` is the current project name (from ``project_from_cwd``); when it is
    on the per-project deny-list, capture is off for this repo regardless of
    consent. ``app`` is the app the chat came from: only its own tool counts, so
    another app's tool on PATH does not make capture available for it. ``None``
    is a chat that could not be identified, which only a chosen model can serve.
    The default asks whether capture could work for any app, for callers that are
    not about one chat. ``host_cli`` / ``model`` / ``backend_broken`` override
    backend detection for tests; ``None`` means auto-detect.

    A tool on PATH is presence, not health: when the recorded backend health
    says every recent extraction failed, the status is
    ``WARN_BACKEND_BROKEN`` instead of ``ACTIVE`` so the banner and doctor stop
    reporting a dead backend as healthy. That check runs under the forced-on
    override too: ``POPPY_CONSOLIDATE=1`` can force capture to run, but it cannot
    make a logged-out CLI extract anything, and reporting OK there would be the
    original bug behind an env var.
    """
    env = _env_override()
    if env == "on":
        # WARN_BACKEND_BROKEN is an enabled status, so capture still runs exactly
        # as the override asks — the operator just also gets told it is failing.
        return _backend_status(cfg, app, host_cli, model, backend_broken, working=CaptureStatus.FORCED_ENV)
    if env == "off":
        return CaptureStatus.DISABLED_ENV

    # Per-project off switch: a scoping control above the consent
    # branches but below the env escape hatch.
    if cfg.is_project_disabled(project):
        return CaptureStatus.DISABLED_PROJECT

    consent = hermes_consent(cfg) if app == HERMES else effective_consent(cfg)
    if consent is Consent.PENDING:
        return CaptureStatus.INERT_PENDING
    if consent is Consent.DENIED:
        return CaptureStatus.DISABLED_OPT_OUT

    return _backend_status(cfg, app, host_cli, model, backend_broken, working=CaptureStatus.ACTIVE)


def _backend_status(
    cfg: PoppyConfig,
    app: str | None,
    host_cli: bool | None,
    model: bool | None,
    backend_broken: bool | None,
    *,
    working: CaptureStatus,
) -> CaptureStatus:
    """``working``, unless the chat has nowhere it may go or every extraction fails."""
    if host_cli is None:
        host_cli = host_cli_available() if app == ANY_APP else own_tool(app) is not None
    if not host_cli:
        # Checked second: it can mean a keychain read for the key.
        if model is None:
            model = chosen_model(cfg) is not None
        if not model:
            return CaptureStatus.NEEDS_MODEL
    if backend_broken is None:
        backend_broken = backend_failing()
    return CaptureStatus.WARN_BACKEND_BROKEN if backend_broken else working


def is_capture_enabled(
    cfg: PoppyConfig,
    *,
    project: str | None = None,
    app: str | None = ANY_APP,
    host_cli: bool | None = None,
    model: bool | None = None,
    backend_broken: bool | None = None,
) -> bool:
    """Whether auto-capture should run right now (for ``project`` and ``app``, if given)."""
    status = evaluate(cfg, project=project, app=app, host_cli=host_cli, model=model, backend_broken=backend_broken)
    return status in ENABLED_STATUSES


_STATUS_MESSAGES = {
    CaptureStatus.ACTIVE: (
        "Auto-capture is active, through the AI tool each chat was held with or the model you chose."
    ),
    CaptureStatus.FORCED_ENV: f"Auto-capture forced on by {_ENV_VAR}.",
    CaptureStatus.INERT_PENDING: (
        "Auto-capture is pending your consent; nothing is captured yet. "
        "Run `poppy autocapture on --global` to turn it on."
    ),
    CaptureStatus.DISABLED_OPT_OUT: (
        "Auto-capture is off (you opted out). Run `poppy autocapture on --global` to re-enable."
    ),
    CaptureStatus.DISABLED_ENV: f"Auto-capture disabled by {_ENV_VAR}.",
    CaptureStatus.DISABLED_PROJECT: (
        "Auto-capture is off for this project. Run `poppy autocapture on` here to re-enable it."
    ),
    CaptureStatus.WARN_BACKEND_BROKEN: (
        "Auto-capture is INACTIVE: the tool or model that reads your chats fails every time, so "
        "nothing is being captured. Check that the tool runs and is logged in, or that the model "
        "you chose has the right address and key."
    ),
}


_HERMES_STATUS_MESSAGES = {
    CaptureStatus.ACTIVE: "Chats are saved when they end, read by the model Hermes uses.",
    CaptureStatus.INERT_PENDING: ("Chats are not saved until you allow it. Run `poppy setup hermes-agent` to answer."),
    CaptureStatus.DISABLED_OPT_OUT: "Chats are not saved (you said no).",
}


def status_message(status: CaptureStatus, *, cfg: PoppyConfig | None = None, app: str | None = ANY_APP) -> str:
    """The status in one line. ``cfg`` lets it name what is missing from a started model choice."""
    if status is CaptureStatus.NEEDS_MODEL:
        return saving_off_text(app, cfg)
    if app == HERMES and status in _HERMES_STATUS_MESSAGES:
        return _HERMES_STATUS_MESSAGES[status]
    return _STATUS_MESSAGES.get(status, str(status.value))
