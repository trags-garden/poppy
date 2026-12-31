"""Tests for ConsolidationPolicy (consent and default-on precedence).

Covers the full precedence matrix: consent-absent inert, env-off beats config,
env-on forces, explicit opt-out persists, on by default through the app's own
tool or a chosen model, off when there is neither, and the legacy-bool
grandfather.
"""

from __future__ import annotations

import pytest

from poppy.capture.backend import ANY_APP
from poppy.capture.policy import (
    CaptureStatus,
    Consent,
    effective_consent,
    evaluate,
    host_cli_available,
    is_capture_enabled,
    status_message,
)
from poppy.config import PoppyConfig


def _cfg(**kw) -> PoppyConfig:
    return PoppyConfig(**kw)


def test_consent_absent_is_inert() -> None:
    assert evaluate(_cfg(), host_cli=True) is CaptureStatus.INERT_PENDING
    assert is_capture_enabled(_cfg(), host_cli=True) is False


def test_env_off_beats_granted_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POPPY_CONSOLIDATE", "off")
    assert evaluate(_cfg(consent="granted"), host_cli=True) is CaptureStatus.DISABLED_ENV
    assert is_capture_enabled(_cfg(consent="granted"), host_cli=True) is False


def test_env_on_forces_even_when_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POPPY_CONSOLIDATE", "1")
    assert evaluate(_cfg(), host_cli=True) is CaptureStatus.FORCED_ENV
    assert evaluate(_cfg(), host_cli=False, model=True) is CaptureStatus.FORCED_ENV
    assert is_capture_enabled(_cfg(), host_cli=True) is True


def test_env_on_does_not_choose_a_receiver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forcing capture on says nothing about who may read the chat."""
    monkeypatch.setenv("POPPY_CONSOLIDATE", "1")
    assert evaluate(_cfg(), host_cli=False, model=False) is CaptureStatus.NEEDS_MODEL
    assert is_capture_enabled(_cfg(), host_cli=False, model=False) is False


def test_opt_out_disabled_even_with_backend() -> None:
    assert evaluate(_cfg(consent="denied"), host_cli=True) is CaptureStatus.DISABLED_OPT_OUT
    assert is_capture_enabled(_cfg(consent="denied"), host_cli=True) is False


def test_granted_host_cli_is_active() -> None:
    assert evaluate(_cfg(consent="granted"), host_cli=True) is CaptureStatus.ACTIVE
    assert is_capture_enabled(_cfg(consent="granted"), host_cli=True) is True


def test_any_supported_tool_counts_when_no_app_is_given(ai_tools) -> None:
    assert host_cli_available() is False
    ai_tools("cursor-agent")
    assert host_cli_available() is True


def test_a_chosen_model_alone_enables_capture_but_not_without_consent() -> None:
    assert evaluate(_cfg(consent="granted"), host_cli=False, model=True) is CaptureStatus.ACTIVE
    assert is_capture_enabled(_cfg(consent="granted"), host_cli=False, model=True) is True
    assert evaluate(_cfg(), host_cli=False, model=True) is CaptureStatus.INERT_PENDING
    assert evaluate(_cfg(consent="denied"), host_cli=False, model=True) is CaptureStatus.DISABLED_OPT_OUT


def test_granted_with_nowhere_to_send_needs_a_model() -> None:
    assert evaluate(_cfg(consent="granted"), host_cli=False, model=False) is CaptureStatus.NEEDS_MODEL
    assert is_capture_enabled(_cfg(consent="granted"), host_cli=False, model=False) is False


@pytest.mark.parametrize("app", ["cursor", "codex", "gemini", "some-other-app", None])
def test_another_apps_tool_does_not_enable_capture(ai_tools, app: str | None) -> None:
    ai_tools("claude")
    cfg = _cfg(consent="granted")
    assert evaluate(cfg, app=app) is CaptureStatus.NEEDS_MODEL
    assert evaluate(cfg, app="claude-code") is CaptureStatus.ACTIVE
    assert evaluate(cfg, app=ANY_APP) is CaptureStatus.ACTIVE
    assert evaluate(cfg) is CaptureStatus.ACTIVE  # status and doctor: works for at least one app


@pytest.mark.usefixtures("chosen_model")
@pytest.mark.parametrize("app", ["codex", None])
def test_a_chosen_model_serves_every_app(app: str | None) -> None:
    assert evaluate(_cfg(consent="granted"), app=app) is CaptureStatus.ACTIVE


def test_active_message_does_not_claim_the_text_stays_local() -> None:
    assert "locally" not in status_message(CaptureStatus.ACTIVE)


def test_needs_model_message_names_what_is_missing_from_a_started_choice() -> None:
    message = status_message(CaptureStatus.NEEDS_MODEL, cfg=_cfg(consolidate_model="some-model"))
    assert "some-model has no address" in message
    assert "poppy autocapture model" in message


def test_legacy_bool_grandfathered_as_granted() -> None:
    assert effective_consent(_cfg(consolidate_enabled=True)) is Consent.GRANTED
    assert evaluate(_cfg(consolidate_enabled=True), host_cli=True) is CaptureStatus.ACTIVE


def test_opt_out_persists_over_legacy_bool() -> None:
    """An explicit opt-out wins even if the legacy enable bool is also set."""
    cfg = _cfg(consent="denied", consolidate_enabled=True)
    assert effective_consent(cfg) is Consent.DENIED
    assert is_capture_enabled(cfg, host_cli=True) is False


# --- per-project off switch -------------------------------------


def test_disabled_project_beats_granted_consent() -> None:
    """A repo on the deny-list is off even with consent + a working backend."""
    cfg = _cfg(consent="granted", disabled_projects=["client-secret"])
    assert evaluate(cfg, project="client-secret", host_cli=True) is CaptureStatus.DISABLED_PROJECT
    assert is_capture_enabled(cfg, project="client-secret", host_cli=True) is False


def test_other_projects_unaffected_by_a_disabled_one() -> None:
    """The deny-list scopes to its projects only; everything else stays active."""
    cfg = _cfg(consent="granted", disabled_projects=["client-secret"])
    assert evaluate(cfg, project="my-oss", host_cli=True) is CaptureStatus.ACTIVE
    # No project context at all (e.g. not inside a repo) is likewise unaffected.
    assert evaluate(cfg, project=None, host_cli=True) is CaptureStatus.ACTIVE


def test_env_override_beats_project_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    """The env escape hatch stays the top precedence, above the per-project switch."""
    cfg = _cfg(consent="granted", disabled_projects=["client-secret"])
    monkeypatch.setenv("POPPY_CONSOLIDATE", "off")
    assert evaluate(cfg, project="client-secret", host_cli=True) is CaptureStatus.DISABLED_ENV
    monkeypatch.setenv("POPPY_CONSOLIDATE", "on")
    assert evaluate(cfg, project="client-secret", host_cli=True) is CaptureStatus.FORCED_ENV


def test_disabled_project_shown_before_pending_consent() -> None:
    """Even pre-consent, a deny-listed repo reports the project-off state."""
    cfg = _cfg(disabled_projects=["client-secret"])  # consent pending
    assert evaluate(cfg, project="client-secret", host_cli=True) is CaptureStatus.DISABLED_PROJECT
