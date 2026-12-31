"""Choosing a model for chats whose app has no tool here: the command, the key, setup and doctor.

``typing`` makes the runner look like a terminal, so the questions are really
asked and answered through standard input. The keychain is the in-memory one
from conftest unless a test takes it away.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from poppy import keychain
from poppy.capture.backend import chosen_model
from poppy.cli.main import cli
from poppy.config import (
    CONSOLIDATE_KEY,
    PoppyConfig,
    _key_account,
    load_config,
    resolve_stored_key,
    resolve_trags_api_key,
    save_config,
    stored_key_location,
)

KEY = "sk-model-secret-123"
HOSTED = "https://llm.test/v1"
OTHER = "https://other.test/v1"
LOCAL = "http://localhost:11434/v1"


@pytest.fixture
def run(tmp_path: Path):
    """Invoke the CLI against a private store and home, and check no key is ever shown."""
    env = {
        "POPPY_DIR": str(tmp_path / "poppy"),
        "HOME": str(tmp_path),
        "CLAUDE_CONFIG_DIR": str(tmp_path / ".claude"),
        "CODEX_HOME": str(tmp_path / ".codex"),
        "CURSOR_HOME": str(tmp_path / ".cursor"),
    }

    def invoke(*args: str, input: str | None = None):
        result = CliRunner().invoke(cli, list(args), env=env, input=input)
        assert KEY not in result.output, "the key must never be printed"
        return result

    return invoke


@pytest.fixture
def store(tmp_path: Path) -> Path:
    path = tmp_path / "poppy"
    save_config(PoppyConfig(poppy_dir=path, engine="seed", update_check=False))
    return path


@pytest.fixture
def typing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("click.testing._NamedTextIOWrapper.isatty", lambda self: True, raising=False)


@pytest.fixture
def no_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    from poppy.errors import KeychainUnavailable

    def unavailable(*_args, **_kwargs):
        raise KeychainUnavailable("no backend in this test")

    monkeypatch.setattr(keychain, "available", lambda: False)
    monkeypatch.setattr(keychain, "get_secret", unavailable)
    monkeypatch.setattr(keychain, "set_secret", unavailable)


def _stored(store: Path) -> str | None:
    return resolve_stored_key(CONSOLIDATE_KEY, load_config(store))


def _choice(store: Path) -> tuple[str | None, str | None]:
    config = load_config(store)
    return config.consolidate_model, config.consolidate_base_url


def _choose_hosted(run, url: str = HOSTED) -> None:
    result = run("autocapture", "model", "--url", url, "--model", "big-model", "--key-stdin", input=f"{KEY}\n")
    assert result.exit_code == 0, result.output


# --- the command, without a terminal ---------------------------------------


def test_a_hosted_choice_names_the_receiver_and_keeps_the_key_out_of_the_file(run, store) -> None:
    result = run("autocapture", "model", "--url", HOSTED, "--model", "big-model", "--key-stdin", input=f"{KEY}\n")

    assert result.exit_code == 0, result.output
    assert "llm.test" in result.output
    assert "own tool is missing or fails" in result.output
    assert "stored in the OS keychain" in result.output
    assert _choice(store) == ("big-model", HOSTED)
    assert KEY not in (store / "config.json").read_text()
    assert keychain.get_secret(_key_account(CONSOLIDATE_KEY, store)) == KEY
    chosen = chosen_model(load_config(store))
    assert chosen is not None and chosen.api_key == KEY


def test_a_choice_is_not_consent(run, store) -> None:
    result = run("autocapture", "model", "--url", LOCAL, "--model", "qwen3:8b")
    assert result.exit_code == 0, result.output
    assert load_config(store).consent == "pending"
    assert "poppy autocapture on --global" in result.output

    run("autocapture", "on", "--global", "--yes")
    again = run("autocapture", "model", "--url", LOCAL, "--model", "qwen3:4b")
    assert "poppy autocapture on --global" not in again.output


def test_a_hosted_choice_without_a_key_saves_nothing(run, store) -> None:
    result = run("autocapture", "model", "--url", HOSTED, "--model", "big-model")
    assert result.exit_code != 0
    assert "llm.test needs a key" in result.output
    assert "--key-stdin" in result.output
    assert _choice(store) == (None, None)


def test_an_empty_key_on_standard_input_saves_nothing(run, store) -> None:
    result = run("autocapture", "model", "--url", HOSTED, "--model", "big-model", "--key-stdin", input="\n")
    assert result.exit_code != 0
    assert _choice(store) == (None, None)


def test_a_local_choice_needs_no_key(run, store) -> None:
    result = run("autocapture", "model", "--url", LOCAL, "--model", "qwen3:8b")
    assert result.exit_code == 0, result.output
    assert "localhost:11434" in result.output
    assert "Warning" not in result.output
    chosen = chosen_model(load_config(store))
    assert chosen is not None and chosen.is_local and chosen.api_key is None


@pytest.mark.parametrize("model", ["gpt-oss:120b-cloud", "some-model:cloud"])
def test_an_ollama_cloud_model_is_announced_as_leaving_the_machine(run, store, model) -> None:
    result = run("autocapture", "model", "--url", LOCAL, "--model", model)
    assert result.exit_code == 0, result.output
    assert "leaves this machine" in result.output


def test_an_unencrypted_address_is_announced(run, store) -> None:
    result = run("autocapture", "model", "--url", "http://llm.test/v1", "--model", "m", "--key-stdin", input=f"{KEY}\n")
    assert "without encryption" in result.output


@pytest.mark.parametrize("url", ["llm.test/v1", "ftp://llm.test/v1", "https:///v1", f"https://me:{KEY}@llm.test/v1"])
def test_a_bad_address_is_refused_without_repeating_it(run, store, url) -> None:
    result = run("autocapture", "model", "--url", url, "--model", "m")
    assert result.exit_code != 0
    assert _choice(store) == (None, None)


def test_url_and_model_go_together(run, store) -> None:
    assert run("autocapture", "model", "--url", LOCAL).exit_code != 0
    assert run("autocapture", "model", "--model", "m").exit_code != 0
    assert _choice(store) == (None, None)


def test_no_option_takes_the_key_itself(run) -> None:
    result = run("autocapture", "model", "--key", KEY[:3])
    assert result.exit_code != 0
    assert "No such option" in result.output


def test_without_options_or_a_terminal_it_only_shows_the_choice(run, store) -> None:
    assert "Chosen model: none" in run("autocapture", "model").output

    _choose_hosted(run)
    before = (store / "config.json").read_text()
    result = run("autocapture", "model")

    assert result.exit_code == 0, result.output
    assert "big-model at llm.test, with a key" in result.output
    assert (store / "config.json").read_text() == before


def test_it_says_what_an_unfinished_choice_is_missing(run, store) -> None:
    run("config", "set", "consolidate-model", "big-model")
    assert "not finished, the model big-model has no address" in run("autocapture", "model").output


def test_it_says_when_the_environment_overrides_the_choice(run, store, monkeypatch) -> None:
    monkeypatch.setenv("POPPY_CONSOLIDATE_MODEL", "from-env")
    result = run("autocapture", "model")
    assert "POPPY_CONSOLIDATE_MODEL is set in your environment" in result.output


def test_clear_removes_the_model_the_address_and_the_key(run, store) -> None:
    _choose_hosted(run)

    result = run("autocapture", "model", "--clear")

    assert result.exit_code == 0, result.output
    assert _choice(store) == (None, None)
    assert _stored(store) is None
    assert stored_key_location(CONSOLIDATE_KEY, store) == "none"


def test_clear_does_not_mix_with_a_new_choice(run, store) -> None:
    _choose_hosted(run)
    assert run("autocapture", "model", "--clear", "--model", "m").exit_code != 0
    assert _stored(store) == KEY


# --- a key belongs to one host ----------------------------------------------


def test_another_model_on_the_same_host_keeps_the_key(run, store) -> None:
    _choose_hosted(run)
    result = run("autocapture", "model", "--model", "small-model")
    assert result.exit_code == 0, result.output
    assert _choice(store) == ("small-model", HOSTED)
    assert _stored(store) == KEY


def test_another_host_needs_its_own_key(run, store) -> None:
    _choose_hosted(run)
    refused = run("autocapture", "model", "--url", OTHER)
    assert refused.exit_code != 0
    assert "other.test needs a key" in refused.output
    assert _choice(store) == ("big-model", HOSTED), "a refused change leaves the old choice whole"
    assert _stored(store) == KEY


def test_moving_to_a_local_server_drops_the_old_key(run, store) -> None:
    _choose_hosted(run)
    result = run("autocapture", "model", "--url", LOCAL, "--model", "qwen3:8b")
    assert result.exit_code == 0, result.output
    assert "removed" in result.output
    assert _stored(store) is None
    chosen = chosen_model(load_config(store))
    assert chosen is not None and chosen.api_key is None


def test_an_old_key_without_an_address_goes_nowhere(run, store) -> None:
    """Earlier versions could have sent it to OpenAI or to OPENAI_BASE_URL, so nobody can say whose it is."""
    save_config(PoppyConfig(poppy_dir=store, consolidate_model="gpt-test", consolidate_api_key=KEY))
    for url in (OTHER, "https://api.openai.com/v1"):
        assert run("autocapture", "model", "--url", url).exit_code != 0
    result = run("config", "set", "consolidate-base-url", "https://api.openai.com/v1")
    assert "removed" in result.output
    assert chosen_model(load_config(store)) is None
    assert _stored(store) is None


def test_an_old_key_saved_with_its_address_keeps_working(store) -> None:
    store.joinpath("config.json").write_text(
        json.dumps({"consolidate_model": "m", "consolidate_base_url": HOSTED, "consolidate_api_key": KEY})
    )
    assert chosen_model(load_config(store)).api_key == KEY
    assert KEY not in store.joinpath("config.json").read_text()
    assert chosen_model(load_config(store)).api_key == KEY


@pytest.mark.parametrize("url", [OTHER, "http://llm.test/v1", "https://llm.test:8443/v1", ""])
def test_config_set_drops_the_key_when_the_address_moves(run, store, url) -> None:
    _choose_hosted(run)
    result = run("config", "set", "consolidate-base-url", url)
    assert result.exit_code == 0, result.output
    assert "so it was removed" in result.output
    assert _stored(store) is None


def test_config_set_takes_a_key_only_for_an_address(run, store) -> None:
    refused = run("config", "set", "consolidate-api-key", KEY)
    assert refused.exit_code != 0
    assert "A key belongs to one address" in refused.output

    run("config", "set", "consolidate-base-url", HOSTED)
    run("config", "set", "consolidate-model", "m")
    run("config", "set", "consolidate-api-key", KEY)
    assert chosen_model(load_config(store)).api_key == KEY


@pytest.mark.parametrize("failure", ["delete refused", "no keychain in this session"])
@pytest.mark.parametrize(
    "command",
    [
        ("config", "set", "consolidate-base-url", "http://localhost:11434/v1"),
        ("autocapture", "model", "--url", LOCAL, "--model", "qwen3:8b"),
    ],
)
def test_a_key_that_survives_in_the_keychain_is_never_sent_elsewhere(run, store, monkeypatch, command, failure) -> None:
    from poppy.errors import KeychainUnavailable

    _choose_hosted(run)

    def refuse(*_args):
        raise KeychainUnavailable("not in this session")

    with monkeypatch.context() as session:
        session.setattr(keychain, "delete_secret", refuse)
        if failure != "delete refused":
            session.setattr(keychain, "available", lambda: False)
            session.setattr(keychain, "get_secret", refuse)
        result = run(*command)
        assert result.exit_code == 0, result.output
        assert "Poppy no longer uses it" in result.output

    assert _stored(store) == KEY, "the old entry is still there"
    chosen = chosen_model(load_config(store))
    assert chosen is not None and chosen.is_local and chosen.api_key is None


def test_an_unreadable_keychain_is_not_reported_as_a_missing_key(run, store, no_keychain, monkeypatch) -> None:
    config = PoppyConfig(poppy_dir=store, consolidate_model="m", consolidate_base_url=HOSTED)
    config.consolidate_key_origin = "https://llm.test:443"
    save_config(config)
    assert "cannot be read from the keychain" in run("autocapture", "status").output


@pytest.mark.parametrize("name", ["POPPY_CONSOLIDATE_BASE_URL", "POPPY_CONSOLIDATE_MODEL"])
def test_a_choice_the_environment_would_overrule_is_refused(run, store, monkeypatch, name) -> None:
    monkeypatch.setenv(name, HOSTED)
    result = run("autocapture", "model", "--url", LOCAL, "--model", "qwen3:8b")
    assert result.exit_code != 0
    assert name in result.output
    assert _choice(store) == (None, None)


@pytest.mark.parametrize("address", [OTHER, f"{OTHER} "])
@pytest.mark.parametrize(
    "command", [("consolidate-api-key", KEY), ("consolidate-base-url", "https://new.test/v1")], ids=["key", "address"]
)
def test_config_set_never_ties_a_key_to_the_environments_address(run, store, monkeypatch, address, command) -> None:
    run("config", "set", "consolidate-base-url", HOSTED)
    run("config", "set", "consolidate-model", "m")
    monkeypatch.setenv("POPPY_CONSOLIDATE_BASE_URL", address)
    result = run("config", "set", *command)
    assert result.exit_code != 0
    assert "POPPY_CONSOLIDATE_BASE_URL" in result.output
    assert _stored(store) is None
    assert _choice(store) == ("m", HOSTED)


def test_config_set_works_with_only_a_model_name_in_the_environment(run, store, monkeypatch) -> None:
    monkeypatch.setenv("POPPY_CONSOLIDATE_MODEL", "from-env")
    assert run("config", "set", "consolidate-base-url", HOSTED).exit_code == 0
    assert run("config", "set", "consolidate-api-key", KEY).exit_code == 0
    chosen = chosen_model(load_config(store))
    assert (chosen.model, chosen.base_url, chosen.api_key) == ("from-env", HOSTED, KEY)


def test_a_key_from_the_environment_is_announced(run, store, monkeypatch) -> None:
    monkeypatch.setenv("POPPY_CONSOLIDATE_API_KEY", KEY)
    result = run("autocapture", "model", "--url", HOSTED, "--model", "m")
    assert "POPPY_CONSOLIDATE_API_KEY is set in your environment and will be sent to llm.test" in result.output


def test_a_blank_key_at_the_prompt_saves_nothing(run, store, typing) -> None:
    result = run("autocapture", "model", "--url", HOSTED, "--model", "m", input="  \ny\n")
    assert result.exit_code != 0
    assert _choice(store) == (None, None)


def test_clear_does_not_claim_the_environments_choice_is_gone(run, store, monkeypatch) -> None:
    monkeypatch.setenv("POPPY_CONSOLIDATE_BASE_URL", LOCAL)
    monkeypatch.setenv("POPPY_CONSOLIDATE_MODEL", "from-env")
    result = run("autocapture", "model", "--clear")
    assert "Chosen model: from-env at localhost:11434" in result.output
    assert "not sent or saved" not in result.output


# --- key storage ------------------------------------------------------------


def test_a_plaintext_key_moves_out_of_the_file_on_load(store) -> None:
    data = json.loads((store / "config.json").read_text())
    (store / "config.json").write_text(json.dumps({**data, "consolidate_api_key": KEY}))

    config = load_config(store)

    assert config.consolidate_api_key is None
    assert KEY not in (store / "config.json").read_text()
    assert resolve_stored_key(CONSOLIDATE_KEY, config) == KEY


def test_the_two_stored_keys_do_not_mix(run, store) -> None:
    run("config", "set", "trags-api-key", "usr_other")
    run("config", "set", "consolidate-base-url", HOSTED)
    run("config", "set", "consolidate-api-key", KEY)
    assert resolve_trags_api_key(load_config(store)) == "usr_other"
    run("config", "set", "trags-api-key", "")
    assert _stored(store) == KEY


def test_config_set_reports_the_keychain_and_never_the_key(run, store) -> None:
    run("config", "set", "consolidate-base-url", HOSTED)
    result = run("config", "set", "consolidate-api-key", KEY)
    assert result.exit_code == 0, result.output
    assert "Set consolidate-api-key (stored in the OS keychain, not config.json)." in result.output
    cleared = run("config", "set", "consolidate-api-key", "")
    assert "Cleared consolidate-api-key." in cleared.output
    assert _stored(store) is None


def test_without_a_keychain_the_key_falls_back_to_the_file_and_says_so(run, store, no_keychain) -> None:
    result = run("autocapture", "model", "--url", HOSTED, "--model", "big-model", "--key-stdin", input=f"{KEY}\n")
    assert result.exit_code == 0, result.output
    assert "plaintext" in result.output
    assert "POPPY_CONSOLIDATE_API_KEY" in result.output
    assert KEY in (store / "config.json").read_text()
    assert _stored(store) == KEY

    doctor = run("doctor")
    [line] = [line for line in doctor.output.splitlines() if "model key:" in line]
    assert "WARN, config.json (plaintext" in line


def test_doctor_says_where_the_model_key_lives_only_when_there_is_one(run, store) -> None:
    assert "model key" not in run("doctor").output
    _choose_hosted(run)
    assert "[✓] model key: OK, keychain" in run("doctor").output


# --- the command, at a terminal --------------------------------------------


def test_a_terminal_is_asked_for_a_hosted_model(run, store, typing) -> None:
    result = run("autocapture", "model", input=f"hosted\n{HOSTED}\nbig-model\n{KEY}\ny\n")
    assert result.exit_code == 0, result.output
    assert _choice(store) == ("big-model", HOSTED)
    assert _stored(store) == KEY


def test_a_terminal_is_offered_the_usual_local_address(run, store, typing) -> None:
    result = run("autocapture", "model", input="local\n\nqwen3:8b\ny\n")
    assert result.exit_code == 0, result.output
    assert _choice(store) == ("qwen3:8b", LOCAL)


def test_pressing_enter_chooses_nothing(run, store, typing) -> None:
    result = run("autocapture", "model", input="\n")
    assert result.exit_code == 0, result.output
    assert _choice(store) == (None, None)


def test_the_receiver_is_named_before_the_question_and_no_is_the_default(run, store, typing) -> None:
    result = run("autocapture", "model", input=f"hosted\n{HOSTED}\nbig-model\n{KEY}\n\n")
    assert result.exit_code == 0, result.output
    assert result.output.index("sends parts of that chat to llm.test") < result.output.index("Use this model?")
    assert "Nothing was changed" in result.output
    assert _choice(store) == (None, None)
    assert _stored(store) is None


def test_options_are_confirmed_at_a_terminal_too(run, store, typing) -> None:
    result = run("autocapture", "model", "--url", LOCAL, "--model", "qwen3:8b", input="n\n")
    assert "Nothing was changed" in result.output
    assert _choice(store) == (None, None)


def test_a_wrong_address_is_asked_for_again(run, store, typing) -> None:
    result = run("autocapture", "model", input=f"local\nnot-an-address\n{LOCAL}\nqwen3:8b\ny\n")
    assert result.exit_code == 0, result.output
    assert _choice(store) == ("qwen3:8b", LOCAL)


def test_off_removes_an_earlier_choice(run, store, typing) -> None:
    run("autocapture", "model", "--url", LOCAL, "--model", "qwen3:8b", input="y\n")
    result = run("autocapture", "model", input="off\n")
    assert result.exit_code == 0, result.output
    assert _choice(store) == (None, None)


# --- status -----------------------------------------------------------------


def test_status_lists_the_tools_and_the_receiver(run, store, ai_tools) -> None:
    ai_tools("claude")
    _choose_hosted(run)
    result = run("autocapture", "status")
    assert result.exit_code == 0, result.output
    assert "App tools found: Claude Code (`claude`)." in result.output
    assert "App tools missing: Codex (`codex`), Cursor (`cursor-agent`), Gemini (`gemini`)." in result.output
    assert "Chosen model: big-model at llm.test, with a key." in result.output


# --- setup ------------------------------------------------------------------

_SETUPS = {
    "claude-code": ("Claude Code", "claude"),
    "cursor": ("Cursor", "cursor-agent"),
    "codex": ("Codex", "codex"),
}


@pytest.fixture(autouse=True)
def _no_real_install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Setup's own file changes are covered elsewhere; here only its questions matter."""
    hooks = tmp_path / "hooks.json"
    hooks.write_text("{}")
    monkeypatch.setattr("poppy.setup.claude_code.install_for_client", lambda **_kw: {"Cursor hooks": hooks})


@pytest.mark.parametrize("client", _SETUPS)
def test_setup_without_a_terminal_asks_nothing(run, store, client) -> None:
    result = run("setup", client)
    assert result.exit_code == 0, result.output
    assert load_config(store).consent == "pending"
    assert "poppy autocapture on --global" in result.output
    assert _choice(store) == (None, None)


@pytest.mark.parametrize("client", _SETUPS)
def test_setup_without_a_terminal_says_how_to_choose_once_consent_is_there(run, store, client) -> None:
    label, tool = _SETUPS[client]
    run("autocapture", "on", "--global", "--yes")
    result = run("setup", client)
    assert f"Saving from {label} is off" in result.output
    assert f"`{tool}`" in result.output
    assert "poppy autocapture model" in result.output


@pytest.mark.parametrize("client", _SETUPS)
def test_setup_at_a_terminal_asks_for_consent_and_then_a_model(run, store, typing, client) -> None:
    result = run("setup", client, input="y\nlocal\n\nqwen3:8b\ny\n")
    assert result.exit_code == 0, result.output
    assert load_config(store).consent == "granted"
    assert _choice(store) == ("qwen3:8b", LOCAL)


@pytest.mark.parametrize("client", _SETUPS)
def test_setup_does_not_offer_a_model_after_a_no(run, store, typing, client) -> None:
    result = run("setup", client, input="n\n")
    assert result.exit_code == 0, result.output
    assert load_config(store).consent == "denied"
    assert "Which model" not in result.output


@pytest.mark.parametrize("client", _SETUPS)
def test_setup_does_not_offer_a_model_when_the_own_tool_is_there(run, store, typing, ai_tools, client) -> None:
    ai_tools(_SETUPS[client][1])
    result = run("setup", client, input="y\n")
    assert result.exit_code == 0, result.output
    assert load_config(store).consent == "granted"
    assert "Which model" not in result.output


@pytest.mark.parametrize("client", _SETUPS)
def test_setup_without_hooks_does_not_offer_a_model(run, store, client) -> None:
    run("autocapture", "on", "--global", "--yes")
    result = run("setup", client, "--no-hooks")
    assert result.exit_code == 0, result.output
    assert "poppy autocapture model" not in result.output


def test_yes_agrees_to_capture_but_never_to_a_provider(run, store, typing) -> None:
    result = run("setup", "claude-code", "--yes")
    assert result.exit_code == 0, result.output
    assert load_config(store).consent == "granted"
    assert "Which model" not in result.output
    assert "poppy autocapture model" in result.output
    assert _choice(store) == (None, None)


def test_the_consent_question_says_where_the_text_goes(run, store, typing) -> None:
    result = run("setup", "claude-code", input="n\n")
    assert "the same AI tool you had it with (Claude Code, Cursor, Codex or Gemini)" in result.output
    assert "only if you chose one yourself, and otherwise saves nothing" in result.output
    assert "no new third party" not in result.output


# --- doctor -----------------------------------------------------------------


def test_doctor_warns_for_each_hooked_app_without_a_receiver(run, store, tmp_path, ai_tools) -> None:
    from poppy.setup.claude_code import install_codex_hooks, install_cursor_hooks

    install_codex_hooks(tmp_path / ".codex")
    install_cursor_hooks(tmp_path / ".cursor")
    ai_tools("claude", "cursor-agent")

    pending = run("doctor")
    assert "Codex saving" not in pending.output, "consent comes first"

    run("autocapture", "on", "--global", "--yes")
    warned = run("doctor")
    assert "[!] Codex saving: WARN, Saving from Codex is off" in warned.output
    assert "Cursor saving" not in warned.output
    assert "Claude Code saving" not in warned.output
    # Dead hooks are not the reason nothing arrives, so do not suggest it.
    assert "likely untrusted" not in warned.output

    run("autocapture", "model", "--url", LOCAL, "--model", "qwen3:8b")
    assert "Codex saving" not in run("doctor").output
