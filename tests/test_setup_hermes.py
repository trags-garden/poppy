"""Tests for `poppy setup hermes-agent` — installs the hermes memory plugin."""

from __future__ import annotations

import ast
import importlib.util
import json
import logging
import subprocess
import sys
import threading
import types
from importlib import resources
from pathlib import Path

import pytest
from click import Option
from click.testing import CliRunner

from poppy.cli.main import cli
from poppy.config import load_config, update_config
from poppy.setup.hermes import (
    HERMES_PLUGIN_NAME,
    HERMES_SOUL_BODY,
    _set_memory_provider,
    install_for_hermes,
    is_hermes_installed,
)

POPPY_BEGIN = "<!-- POPPY:BEGIN -->"
POPPY_END = "<!-- POPPY:END -->"

# ---------------------------------------------------------------------------
# install_for_hermes — file layout
# ---------------------------------------------------------------------------


def test_install_writes_plugin_dir(tmp_path: Path) -> None:
    paths = install_for_hermes(hermes_home=tmp_path)

    plugin_dir = tmp_path / "plugins" / HERMES_PLUGIN_NAME
    assert plugin_dir.is_dir()
    assert (plugin_dir / "plugin.yaml").exists()
    assert (plugin_dir / "__init__.py").exists()
    assert (plugin_dir / "README.md").exists()

    assert paths["Plugin dir"] == plugin_dir
    assert paths["plugin.yaml"] == plugin_dir / "plugin.yaml"
    assert paths["__init__.py"] == plugin_dir / "__init__.py"


def test_install_writes_hermes_guidance_to_fresh_soul_md(tmp_path: Path) -> None:
    paths = install_for_hermes(hermes_home=tmp_path)
    soul_md = tmp_path / "SOUL.md"

    assert paths["Memory guidance (SOUL.md)"] == soul_md
    assert soul_md.read_text() == f"{POPPY_BEGIN}\n{HERMES_SOUL_BODY}\n{POPPY_END}\n"
    assert not (tmp_path / "AGENTS.md").exists()
    for tool_name in ("poppy_recall", "poppy_remember", "poppy_forget", "poppy_status"):
        assert tool_name in HERMES_SOUL_BODY


def test_install_writes_config(tmp_path: Path) -> None:
    install_for_hermes(hermes_home=tmp_path)
    config = (tmp_path / "config.yaml").read_text()
    assert "memory:" in config
    assert "provider: poppy" in config


def test_install_is_idempotent(tmp_path: Path) -> None:
    install_for_hermes(hermes_home=tmp_path)
    config_snap1 = (tmp_path / "config.yaml").read_text()
    soul_snap1 = (tmp_path / "SOUL.md").read_text()
    install_for_hermes(hermes_home=tmp_path)
    assert (tmp_path / "config.yaml").read_text() == config_snap1
    assert (tmp_path / "SOUL.md").read_text() == soul_snap1
    assert soul_snap1.count(POPPY_BEGIN) == 1
    assert is_hermes_installed(tmp_path)


def test_install_preserves_other_config_keys(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("# Hermes config\nlogging:\n  level: info\nmodel:\n  name: claude-haiku-4-5\n")
    install_for_hermes(hermes_home=tmp_path)
    body = config_path.read_text()
    assert "# Hermes config" in body
    assert "logging:" in body
    assert "level: info" in body
    assert "model:" in body
    assert "name: claude-haiku-4-5" in body
    assert "provider: poppy" in body


def test_install_replaces_existing_provider(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("memory:\n  provider: honcho\n")
    install_for_hermes(hermes_home=tmp_path)
    body = config_path.read_text()
    assert "provider: poppy" in body
    assert "provider: honcho" not in body


def test_install_preserves_memory_block_subkeys(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("memory:\n  scope: profile\n  provider: honcho\n  ttl: 30d\n")
    install_for_hermes(hermes_home=tmp_path)
    body = config_path.read_text()
    assert "scope: profile" in body
    assert "ttl: 30d" in body
    assert "provider: poppy" in body
    assert "provider: honcho" not in body


def test_install_appends_guidance_to_existing_soul_md(tmp_path: Path) -> None:
    soul_md = tmp_path / "SOUL.md"
    user_content = "# My persona\n\nBe thoughtful.\n"
    soul_md.write_text(user_content)

    install_for_hermes(hermes_home=tmp_path)

    assert soul_md.read_text() == f"{user_content}\n{POPPY_BEGIN}\n{HERMES_SOUL_BODY}\n{POPPY_END}\n"


def test_install_replaces_stale_soul_block_in_place(tmp_path: Path) -> None:
    soul_md = tmp_path / "SOUL.md"
    soul_md.write_text(f"prefix\n{POPPY_BEGIN}\nstale guidance\n{POPPY_END}\nsuffix\n")

    install_for_hermes(hermes_home=tmp_path)

    assert soul_md.read_text() == f"prefix\n{POPPY_BEGIN}\n{HERMES_SOUL_BODY}\n{POPPY_END}\nsuffix\n"


def test_install_deletes_legacy_agents_md_containing_only_managed_block(tmp_path: Path) -> None:
    agents_md = tmp_path / "AGENTS.md"
    agents_md.write_text(f"  \n{POPPY_BEGIN}\nlegacy primer\n{POPPY_END}\n")

    install_for_hermes(hermes_home=tmp_path)

    assert not agents_md.exists()


def test_install_removes_legacy_block_and_preserves_agents_md_content(tmp_path: Path) -> None:
    agents_md = tmp_path / "AGENTS.md"
    agents_md.write_text(f"prefix\n{POPPY_BEGIN}\nlegacy primer\n{POPPY_END}\nsuffix\n")

    install_for_hermes(hermes_home=tmp_path)
    first_migration = agents_md.read_text()
    install_for_hermes(hermes_home=tmp_path)

    assert first_migration == "prefix\n\nsuffix\n"
    assert agents_md.read_text() == first_migration


# ---------------------------------------------------------------------------
# _set_memory_provider — unit tests on the YAML hand-merger
# ---------------------------------------------------------------------------


def test_set_provider_empty_input() -> None:
    out = _set_memory_provider("", "poppy")
    assert out == "memory:\n  provider: poppy\n"


def test_set_provider_no_memory_block() -> None:
    text = "logging:\n  level: info\n"
    out = _set_memory_provider(text, "poppy")
    assert "logging:" in out
    assert "level: info" in out
    assert out.endswith("memory:\n  provider: poppy\n")


def test_set_provider_no_trailing_newline() -> None:
    text = "logging:\n  level: info"
    out = _set_memory_provider(text, "poppy")
    assert "memory:\n  provider: poppy\n" in out


def test_set_provider_replaces_inline_comment() -> None:
    text = "memory:\n  provider: honcho  # legacy\n"
    out = _set_memory_provider(text, "poppy")
    assert out == "memory:\n  provider: poppy  # legacy\n"


def test_set_provider_preserves_neighbor_keys() -> None:
    text = "memory:\n  scope: profile\n  provider: honcho\n  ttl: 30d\nother:\n  key: value\n"
    out = _set_memory_provider(text, "poppy")
    assert "scope: profile" in out
    assert "ttl: 30d" in out
    assert "other:\n  key: value" in out
    assert "provider: poppy" in out


@pytest.mark.parametrize("line", ["\t\t\n", "  key: value\n"])
def test_set_provider_long_block_without_provider_finishes_fast(line: str) -> None:
    # A child process lets the timeout stop a regressed regex that never returns.
    code = (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'src')!r})\n"
        "from poppy.setup.hermes import _set_memory_provider\n"
        f"lines = {line!r} * 40\n"
        "assert _set_memory_provider('memory:\\n' + lines, 'poppy') "
        "== 'memory:\\n  provider: poppy\\n' + lines\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=3)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("memory:\n  scope: profile\n", "memory:\n  provider: poppy\n  scope: profile\n"),
        (
            "memory:\n\t\t\n  key: value\n\tprovider:\thoncho  # legacy\nother: unchanged\n",
            "memory:\n\t\t\n  key: value\n\tprovider:\tpoppy  # legacy\nother: unchanged\n",
        ),
        ("memory:\n  provider: honcho", "memory:\n  provider: poppy"),
        ("memory:\n  provider: honcho  \n", "memory:\n  provider: poppy\n"),
        ("memory:\n  provider: honcho#legacy\n", "memory:\n  provider: poppy#legacy\n"),
        ("memory:\n  provider:   # c\n", "memory:\n  provider:   poppy # c\n"),
        ("memory:\n  provider: honcho\t # legacy\n", "memory:\n  provider: poppy\t # legacy\n"),
        (
            "memory:\n  scope: profile\nother:\n  provider: honcho\n",
            "memory:\n  provider: poppy\n  scope: profile\nother:\n  provider: honcho\n",
        ),
        (
            "memory:\n  scope: profile\nmemory:\n  provider: honcho\n",
            "memory:\n  scope: profile\nmemory:\n  provider: poppy\n",
        ),
    ],
)
def test_set_provider_preserves_exact_content(text: str, expected: str) -> None:
    assert _set_memory_provider(text, "poppy") == expected


# ---------------------------------------------------------------------------
# is_hermes_installed
# ---------------------------------------------------------------------------


def test_is_installed_false_before_setup(tmp_path: Path) -> None:
    assert not is_hermes_installed(tmp_path)


def test_is_installed_true_after_setup(tmp_path: Path) -> None:
    install_for_hermes(hermes_home=tmp_path)
    assert is_hermes_installed(tmp_path)


def test_is_installed_false_when_provider_changed(tmp_path: Path) -> None:
    install_for_hermes(hermes_home=tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_path.read_text().replace("provider: poppy", "provider: honcho"))
    assert not is_hermes_installed(tmp_path)


# ---------------------------------------------------------------------------
# Plugin file content is loadable Python
# ---------------------------------------------------------------------------


def test_plugin_init_is_valid_python(tmp_path: Path) -> None:
    """The rendered __init__.py must parse cleanly — would catch escaping bugs."""
    import ast

    install_for_hermes(hermes_home=tmp_path)
    init_src = (tmp_path / "plugins" / "poppy" / "__init__.py").read_text()
    ast.parse(init_src)  # raises SyntaxError on failure


def test_plugin_init_is_the_packaged_file_byte_for_byte(tmp_path: Path) -> None:
    install_for_hermes(hermes_home=tmp_path)
    packaged = resources.files("poppy.setup").joinpath("hermes_plugin.py.txt").read_bytes()
    assert (tmp_path / "plugins" / "poppy" / "__init__.py").read_bytes() == packaged


def test_plugin_init_references_memory_provider_abc(tmp_path: Path) -> None:
    install_for_hermes(hermes_home=tmp_path)
    init_src = (tmp_path / "plugins" / "poppy" / "__init__.py").read_text()
    assert "from agent.memory_provider import MemoryProvider" in init_src
    assert "class PoppyMemoryProvider(MemoryProvider)" in init_src
    assert "def register(ctx)" in init_src
    # Sanity: tool schemas the agent will see
    for tool in ("poppy_recall", "poppy_remember", "poppy_forget", "poppy_status"):
        assert tool in init_src


# ---------------------------------------------------------------------------
# Plugin behaviour: load the installed file against stub Hermes modules
# ---------------------------------------------------------------------------


@pytest.fixture
def plugin_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Import the installed plugin with Hermes' two imports stubbed."""

    class MemoryProvider:
        pass

    def tool_error(message: str) -> str:
        return json.dumps({"error": message})

    agent = types.ModuleType("agent")
    memory_provider = types.ModuleType("agent.memory_provider")
    memory_provider.MemoryProvider = MemoryProvider
    tools = types.ModuleType("tools")
    registry = types.ModuleType("tools.registry")
    registry.tool_error = tool_error
    for name, module in {
        "agent": agent,
        "agent.memory_provider": memory_provider,
        "tools": tools,
        "tools.registry": registry,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    install_for_hermes(hermes_home=tmp_path)
    init_path = tmp_path / "plugins" / "poppy" / "__init__.py"
    spec = importlib.util.spec_from_file_location("hermes_poppy_plugin", init_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def plugin(plugin_module, monkeypatch: pytest.MonkeyPatch):
    """Replace the poppy subprocess with a recorder. Returns (module, calls)."""
    module = plugin_module

    calls: list[list[str]] = []

    def fake_run_poppy(args, timeout=0, stdin=None):
        calls.append(list(args))
        return {"success": True, "output": "ok"}

    monkeypatch.setattr(module, "_run_poppy", fake_run_poppy)
    return module, calls


def test_plugin_recall_tool_runs_poppy_recall(plugin) -> None:
    module, calls = plugin
    provider = module.PoppyMemoryProvider()
    provider.handle_tool_call("poppy_recall", {"query": "auth flow", "project": "web", "limit": 3})
    assert calls == [["recall", "--json", "--project", "web", "--limit", "3", "--", "auth flow"]]


def test_plugin_remember_tool_runs_poppy_remember(plugin) -> None:
    module, calls = plugin
    provider = module.PoppyMemoryProvider()
    result = provider.handle_tool_call(
        "poppy_remember", {"content": "use uv", "memory_type": "decision", "project": "web"}
    )
    assert calls == [["remember", "--redact", "--type", "decision", "--project", "web", "--", "use uv"]]
    assert json.loads(result) == {"result": "ok"}


def test_plugin_forget_tool_runs_poppy_forget(plugin) -> None:
    module, calls = plugin
    provider = module.PoppyMemoryProvider()
    provider.handle_tool_call("poppy_forget", {"memory_id": "abc123"})
    assert calls == [["forget", "--yes", "--", "abc123"]]


def test_plugin_passes_dash_prefixed_recall_query_after_separator(plugin) -> None:
    module, calls = plugin
    provider = module.PoppyMemoryProvider()
    query = "- use uv for installs"

    provider.handle_tool_call("poppy_recall", {"query": query})

    assert calls == [["recall", "--json", "--limit", "10", "--", query]]


def test_plugin_passes_dash_prefixed_memory_after_separator(plugin) -> None:
    module, calls = plugin
    provider = module.PoppyMemoryProvider()
    content = "- use uv for installs"

    provider.handle_tool_call("poppy_remember", {"content": content})

    assert calls == [["remember", "--redact", "--type", "fact", "--", content]]


def test_plugin_prefetch_passes_dash_prefixed_query_after_separator(plugin) -> None:
    module, calls = plugin
    provider = module.PoppyMemoryProvider()
    query = "- use uv for installs"

    provider.prefetch(query)

    assert calls == [["recall", "--limit", "5", "--", query]]


def test_plugin_mirrored_write_passes_dash_prefixed_content_after_separator(plugin) -> None:
    module, calls = plugin
    provider = module.PoppyMemoryProvider()
    content = "- use uv for installs"

    provider.on_memory_write("add", "memory", content)
    for thread in threading.enumerate():
        if thread.name == "poppy-memwrite":
            thread.join(timeout=5)

    assert calls == [["remember", "--redact", "--type", "fact", "--", content]]


@pytest.mark.parametrize(
    "failure",
    [
        {"success": False, "error": "poppy exited 2: disk full"},
        {"success": False, "error": "poppy timed out after 30s"},
        {"success": False, "error": "poppy not found"},
        RuntimeError("unexpected mirror failure"),
    ],
)
def test_plugin_mirrored_write_warns_on_failure(plugin, monkeypatch, caplog, failure) -> None:
    module, _ = plugin

    def fail(args, timeout):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(module, "_run_poppy", fail)
    with caplog.at_level(logging.WARNING, logger=module.logger.name):
        module.PoppyMemoryProvider().on_memory_write("add", "memory", "use uv")
        for thread in threading.enumerate():
            if thread.name == "poppy-memwrite":
                thread.join(timeout=5)
                assert not thread.is_alive()

    reason = str(failure) if isinstance(failure, Exception) else failure["error"]
    assert caplog.record_tuples == [
        (module.logger.name, logging.WARNING, f"Poppy memory mirror remember failed: {reason}")
    ]


def test_plugin_run_poppy_failure_includes_exit_code_and_stderr_tail(plugin_module, monkeypatch) -> None:
    module = plugin_module
    monkeypatch.setattr(module, "_resolve_poppy_path", lambda: "/fake/poppy")
    completed = subprocess.CompletedProcess([], 2, stdout="other output", stderr="x" * 1500 + "disk full")
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: completed)

    assert module._run_poppy(["remember"]) == {
        "success": False,
        "error": f"poppy exited 2: {completed.stderr[-1000:]}",
    }


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("poppy", 30), FileNotFoundError("poppy")])
def test_plugin_run_poppy_handles_timeout_and_missing_binary(plugin_module, monkeypatch, failure) -> None:
    module = plugin_module
    monkeypatch.setattr(module, "_resolve_poppy_path", lambda: "/fake/poppy")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(module.subprocess, "run", fail)
    reason = "poppy timed out after 30s" if isinstance(failure, subprocess.TimeoutExpired) else "poppy not found"
    assert module._run_poppy(["remember"], timeout=30) == {"success": False, "error": reason}


def test_plugin_run_poppy_handles_unresolved_binary(plugin_module, monkeypatch) -> None:
    monkeypatch.setattr(plugin_module, "_resolve_poppy_path", lambda: None)
    result = plugin_module._run_poppy(["remember"])
    assert not result["success"]
    assert "poppy not found" in result["error"]


def test_plugin_unknown_tool_returns_error_without_running_poppy(plugin) -> None:
    module, calls = plugin
    provider = module.PoppyMemoryProvider()
    result = provider.handle_tool_call("poppy_nope", {})
    assert json.loads(result) == {"error": "Unknown tool: poppy_nope"}
    assert calls == []


# ---------------------------------------------------------------------------
# Saving when a chat ends
# ---------------------------------------------------------------------------

CHAT = [
    {"role": "system", "content": "You are a bot."},
    {"role": "user", "content": [{"type": "text", "text": "Use cents."}, {"type": "image_url", "image_url": {}}]},
    {"role": "assistant", "content": None, "tool_calls": [{}]},
    {"role": "tool", "content": "tool output"},
    {"role": "assistant", "content": "Noted."},
]


@pytest.fixture
def ending(plugin_module, monkeypatch: pytest.MonkeyPatch):
    """A plugin whose poppy commands and Hermes model are recorded: (module, sent, asked)."""
    sent: list[tuple[list[str], dict]] = []
    asked: list[tuple[str, dict]] = []

    def fake_run_poppy(args, timeout=0, stdin=None):
        sent.append((list(args), json.loads(stdin)))
        return {"success": True, "output": json.dumps({"prompt": "PROMPT", "marker": "m1"})}

    class PluginLlm:
        def __init__(self, plugin_id):
            assert plugin_id == "poppy"

        def complete(self, messages, **options):
            asked.append((messages[0]["content"], options))
            return types.SimpleNamespace(text="[]")

    plugin_llm = types.ModuleType("agent.plugin_llm")
    plugin_llm.PluginLlm = PluginLlm
    monkeypatch.setitem(sys.modules, "agent.plugin_llm", plugin_llm)
    monkeypatch.setattr(plugin_module, "_run_poppy", fake_run_poppy)
    return plugin_module, sent, asked


def _provider(module, home: Path, **kwargs):
    provider = module.PoppyMemoryProvider()
    provider.initialize("s1", hermes_home=str(home), **kwargs)
    return provider


def test_plugin_asks_the_hermes_model_between_the_two_commands(ending, tmp_path: Path, monkeypatch) -> None:
    module, sent, asked = ending
    install_for_hermes(hermes_home=tmp_path, project="web")
    folder = {"now": "/start"}
    runtime_cwd = types.ModuleType("agent.runtime_cwd")
    runtime_cwd.resolve_agent_cwd = lambda: Path(folder["now"])
    monkeypatch.setitem(sys.modules, "agent.runtime_cwd", runtime_cwd)

    provider = _provider(module, tmp_path, agent_context="primary")
    folder["now"] = "/end"
    provider.on_session_end(CHAT)

    assert [args for args, _ in sent] == [["hook", "hermes-prepare"], ["hook", "hermes-store"]]
    assert sent[0][1] == {
        "session_id": "s1",
        "folders": ["/start", "/end"],
        "parent_session_id": "",
        "project": "web",
        "saved": [],
        "messages": [
            {"role": "user", "text": "Use cents."},
            {"role": "assistant", "text": ""},
            {"role": "assistant", "text": "Noted."},
        ],
    }
    assert sent[1][1] == {
        "session_id": "s1",
        "folders": ["/start", "/end"],
        "project": "web",
        "prompt": "PROMPT",
        "marker": "m1",
        "reply": "[]",
    }
    assert [prompt for prompt, _ in asked] == ["PROMPT"]


@pytest.mark.parametrize("context", ["cron", "subagent"])
def test_plugin_saves_nothing_from_jobs_and_subagents(ending, tmp_path: Path, context: str) -> None:
    module, sent, asked = ending
    _provider(module, tmp_path, agent_context=context).on_session_end(CHAT)
    assert (sent, asked) == ([], [])


@pytest.mark.parametrize(
    "result",
    [{"success": True, "output": "{}"}, {"success": False, "error": "old poppy"}, {"success": True, "output": "?"}],
)
def test_plugin_does_not_ask_the_model_without_a_prompt(ending, tmp_path: Path, monkeypatch, result) -> None:
    module, _, asked = ending
    monkeypatch.setattr(module, "_run_poppy", lambda *a, **k: result)
    _provider(module, tmp_path).on_session_end(CHAT)
    assert asked == []


def test_plugin_hands_over_no_reply_when_the_model_fails_or_hangs(ending, tmp_path: Path, monkeypatch, caplog) -> None:
    module, sent, _ = ending
    provider = _provider(module, tmp_path)
    release = threading.Event()

    def fail(self, messages, **options):
        raise RuntimeError("no credentials")

    def hang(self, messages, **options):
        release.wait(5)

    monkeypatch.setattr(module, "_MODEL_TIMEOUT", 0.1)
    for complete, reason in ((fail, "no credentials"), (hang, "no answer after 0.1s")):
        sent.clear()
        caplog.clear()
        monkeypatch.setattr(sys.modules["agent.plugin_llm"].PluginLlm, "complete", complete)
        with caplog.at_level(logging.WARNING, logger=module.logger.name):
            provider.on_session_end(CHAT)
        assert sent[1][1]["reply"] is None
        assert reason in caplog.text
    release.set()


def test_plugin_still_hands_over_the_chat_on_a_hermes_without_plugin_models(
    ending, tmp_path: Path, monkeypatch
) -> None:
    module, sent, _ = ending
    monkeypatch.setitem(sys.modules, "agent.plugin_llm", None)
    _provider(module, tmp_path).on_session_end(CHAT)
    assert sent[1][1]["reply"] is None


def test_plugin_follows_the_chat_to_a_new_session_id(ending, tmp_path: Path) -> None:
    module, sent, _ = ending
    provider = _provider(module, tmp_path)
    provider.on_session_switch("s2", parent_session_id="s1", reset=False, reason="compression")
    provider.on_session_end(CHAT)
    assert (sent[0][1]["session_id"], sent[0][1]["parent_session_id"]) == ("s2", "s1")


def test_plugin_uses_its_own_model_setting_only_where_hermes_has_them(ending, tmp_path: Path) -> None:
    module, _, asked = ending
    provider = _provider(module, tmp_path)

    class OldContext:
        def register_memory_provider(self, provider):
            pass

    class Context(OldContext):
        def register_auxiliary_task(self, key, *, display_name, description):
            assert key == "poppy_capture"

    module.register(OldContext())
    provider.on_session_end(CHAT)
    module.register(Context())
    provider.on_session_end(CHAT)
    assert [options.get("task") for _, options in asked] == [None, "poppy_capture"]


@pytest.mark.parametrize("stored", ["web\n", "/Users/me/code/web", "/Users/me/code/web/"])
def test_plugin_saves_under_the_default_project_unless_one_is_named(plugin, tmp_path: Path, stored: str) -> None:
    module, calls = plugin
    (tmp_path / "poppy").mkdir()
    (tmp_path / "poppy" / "project").write_text(stored)
    provider = _provider(module, tmp_path)

    provider.handle_tool_call("poppy_remember", {"content": "a"})
    provider.handle_tool_call("poppy_remember", {"content": "b", "project": "api"})
    provider.on_memory_write("add", "memory", "c")
    for thread in threading.enumerate():
        if thread.name == "poppy-memwrite":
            thread.join(timeout=5)

    assert [call[call.index("--project") + 1] for call in calls] == ["web", "api", "web"]


def test_plugin_finds_the_folder_on_an_older_hermes(ending, tmp_path: Path, monkeypatch) -> None:
    module, sent, _ = ending
    monkeypatch.setitem(sys.modules, "agent.runtime_cwd", None)
    monkeypatch.setenv("TERMINAL_CWD", "/configured")
    _provider(module, tmp_path).on_session_end(CHAT)
    assert sent[0][1]["folders"] == ["/configured", "/configured"]


def test_plugin_tells_poppy_what_the_chat_already_saved(ending, tmp_path: Path, monkeypatch) -> None:
    module, sent, _ = ending
    record = module._run_poppy
    provider = _provider(module, tmp_path)
    monkeypatch.setattr(module, "_run_poppy", lambda *a, **k: {"success": False, "error": "locked"})
    provider.handle_tool_call("poppy_remember", {"content": "not saved"})
    monkeypatch.setattr(module, "_run_poppy", lambda *a, **k: {"success": True, "output": "ok"})
    provider.handle_tool_call("poppy_remember", {"content": "saved"})
    monkeypatch.setattr(module, "_run_poppy", record)
    provider.on_session_end(CHAT)
    assert sent[0][1]["saved"] == ["saved"]


def test_setup_keeps_the_default_project_until_another_is_given(tmp_path: Path) -> None:
    stored = tmp_path / "poppy" / "project"
    install_for_hermes(hermes_home=tmp_path)
    assert not stored.exists()
    install_for_hermes(hermes_home=tmp_path, project="web")
    install_for_hermes(hermes_home=tmp_path)
    assert stored.read_text() == "web\n"


@pytest.fixture
def hermes_setup_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run `poppy setup hermes-agent` against throwaway folders. Returns run(*args, tty=, input=)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("POPPY_DIR", str(tmp_path / "poppy"))

    def run(*args: str, tty: bool = False, input: str | None = None):
        monkeypatch.setattr("click.testing._NamedTextIOWrapper.isatty", lambda _self: tty)
        result = CliRunner().invoke(cli, ["setup", "hermes-agent", *args], input=input)
        assert result.exit_code == 0, result.output
        return result.output, load_config(tmp_path / "poppy")

    return run


@pytest.mark.parametrize(("answer", "consent"), [("y\n", "granted"), ("n\n", "denied")])
def test_setup_asks_once_and_leaves_the_other_apps_alone(hermes_setup_cli, answer: str, consent: str) -> None:
    output, config = hermes_setup_cli(tty=True, input=answer)
    assert "the model your Hermes uses" in output
    assert "costs one extra request" in output
    assert (config.hermes_consent, config.consent) == (consent, "pending")

    output, config = hermes_setup_cli(tty=True)
    assert "Save memories from Hermes chats?" not in output
    assert config.hermes_consent == consent


def test_setup_without_a_terminal_waits_for_an_answer(hermes_setup_cli) -> None:
    output, config = hermes_setup_cli()
    assert "not saved until you allow it" in output
    assert config.hermes_consent == "pending"

    output, config = hermes_setup_cli("--yes")
    assert "the model your Hermes uses" in output
    assert config.hermes_consent == "granted"


def test_setup_respects_a_global_opt_out(hermes_setup_cli, tmp_path: Path) -> None:
    update_config(tmp_path / "poppy", lambda cfg: setattr(cfg, "consent", "denied"))
    output, config = hermes_setup_cli("--yes", tty=True)
    assert "you turned automatic capture off everywhere" in output
    assert config.hermes_consent == "pending"


def _manifest_hooks(manifest: str) -> list[str]:
    """Entries of the top-level ``hooks:`` list in a plugin.yaml body."""
    hooks, in_hooks = [], False
    for line in manifest.splitlines():
        if not line.startswith((" ", "-")):
            in_hooks = line.startswith("hooks:")
        elif in_hooks and line.strip().startswith("- "):
            hooks.append(line.strip()[2:].strip())
    return hooks


def test_manifest_hooks_parser_reads_the_hooks_list() -> None:
    manifest = "name: poppy\nhooks:\n  - on_session_end\n  - sync_turn\nprovides:\n  - memory\n"
    assert _manifest_hooks(manifest) == ["on_session_end", "sync_turn"]


def test_plugin_manifest_hooks_are_implemented_by_the_provider(plugin, tmp_path: Path) -> None:
    module, _ = plugin
    manifest = (tmp_path / "plugins" / "poppy" / "plugin.yaml").read_text()
    for hook in _manifest_hooks(manifest):
        assert hook in vars(module.PoppyMemoryProvider), hook


def _plugin_commands(source: str) -> list[tuple[str, set[str]]]:
    """Extract subcommands (hook commands as "hook <name>") and flags from inline lists and local argv lists,
    including conditional extend/append calls before each invocation."""
    commands = []
    for func in ast.walk(ast.parse(source)):
        if not isinstance(func, ast.FunctionDef):
            continue
        lists = {
            node.targets[0].id: node.value
            for node in ast.walk(func)
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.List)
        }
        for node in ast.walk(func):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_run_poppy":
                argv = node.args[0]
                if isinstance(argv, ast.Name):
                    argv_name = argv.id
                    elements = list(lists[argv_name].elts)
                    for mutation in sorted(ast.walk(func), key=lambda n: getattr(n, "lineno", 0)):
                        if (
                            isinstance(mutation, ast.Call)
                            and mutation.lineno < node.lineno
                            and isinstance(mutation.func, ast.Attribute)
                            and isinstance(mutation.func.value, ast.Name)
                            and mutation.func.value.id == argv_name
                        ):
                            if mutation.func.attr == "extend":
                                assert isinstance(mutation.args[0], ast.List), ast.unparse(mutation)
                                elements.extend(mutation.args[0].elts)
                            elif mutation.func.attr == "append":
                                elements.append(mutation.args[0])
                else:
                    assert isinstance(argv, ast.List), ast.unparse(node)
                    elements = argv.elts
                flags = set()
                for element in elements[1:]:
                    if isinstance(element, ast.Constant) and isinstance(element.value, str):
                        if element.value == "--":
                            break
                        if element.value.startswith("--"):
                            flags.add(element.value.split("=", 1)[0])
                subcommand = ast.literal_eval(elements[0])
                if subcommand == "hook":
                    subcommand += " " + ast.literal_eval(elements[1])
                commands.append((subcommand, flags))
    return commands


def _assert_plugin_cli_contract(source: str) -> None:
    for subcommand, flags in _plugin_commands(source):
        group, _, name = subcommand.rpartition(" ")
        commands = cli.commands[group].commands if group else cli.commands
        assert name in commands, subcommand
        options = {
            option
            for param in commands[name].params
            if isinstance(param, Option)
            for option in param.opts + param.secondary_opts
        }
        assert flags <= options, f"{subcommand}: undefined flags {sorted(flags - options)}"


def test_plugin_only_runs_registered_poppy_subcommands_and_flags(tmp_path: Path) -> None:
    install_for_hermes(hermes_home=tmp_path)
    source = (tmp_path / "plugins" / "poppy" / "__init__.py").read_text()
    subcommands = [subcommand for subcommand, _ in _plugin_commands(source)]
    assert {"recall", "remember", "forget", "stats", "hook hermes-prepare", "hook hermes-store"} <= set(subcommands)
    _assert_plugin_cli_contract(source)


@pytest.mark.parametrize(
    "body",
    [
        '_run_poppy(["recall", "--bogus", "query"])',
        'cmd = ["recall"]\n    if project:\n        cmd.extend(["--bogus", "value"])\n    _run_poppy(cmd)',
        'cmd = ["recall"]\n    cmd.append("--bogus=value")\n    _run_poppy(cmd)',
        '_run_poppy(["recall", "--yes", "query"])',
    ],
)
def test_plugin_cli_contract_rejects_undefined_flags(body: str) -> None:
    with pytest.raises(AssertionError, match="recall: undefined flags"):
        _assert_plugin_cli_contract(f"def tool():\n    {body}\n")


def test_plugin_cli_contract_ignores_content_after_separator() -> None:
    _assert_plugin_cli_contract('def tool():\n    _run_poppy(["recall", "--", "--bogus"])\n')


def test_setup_command_promises_only_what_the_plugin_does(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import poppy.cli.main as cli_main
    import poppy.setup.hermes as hermes_setup

    real_install = hermes_setup.install_for_hermes
    monkeypatch.setattr(hermes_setup, "install_for_hermes", lambda **kw: real_install(hermes_home=tmp_path, **kw))
    monkeypatch.setattr(cli_main, "_record_agent_setup", lambda client: None)
    result = CliRunner().invoke(cli, ["setup", "hermes-agent"])
    assert result.exit_code == 0, result.output
    assert "recall relevant memories before each turn" in result.output
    assert "consolidate" not in result.output
