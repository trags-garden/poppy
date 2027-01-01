"""Install Poppy into Claude Code (and other MCP clients).

Reference patterns surveyed:
  - omega-memory: --client flag, fast-hook + daemon, managed CLAUDE.md block
  - claude-mem: SessionStart/UserPromptSubmit/PostToolUse/Stop/SessionEnd hooks
  - byterover: MCP / hook / skill modes

Poppy MVP wires:
  - MCP server registration (all clients)
  - SessionStart hook (claude-code) — surfaces project memories
  - Stop hook (claude-code) — silent placeholder, ready for future LLM consolidation
  - Managed CLAUDE.md block (claude-code) — tool discovery for the agent
"""

import contextlib
import ctypes
import errno
import functools
import json
import locale
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import MutableMapping
from pathlib import Path

import click
import tomlkit
from tomlkit.exceptions import TOMLKitError

from poppy.errors import PoppyError
from poppy.setup import store_environment

CLAUDE_MD_BEGIN = "<!-- POPPY:BEGIN -->"
CLAUDE_MD_END = "<!-- POPPY:END -->"

CLAUDE_MD_BODY = """## Poppy memory

You have access to Poppy, a developer memory store. Use it to remember non-obvious
decisions, preferences, and lessons across sessions.

**When to call `remember`:**
- The user states a preference ("we always use X", "don't do Y").
- A non-obvious decision is made (architecture choice, library pick, tradeoff resolved).
- A lesson is learned (something failed and we now know why).

**When to call `recall_index` then `recall_full`:**
- Before suggesting an approach in an unfamiliar area, check if there's a prior decision.
- When the user references something from a past session.
- Use `recall_index` first (cheap, IDs + snippets), then `recall_full` only on the IDs
  that look relevant. Don't call `recall_full` on every result.

**Tool surface:**
- `remember(content, memory_type, project)`: store a single memory.
- `recall_index(query, project, limit)`: IDs and snippets only. Searches the current
  project unless you name another or set `all_projects`, for when the user asks for it.
- `recall_full(ids)`: fetch full content for a batch of IDs.
- `recall(query, project, limit)`: convenience, index and full in one call (use sparingly).
- `consolidate(session_summary, facts, project)`: store learnings at session end.
- `context(project, limit)`: most recent memories for a project.
- `forget(id)`: delete a memory.

`memory_type` is one of: `fact`, `decision`, `preference`, `lesson`, `summary`."""


# Backfill prompt — paste into a Claude conversation that has the poppy MCP
# server active. Claude reads its own stored memories and writes each entry
# back through Poppy's remember() tool, deduping via recall_index first.
CLAUDE_IMPORT_PROMPT = """\
Export all of my stored memories and any context you've learned about me from past conversations, AND ingest each entry into Poppy as you go. Preserve my words verbatim where possible, especially for instructions and preferences.

## Categories (output in this order):
1. **Instructions**: Rules I've explicitly asked you to follow going forward: tone, format, style, "always do X", "never do Y", and corrections to your behavior. Only include rules from stored memories, not from conversations.
2. **Identity**: Name, age, location, education, family, relationships, languages, and personal interests.
3. **Career**: Current and past roles, companies, and general skill areas.
4. **Projects**: Projects I meaningfully built or committed to. Ideally ONE entry per project. Include what it does, current status, and any key decisions. Use the project name or a short descriptor as the first words of the entry.
5. **Preferences**: Opinions, tastes, and working-style preferences that apply broadly.

## Poppy ingestion (do this for every entry):
For each entry you produce, call `remember(content, memory_type, project)` with:
- **content**: the verbatim entry text (without the date prefix; store the date inside the content if relevant, e.g. "As of 2026-03-14, ...").
- **memory_type**: map by category:
  - Instructions → `preference`
  - Identity → `fact`
  - Career → `fact`
  - Projects → `decision` if it captures a build/architecture choice; otherwise `fact`. If a project entry contains a clear lesson learned, store it separately as `lesson`.
  - Preferences → `preference`
- **project**: scope to a project slug when the entry is project-specific. Use no project (global) for Identity, broad Preferences, and cross-cutting Instructions.

Before storing, call `recall_index` with a short query derived from the entry to check for duplicates. If a near-duplicate exists, skip the `remember` call and note "[skipped: duplicate of <id>]" next to that line in the export. Do NOT call `recall_full` unless the snippet is ambiguous.

If a single export entry naturally splits into multiple atomic memories (e.g. a project entry containing both a decision and a lesson), store them as separate `remember` calls and list each on its own line in the export.

## Format:
Use section headers for each category. Within each category, list one entry per line, sorted by oldest date first. Format each line as:
[YYYY-MM-DD] - Entry content here. → stored as <memory_type> in <project|global> [id: <returned-id>]
If no date is known, use [unknown] instead.
If skipped as duplicate: [YYYY-MM-DD] - Entry content here. → [skipped: duplicate of <id>]

## Output:
- Wrap the entire export in a single code block for easy copying.
- After the code block, report:
  - Total entries processed, broken down by category and memory_type.
  - Number of duplicates skipped.
  - Whether this is the complete set or if more remain.
  - Any entries you were uncertain how to categorize or scope, so I can review."""


def get_claude_config_dir() -> Path:
    env_dir = os.environ.get("CLAUDE_CONFIG_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".claude"


def get_poppy_executable(*, resolve_symlinks: bool = True) -> str:
    found = shutil.which("poppy")
    if found:
        path = Path(found)
        return str(path.resolve() if resolve_symlinks else path.absolute())

    sibling = Path(sys.executable).parent / "poppy"
    if sibling.is_file():
        return str(sibling.resolve() if resolve_symlinks else sibling.absolute())

    return "poppy"


def _copilot_home() -> Path:
    override = os.environ.get("COPILOT_HOME")
    return Path(override) if override else Path.home() / ".copilot"


def _pi_agent_dir() -> Path:
    override = os.environ.get("PI_CODING_AGENT_DIR")
    return Path(override) if override else Path.home() / ".pi" / "agent"


def get_codex_home() -> Path:
    """Return Codex's config/data directory, honoring ``CODEX_HOME``."""
    override = os.environ.get("CODEX_HOME")
    return Path(override) if override else Path.home() / ".codex"


def get_cursor_home() -> Path:
    """Return Cursor's global config directory, honoring ``CURSOR_HOME``."""
    override = os.environ.get("CURSOR_HOME")
    return Path(override) if override else Path.home() / ".cursor"


# ---------------------------------------------------------------------------
# Client config locations
# ---------------------------------------------------------------------------


def get_claude_desktop_config_path() -> Path:
    """Resolve the Claude desktop app's `claude_desktop_config.json`.

    Honors `POPPY_CLAUDE_DESKTOP_CONFIG` for tests and unusual setups. Falls
    back to the platform default — macOS Application Support, Windows %APPDATA%,
    Linux XDG config. The first-party Linux (apt) build is an Electron app with
    productName "Claude" and no unconditional userData relocation (verified
    against the shipped claude-desktop 1.22209.0 .deb: userData moves only via
    the app's own `CLAUDE_USER_DATA_DIR` escape hatch or managed enterprise
    setup), so its config directory is `$XDG_CONFIG_HOME/Claude/`, default
    `~/.config/Claude/`.
    """
    override = os.environ.get("POPPY_CLAUDE_DESKTOP_CONFIG")
    if override:
        return Path(override)
    home = Path.home()
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else home / "AppData" / "Roaming"
        return base / "Claude" / "claude_desktop_config.json"
    if sys.platform == "linux":
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else home / ".config"
        return base / "Claude" / "claude_desktop_config.json"
    return home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"


def get_claude_desktop_msix_config_path() -> Path | None:
    """Return Claude Desktop's MSIX-virtualized config path when installed."""
    local_appdata = os.environ.get("LOCALAPPDATA")
    if not local_appdata:
        return None

    packages_dir = Path(local_appdata) / "Packages"
    for config_dir in sorted(packages_dir.glob("Claude_*/LocalCache/Roaming/Claude")):
        if config_dir.is_dir():
            return config_dir / "claude_desktop_config.json"
    return None


def get_vscode_mcp_config_path() -> Path:
    """Resolve VS Code's user-profile MCP configuration file."""
    override = os.environ.get("POPPY_VSCODE_MCP_CONFIG")
    if override:
        return Path(override)
    home = Path.home()
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else home / "AppData" / "Roaming"
        return base / "Code" / "User" / "mcp.json"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "Code" / "User" / "mcp.json"
    return home / ".config" / "Code" / "User" / "mcp.json"


def _client_settings_path(client: str, claude_dir: Path) -> Path:
    """Return the client's MCP registration file.

    Client-specific directory overrides are honored, including ``COPILOT_HOME``
    for Copilot CLI and ``PI_CODING_AGENT_DIR`` for Pi.
    """
    home = Path.home()
    if client == "claude-code":
        # CLAUDE_CONFIG_DIR moves .claude.json inside the config directory,
        # even when that directory is named .claude. Without the override,
        # ~/.claude.json is a sibling of ~/.claude; settings.json holds hooks.
        if not os.environ.get("CLAUDE_CONFIG_DIR") and claude_dir.name == ".claude":
            return claude_dir.parent / ".claude.json"
        return claude_dir / ".claude.json"
    if client == "claude-desktop":
        return get_claude_desktop_config_path()
    if client == "cursor":
        return get_cursor_home() / "mcp.json"
    if client == "vscode":
        return get_vscode_mcp_config_path()
    if client == "windsurf":
        return home / ".codeium" / "windsurf" / "mcp_config.json"
    if client == "codex":
        return get_codex_home() / "config.toml"
    if client == "copilot-cli":
        return _copilot_home() / "mcp-config.json"
    if client == "pi":
        # Pi reads MCP servers via the pi-mcp-adapter extension. Precedence per
        # the adapter docs: ~/.config/mcp/mcp.json → ~/.pi/agent/mcp.json →
        # ./.mcp.json → ./.pi/mcp.json. We write to the Pi-global location so
        # the registration travels with the user, not the project.
        return _pi_agent_dir() / "mcp.json"
    if client == "gemini":
        return home / ".gemini" / "settings.json"
    raise ValueError(f"Unknown client: {client}")


class CorruptConfigError(PoppyError):
    """A client config file is unparseable or structurally invalid.

    Raised (in strict mode) instead of silently returning `{}`, so a write path
    that would overwrite the whole file aborts rather than truncating a config
    that was merely malformed.
    """


def _read_json(path: Path, *, strict: bool = False) -> dict:
    # NOTE: OSError (an unreadable file) deliberately propagates here. This reader
    # backs WRITE paths (`_install_hook` reads then `_write_json`s the result), so
    # swallowing an unreadable file and returning {} would truncate the user's
    # real config on the next write (data loss). Read-only callers
    # that must tolerate an unreadable config (doctor) catch OSError themselves.
    if strict:
        # Surface a symlink the writer cannot follow before any file changes.
        _resolve_write_target(path)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            if strict:
                raise CorruptConfigError(
                    f"Refusing to overwrite unparseable config at {path}. Fix or remove it, then re-run `poppy setup`."
                ) from exc
            return {}
    return {}


def _write_json(path: Path, data: dict, *, target: Path) -> None:
    _write_text(path, json.dumps(data, indent=2), target=target)


def _resolve_write_target(path: Path) -> Path:
    """Return the file a write to ``path`` must change.

    Users who manage client configs with a dotfiles tool (stow, chezmoi, yadm)
    keep them as symlinks. ``os.replace`` onto the link would swap the link for
    a plain file and silently detach the config, so writes go to the link's
    final target instead (relative and chained links included). A link that
    does not lead to an existing, writable file is refused: guessing where a
    dangling link "should" point can overwrite an unrelated file.
    """
    if not path.is_symlink():
        return path
    try:
        target = Path(os.path.realpath(path, strict=True))
        # realpath collapses ".." textually; only trust the result when it is
        # the same file the operating system opens through the link.
        same_file = os.path.samefile(path, target)
    except FileNotFoundError as exc:
        try:
            pointee = os.readlink(path)
        except OSError:
            pointee = "unknown"
        raise CorruptConfigError(
            f"Refusing to write through symlink at {path}: the file it points to ({pointee}) does not exist. "
            "Create that file (containing `{}` for a JSON config, or empty for other files) or remove the link, "
            "then re-run `poppy setup`."
        ) from exc
    except OSError as exc:
        raise CorruptConfigError(
            f"Refusing to write through symlink at {path}: its target cannot be opened ({exc.strerror}). "
            "Fix or remove the link, then re-run `poppy setup`."
        ) from exc
    if not same_file:
        raise CorruptConfigError(
            f"Refusing to write through symlink at {path}: it does not resolve to {target}. "
            "Fix or remove the link, then re-run `poppy setup`."
        )
    if not os.path.isfile(target):
        raise CorruptConfigError(
            f"Refusing to write through symlink at {path}: {target} is not a regular file. "
            "Fix or remove the link, then re-run `poppy setup`."
        )
    if not os.access(target, os.W_OK):
        raise CorruptConfigError(
            f"Refusing to write through symlink at {path}: {target} is not writable. "
            "Make it writable or remove the link, then re-run `poppy setup`."
        )
    return target


def _check_write_target(path: Path, target: Path) -> Path:
    """Resolve ``path`` again and refuse if it no longer leads to ``target``."""
    resolved = _resolve_write_target(path)
    if resolved != target:
        raise CorruptConfigError(
            f"Refusing to write {path}: it was repointed from {target} to {resolved} "
            "while `poppy setup` was running. Re-run `poppy setup`."
        )
    return resolved


def _contains_daemon_token(content: str) -> bool:
    """Report whether ``content`` carries Poppy's own daemon credential.

    Keyed on the structure that is actually written: Poppy's MCP entry holding
    an ``Authorization`` header, under whichever server key the client uses
    (``mcpServers`` for most, ``servers`` for VS Code, ``mcp_servers`` for the
    Codex TOML config). Matching the parsed entry rather than searching the raw
    text keeps token-free configs on their existing permissions, which a
    substring guess would not.
    """
    try:
        settings = json.loads(content)
    except json.JSONDecodeError:
        try:
            settings = tomlkit.parse(content)
        except TOMLKitError:
            return False
    if not isinstance(settings, MutableMapping):
        return False
    for key in ("mcpServers", "servers", "mcp_servers"):
        servers = settings.get(key)
        if not isinstance(servers, MutableMapping):
            continue
        entry = servers.get("poppy")
        if isinstance(entry, MutableMapping) and _authorization_header_from_mcp_entry(entry):
            return True
    return False


def _set_mode(fd: int, mode: int, path: Path) -> None:
    """Apply ``mode`` to an open file, or abort with a message worth reading.

    Every caller sets the mode before writing, so a failure here means nothing
    has been written yet. ``CorruptConfigError`` is what the CLI already turns
    into a plain error, so a permission problem reads as an explanation rather
    than a traceback.
    """
    try:
        os.fchmod(fd, mode)
    except (AttributeError, OSError) as exc:
        reason = getattr(exc, "strerror", None) or str(exc)
        raise CorruptConfigError(
            f"Refusing to write {path}: its permissions could not be set to {oct(mode)} ({reason}). "
            "Check the file's ownership, then re-run `poppy setup`."
        ) from exc


def _restrict_to_owner(fd: int, path: Path) -> bool:
    """Narrow an existing, already-open file to owner-only, or refuse to write to it.

    Called before the first byte of token-bearing content reaches the file, so
    a failure here means nothing sensitive has been written yet and the write
    can still be abandoned. Changing a file's mode requires owning it, which
    being merely able to write it (through a group, say) does not grant.

    A file another user owns is refused even when it is already 0600: that
    user can read it, and the token opens this user's daemon. The ACL goes
    before the mode changes, so a refusal leaves the file exactly as it was.
    Returns whether an ACL was removed.
    """
    try:
        owner = os.fstat(fd).st_uid
    except OSError as exc:
        raise CorruptConfigError(
            f"Refusing to write the Poppy daemon token to {path}: its owner could not be checked "
            f"({exc.strerror or exc}). Nothing was written."
        ) from exc
    if hasattr(os, "geteuid") and owner != os.geteuid():
        raise CorruptConfigError(
            f"Refusing to write the Poppy daemon token to {path}: it is owned by another user "
            f"(uid {owner}), who could read the token. Take ownership of the file, or re-run "
            "`poppy setup` without `--daemon`."
        )
    try:
        removed_acl = _clear_acl(fd)
    except OSError as exc:
        reason = getattr(exc, "strerror", None) or str(exc)
        raise CorruptConfigError(
            f"Refusing to write the Poppy daemon token to {path}: {reason}. That list may let other "
            "users read the file, so nothing was written. Remove it with `chmod -N`, or re-run "
            "`poppy setup` without `--daemon`."
        ) from exc
    try:
        os.fchmod(fd, 0o600)
    except (AttributeError, OSError) as exc:
        reason = getattr(exc, "strerror", None) or str(exc)
        raise CorruptConfigError(
            f"Refusing to write the Poppy daemon token to {path}: its permissions could not be "
            f"narrowed to owner-only ({reason}), so another user on this machine could read the "
            "token. Take ownership of the file, or re-run `poppy setup` without `--daemon`."
        ) from exc
    return removed_acl


@contextlib.contextmanager
def _private_new_file(final: Path):
    """Yield ``(fd, path)`` for a new empty 0600 file no other user has ever been able to open.

    For bytes that include the daemon token. A file created straight in the
    target's folder picks up any ACL that folder passes on to new files
    (macOS), and another user could open it in the moment before that ACL is
    removed. Removing an ACL does not take back a descriptor already open, so
    that user would then read the token as it is written.

    So the file is made in a fresh folder beside ``final`` instead: mode 0700,
    with any inherited ACL removed BEFORE anything is created in it, so the
    file inherits nothing and is private from its first moment. Someone who
    opened the folder itself early gains nothing: looking up or opening a file
    inside it is checked against the permissions in force at that time. The
    caller writes, then moves the file onto ``final`` with ``_publish``; the
    folder is on the same filesystem, so the move is atomic. The folder and anything left in
    it are removed on exit.
    """
    staging = Path(tempfile.mkdtemp(dir=final.parent, prefix=f".{final.name}.poppy-stage-"))
    tmp = staging / final.name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        try:
            if os.open in os.supports_dir_fd:
                # Work through the folder's descriptor, so the file lands in the
                # folder whose ACL was just removed even if its name is moved.
                dir_fd = os.open(staging, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
                try:
                    _clear_acl(dir_fd)
                    fd = os.open(tmp.name, flags, 0o600, dir_fd=dir_fd)
                finally:
                    os.close(dir_fd)
            else:
                # No folder descriptors (Windows), and no macOS ACL to clear.
                fd = os.open(tmp, flags, 0o600)
        except OSError as exc:
            reason = getattr(exc, "strerror", None) or str(exc)
            raise CorruptConfigError(
                f"Refusing to write the Poppy daemon token to {final}: a private temporary file could not "
                f"be made beside it ({reason}). Nothing was written."
            ) from exc
        try:
            # The umask may have taken bits off the 0600 asked for above.
            _set_mode(fd, 0o600, final)
        except BaseException:
            os.close(fd)
            raise
        yield fd, tmp
    finally:
        tmp.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            staging.rmdir()


# Absolute path, so a different `chmod` earlier on PATH is never run.
_MACOS_CHMOD = "/bin/chmod"
# ACL_TYPE_EXTENDED in <sys/acl.h>: the kind of ACL macOS files carry.
_ACL_TYPE_EXTENDED = 0x00000100


@functools.cache
def _macos_acl_api():
    """The macOS C library's ACL readers, or ``None`` where they cannot be loaded."""
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        libc.acl_get_fd_np.restype = ctypes.c_void_p
        libc.acl_get_fd_np.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.acl_get_link_np.restype = ctypes.c_void_p
        libc.acl_get_link_np.argtypes = [ctypes.c_char_p, ctypes.c_int]
        libc.acl_get_entry.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        libc.acl_free.argtypes = [ctypes.c_void_p]
    except (OSError, AttributeError):
        return None
    return libc


def _has_acl(target: int | Path) -> bool | None:
    """Whether an open file (by descriptor) or a path carries a macOS ACL entry.

    ``None`` means it could not be told. A volume that cannot hold ACLs (FAT,
    exFAT) reports none. A path is checked without following a symlink there.
    """
    if sys.platform != "darwin":
        return False
    libc = _macos_acl_api()
    if libc is None:
        return None
    if isinstance(target, int):
        acl = libc.acl_get_fd_np(target, _ACL_TYPE_EXTENDED)
    else:
        acl = libc.acl_get_link_np(os.fsencode(target), _ACL_TYPE_EXTENDED)
    if not acl:
        return False if ctypes.get_errno() == errno.ENOENT else None
    try:
        entry = ctypes.c_void_p()
        # 0 = ACL_FIRST_ENTRY; an empty list grants nothing.
        return libc.acl_get_entry(acl, 0, ctypes.byref(entry)) == 0
    finally:
        libc.acl_free(acl)


def _clear_acl(fd: int) -> bool:
    """Remove any macOS access control list from an open file or folder.

    On macOS an ACL entry (often inherited from the folder) can grant other
    users read access that mode 0600 does not take away, so owner-only is only
    true once the ACL is gone. The standard library cannot edit ACLs, so this
    runs the system ``chmod -N`` on the open file itself, which keeps it on the
    file already opened rather than whatever the name points to now. If that
    cannot be done the error is raised, so callers refuse rather than claim
    owner-only, unless the file is seen to carry no ACL anyway (a volume that
    cannot hold ACLs makes ``chmod -N`` fail). Linux needs nothing here:
    ``chmod`` narrows a POSIX ACL's mask, so mode 0600 already shuts out every
    other user.

    Returns whether an ACL was removed, or may have been (presence unknown). This only stops new opens: a
    descriptor another user already holds keeps working.
    """
    if sys.platform != "darwin":
        return False
    present = _has_acl(fd)
    try:
        result = subprocess.run(
            [_MACOS_CHMOD, "-N", f"/dev/fd/{fd}"],
            pass_fds=(fd,),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise OSError(f"could not run {_MACOS_CHMOD} to remove its access control list: {exc}") from exc
    if result.returncode != 0:
        if present is False:
            # Nothing to remove, as on a volume that cannot hold ACLs.
            return False
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        raise OSError(f"could not remove its access control list: {detail}")
    return present is not False


def _was_readable_by_others(mode: int, *, had_acl: bool) -> bool:
    """Whether a file's earlier mode or ACL may have let another user open it for reading."""
    return bool(mode & 0o044) or had_acl


def _report_tightened(
    path: Path, *, reason: str = "it now holds the daemon token", mode_changed: bool = True, caveat: str = ""
) -> None:
    """Tell the user a file's permissions changed, on stderr.

    Stderr keeps this off the stdout stream that `poppy serve` reserves for the
    MCP protocol, matching how the rest of Poppy reports side notes. A file
    that was readable by others before cannot be made private after the fact
    for anyone who already had it open, so ``caveat`` says what is still open.
    """
    if mode_changed:
        message = f"Tightened permissions on {path} to owner-only (0600) because {reason}."
    else:
        message = f"Removed an access control list from {path} because {reason}."
    click.echo(f"{message} {caveat}".rstrip(), err=True)


def _write_text(path: Path, content: str, *, target: Path) -> None:
    """Write a client config without detaching a symlinked one.

    ``target`` is the file the caller resolved ``path`` to when it read the
    config. If ``path`` now resolves elsewhere (a symlink was retargeted in
    between), the write is refused. This is a best-effort guard: a retarget in
    the moment between the last check and the write is not detected.

    A regular file is replaced atomically through a same-directory temporary
    file. A symlinked config is rewritten in place instead; see
    ``_write_in_place``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    contains_token = _contains_daemon_token(content)
    # Backups beside this config may still hold a token from an older setup,
    # and that token is usually the one still in use. Sweep them on every
    # write, including the symlinked-config path below.
    _tighten_existing_backups(path)
    if _check_write_target(path, target) != path:
        _write_in_place(path, content, target=target, contains_token=contains_token)
        return
    existed = path.exists()
    previous_mode = stat.S_IMODE(path.stat().st_mode) if existed else 0o600
    mode = 0o600 if contains_token else previous_mode
    # Atomic write: render to a temp file on the same filesystem, then move it
    # onto the target so a crash mid-write can't leave a half-written config.
    # The token goes into a file no other user has ever been able to open; see
    # _private_new_file.
    if contains_token:
        with _private_new_file(path) as (fd, tmp):
            with os.fdopen(fd, "w") as fh:
                fh.write(content)
            _publish(tmp, path, replace=existed)
        if previous_mode != mode:
            _report_tightened(path)
        return
    # mkstemp creates a new 0600 file under an unpredictable name and refuses
    # an existing one, so a symlink planted beside the config cannot redirect
    # the write onto another file.
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.poppy-tmp-")
    tmp = Path(tmp_name)
    try:
        try:
            # Name the config rather than the temp file: the temp name is an
            # implementation detail the user cannot act on.
            _set_mode(fd, mode, path)
        except BaseException:
            os.close(fd)
            raise
        with os.fdopen(fd, "w") as fh:
            fh.write(content)
        _publish(tmp, path, replace=existed)
    finally:
        tmp.unlink(missing_ok=True)


def _publish(tmp: Path, dest: Path, *, replace: bool) -> None:
    """Move a finished temp file onto ``dest``, never writing through a link there.

    ``replace`` is for a name that held a regular file Poppy means to
    overwrite: the config itself, or a backup slot being reused. It is
    replaced by rename, which swaps the name and never follows it, so if a
    symlink is swapped in at that name in the moment after the caller checked
    it, the link itself is replaced and the file it points to is untouched.

    A name that was free when the caller checked it must still be free: the
    file is hard-linked into place, which fails if anything, a symlink
    included, has appeared there since, and setup refuses rather than remove
    something it did not create. A volume without hard links (FAT, exFAT)
    falls back to a rename after checking again, which narrows that window
    without closing it.
    """
    if not replace:
        try:
            os.link(tmp, dest)
        except FileExistsError:
            appeared = True
        except OSError:
            appeared = dest.exists() or dest.is_symlink()
        else:
            tmp.unlink(missing_ok=True)
            return
        if appeared:
            raise CorruptConfigError(
                f"Refusing to write {dest}: something appeared there while `poppy setup` was writing it, "
                "and setup does not replace a file or link it did not create. Check it, then re-run "
                "`poppy setup`."
            )
    os.replace(tmp, dest)


def _write_in_place(link: Path, content: str, *, target: Path, contains_token: bool = False) -> None:
    """Rewrite the existing file a symlinked config points to.

    Writing into the same file preserves its metadata and hard links, except
    that configs containing a daemon token require mode 0600. It creates
    nothing in the dotfiles directory. The trade-off is that this write is not
    atomic: a crash part-way can leave the target half-written. Right before
    each write, the target's current content is saved to ``.poppy-prev.bak``
    next to the link, so it can be restored from there; ``.pre-poppy.bak``
    keeps the content from before Poppy first changed the file.
    """
    if not link.with_name(link.name + CONFIG_BACKUP_SUFFIX).exists():
        _backup_once(link, CONFIG_BACKUP_SUFFIX)
    resolved = _check_write_target(link, target)
    _save_previous_content(link, resolved)
    try:
        # No O_CREAT: only an existing file is changed. No O_TRUNC: the file is
        # cut to the new length only after the new content is written.
        fd = os.open(resolved, os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise CorruptConfigError(
            f"Refusing to write through symlink at {link}: {resolved} cannot be opened for writing "
            f"({exc.strerror}). Fix or remove the link, then re-run `poppy setup`."
        ) from exc
    removed_acl = False
    try:
        previous_mode = stat.S_IMODE(os.fstat(fd).st_mode)
        tighten = contains_token and previous_mode != 0o600
        if contains_token:
            # Narrow the existing inode before any token byte reaches it. This
            # also runs for a file already at 0600, since another owner or an
            # ACL can still let someone else read it.
            removed_acl = _restrict_to_owner(fd, resolved)
        data = content.encode(locale.getpreferredencoding(False))
        # Pad shorter content with trailing whitespace up to the old size, so
        # the file never reads as new content followed by a stale old tail.
        padded = data.ljust(os.fstat(fd).st_size, b" ")
        view = memoryview(padded)
        while view:
            view = view[os.write(fd, view) :]
        os.ftruncate(fd, len(data))
        os.fsync(fd)
    finally:
        os.close(fd)
    if tighten or removed_acl:
        # Name the file that actually changed, not the link: a dotfiles tool may
        # track the mode of its own copy and revert it. The file must keep its
        # identity, so unlike a new file it cannot be made private from its
        # first moment: a reader another user opened while it was readable
        # keeps working, and the message says so rather than promise privacy.
        caveat = ""
        if _was_readable_by_others(previous_mode, had_acl=removed_acl):
            caveat = (
                "Other users may have been able to read this file before, and a program of theirs "
                "that already had it open can still read the token now in it."
            )
        _report_tightened(resolved, mode_changed=tighten, caveat=caveat)


def _save_previous_content(link: Path, resolved: Path) -> None:
    """Atomically copy ``resolved``'s current bytes to ``.poppy-prev.bak`` beside ``link``."""
    backup = link.with_name(link.name + PREVIOUS_CONTENT_BACKUP_SUFFIX)
    # As with the rotating slots, Poppy only writes a regular file here, so a
    # symlink was put there by someone else and is refused rather than replaced.
    if backup.is_symlink():
        raise CorruptConfigError(
            f"Refusing to write through symlink at {link}: {backup} is a symlink. Remove it, then re-run "
            "`poppy setup`. Nothing was changed."
        )
    try:
        existed = backup.exists()
        data = resolved.read_bytes()
        if _contains_daemon_token(data.decode(errors="replace")):
            with _private_new_file(backup) as (fd, tmp):
                _write_and_sync(fd, data)
                _publish(tmp, backup, replace=existed)
            return
        # mkstemp creates a unique 0600 file, so a planted name cannot redirect the copy.
        fd, tmp = tempfile.mkstemp(dir=link.parent, prefix=f".{backup.name}.")
        try:
            _write_and_sync(fd, data)
            _publish(Path(tmp), backup, replace=existed)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    except OSError as exc:
        reason = getattr(exc, "strerror", None) or str(exc)
        raise CorruptConfigError(
            f"Refusing to write through symlink at {link}: could not save its current content to {backup} "
            f"({reason}). Nothing was changed."
        ) from exc


def _write_and_sync(fd: int, data: bytes) -> None:
    """Write ``data`` to ``fd``, flush it to disk, and close the descriptor."""
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


# ---------------------------------------------------------------------------
# MCP registration
# ---------------------------------------------------------------------------


def _mcp_entry(source: str = "mcp", *, daemon: bool = False, port: int = 7679, token: str | None = None) -> dict:
    if daemon:
        if token is None:
            raise ValueError("Daemon MCP registration requires a bearer token.")
        url_key = "httpUrl" if source == "gemini" else "url"
        entry = {
            url_key: f"http://127.0.0.1:{port}/mcp",
            "headers": {"Authorization": f"Bearer {token}"},
        }
        if source not in {"cursor", "gemini"}:
            entry = {"type": "http", **entry}
        return entry
    # Tag memories from this server with the client name (e.g. "claude-code")
    # rather than the generic "mcp", so the source is meaningful when browsing.
    entry = {
        "command": get_poppy_executable(resolve_symlinks=False),
        "args": ["serve", "--source", source],
    }
    if source != "gemini":
        entry["type"] = "stdio"
    if env := store_environment():
        entry["env"] = env
    return entry


# One backup suffix for every client. Each client's config path is distinct, so
# appending the same suffix never collides across clients.
CONFIG_BACKUP_SUFFIX = ".pre-poppy.bak"
# Back-compat alias for callers/tests that reference the old desktop-only name.
CLAUDE_DESKTOP_BACKUP_SUFFIX = CONFIG_BACKUP_SUFFIX
# Copy of a symlinked config's content taken right before each in-place write.
PREVIOUS_CONTENT_BACKUP_SUFFIX = ".poppy-prev.bak"


def _rotating_backup_slots(path: Path, suffix: str) -> list[Path]:
    """Every rotation slot name for ``path`` and ``suffix``, in fill order."""
    slots = [path.with_name(path.name + suffix)]
    slots.extend(path.with_name(f"{path.name}{suffix}-{index}") for index in range(1, 10))
    return slots


def _tighten_existing_backups(path: Path) -> None:
    """Narrow older backups beside ``path`` that still hold a daemon token.

    Earlier versions gave a backup the same permissions as the config it came
    from, so a backup taken from a group- or world-readable config kept that
    mode. The token inside is usually still the live one, and it opens the
    daemon just as well from a backup as from the config, so protecting only
    new writes would leave the original problem in place.

    Best effort by design: a slot that cannot be narrowed is reported and
    skipped rather than failing a setup that is otherwise fine. Symlinked
    slots are left alone, since Poppy only ever writes regular files there and
    following one would change a file chosen by someone else.
    """
    slots = _rotating_backup_slots(path, CONFIG_BACKUP_SUFFIX)
    slots.append(path.with_name(path.name + PREVIOUS_CONTENT_BACKUP_SUFFIX))
    for slot in slots:
        content = None
        mode = None
        removed_acl = False
        try:
            if slot.is_symlink() or not slot.is_file():
                continue
            # Check the mode before reading: the common case is a slot that is
            # already private, and that costs one stat instead of a full read.
            # On macOS a 0600 slot can still carry an ACL, which is checked
            # without reading the file.
            mode = stat.S_IMODE(slot.stat().st_mode)
            if mode == 0o600 and _has_acl(slot) is False:
                continue
            content = slot.read_text(errors="replace")
            if not _contains_daemon_token(content):
                continue
            try:
                fd = os.open(slot, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            except OSError as exc:
                if exc.errno != errno.ELOOP:
                    raise
                click.echo(
                    f"Refusing to back up {path}: the backup slot {slot} is a symlink. Remove it, then re-run `poppy setup`.",
                    err=True,
                )
                continue
            try:
                if mode != 0o600:
                    os.fchmod(fd, 0o600)
                removed_acl = _clear_acl(fd)
            finally:
                os.close(fd)
        except OSError as exc:
            reason = getattr(exc, "strerror", None) or str(exc)
            if content is None:
                # Never read, so whether it holds a token is unknown. Only warn
                # that others may read it when its mode or an ACL says so.
                message = f"Could not check the older backup {slot} for a daemon token ({reason})."
                if mode is not None and _was_readable_by_others(mode, had_acl=bool(_has_acl(slot))):
                    message += " If it holds one, other users on this machine may be able to read it."
                click.echo(message, err=True)
                continue
            click.echo(
                f"Could not narrow permissions on the older backup {slot} ({reason}). "
                "It holds a daemon token that other users on this machine may be able to read.",
                err=True,
            )
            continue
        if mode != 0o600 or removed_acl:
            caveat = ""
            if _was_readable_by_others(mode, had_acl=removed_acl):
                # Narrowing it now does not undo earlier exposure.
                caveat = "Other users may have been able to read it before, so that token may already have been read."
            _report_tightened(
                slot,
                reason="this earlier backup holds a daemon token",
                mode_changed=mode != 0o600,
                caveat=caveat,
            )


def _backup_once(path: Path, suffix: str) -> Path | None:
    """Copy ``path`` to the first free bounded rotating backup slot.

    Slots are ``suffix``, ``suffix-1``, through ``suffix-9``. Once all slots
    exist, the highest slot is reused so a new malformed file never destroys
    the only recoverable copy. Returns the written path, or ``None`` when the
    source does not exist.
    """
    if not path.exists():
        return None
    mode = stat.S_IMODE(path.stat().st_mode)
    backups = _rotating_backup_slots(path, suffix)
    backup = next((candidate for candidate in backups if not candidate.exists()), backups[-1])
    data = path.read_bytes()
    # Backing up a config that already holds the daemon token copies the token
    # too, so that backup stays owner-only rather than inheriting the source's
    # wider mode. Repeated setups rotate through the slots, so this is the
    # normal path once a client has been set up with the daemon before.
    contains_token = _contains_daemon_token(data.decode(errors="replace"))
    if contains_token:
        mode = 0o600
    # Poppy only ever writes regular files at a slot, so a symlink there was
    # planted by someone else and is refused rather than replaced.
    if backup.is_symlink():
        raise CorruptConfigError(
            f"Refusing to back up {path}: the backup slot {backup} is a symlink. Remove it, then re-run `poppy setup`."
        )
    # Copy into a fresh temp file and move it onto the slot last: a reused
    # slot keeps its old copy until every check that can refuse has passed,
    # and the move replaces the slot's name rather than writing through it, so
    # neither a symlink nor a hard link at the slot can redirect the copy. A
    # free slot must still be free then; see _publish.
    reuse = backup.exists()
    if contains_token:
        with _private_new_file(backup) as (fd, tmp):
            with os.fdopen(fd, "wb") as out:
                out.write(data)
            _publish(tmp, backup, replace=reuse)
        return backup
    # Lock the temp file to 0600 BEFORE writing any bytes, applying the final
    # mode only afterwards: the bytes may still be credentials of another kind,
    # so the write itself must never happen at a mode other users can read.
    fh = tempfile.NamedTemporaryFile(dir=backup.parent, prefix=f".{backup.name}.", delete=False)
    tmp = Path(fh.name)
    try:
        with fh:
            _set_mode(fh.fileno(), 0o600, backup)
            fh.write(data)
            fh.flush()
            try:
                os.fchmod(fh.fileno(), mode)
            except OSError:
                # This second call only widens the backup back to the source's
                # own mode. Leaving it at 0600 is the safe outcome, so it is not
                # worth failing a setup over.
                pass
        _publish(tmp, backup, replace=reuse)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return backup


def _read_codex_toml(path: Path, *, strict: bool = False):
    if strict:
        _resolve_write_target(path)
    if path.exists():
        try:
            return tomlkit.parse(path.read_text())
        except (OSError, TOMLKitError, UnicodeDecodeError) as exc:
            if strict:
                raise CorruptConfigError(
                    f"Refusing to overwrite unparseable config at {path}. Fix or remove it, then re-run `poppy setup`."
                ) from exc
    return tomlkit.document()


def _install_codex_mcp_config(
    *, daemon: bool = False, daemon_port: int = 7679, daemon_token: str | None = None
) -> tuple[Path, Path | None, Path | None]:
    """Install Codex MCP config and remove Poppy's obsolete JSON registration."""
    config_path = _client_settings_path("codex", get_claude_config_dir())
    legacy_path = config_path.with_suffix(".json")

    # Validate every existing user-owned config before modifying either file.
    config_target = _resolve_write_target(config_path)
    legacy_target = _resolve_write_target(legacy_path)
    settings = _read_codex_toml(config_target, strict=True)
    legacy = _read_json(legacy_target, strict=True)

    mcp_servers = settings.get("mcp_servers")
    if mcp_servers is None:
        mcp_servers = tomlkit.table()
        settings["mcp_servers"] = mcp_servers
    if not isinstance(mcp_servers, MutableMapping):
        raise CorruptConfigError(
            f"Refusing to overwrite invalid mcp_servers config at {config_path}. "
            "Fix or remove it, then re-run `poppy setup`."
        )

    poppy = tomlkit.table()
    if daemon:
        if daemon_token is None:
            raise ValueError("Daemon MCP registration requires a bearer token.")
        poppy["url"] = f"http://127.0.0.1:{daemon_port}/mcp"
        headers = tomlkit.inline_table()
        headers["Authorization"] = f"Bearer {daemon_token}"
        poppy["http_headers"] = headers
    else:
        poppy["command"] = get_poppy_executable(resolve_symlinks=False)
        poppy["args"] = ["serve", "--source", "codex"]
        if env := store_environment():
            poppy["env"] = env
    mcp_servers["poppy"] = poppy

    backup = _backup_once(config_path, CONFIG_BACKUP_SUFFIX)
    _write_text(config_path, tomlkit.dumps(settings), target=config_target)

    migrated = None
    legacy_servers = legacy.get("mcpServers")
    if isinstance(legacy_servers, dict) and "poppy" in legacy_servers:
        del legacy_servers["poppy"]
        _write_json(legacy_path, legacy, target=legacy_target)
        migrated = legacy_path

    return config_path, backup, migrated


def _install_json_mcp_config(
    settings_path: Path,
    client: str,
    *,
    daemon: bool = False,
    daemon_port: int = 7679,
    daemon_token: str | None = None,
    backup_existing: bool = True,
) -> Path:
    # Read strict first: abort on a corrupt existing config before we touch it,
    # rather than truncating the user's file to a 3-key stub.
    target = _resolve_write_target(settings_path)
    settings = _read_json(target, strict=True)
    # Back up any existing config before the first overwrite, for every client.
    if backup_existing:
        _backup_once(settings_path, CONFIG_BACKUP_SUFFIX)

    servers_key = "servers" if client == "vscode" else "mcpServers"
    settings.setdefault(servers_key, {})
    settings[servers_key]["poppy"] = _mcp_entry(
        source=client,
        daemon=daemon,
        port=daemon_port,
        token=daemon_token,
    )

    _write_json(settings_path, settings, target=target)
    return settings_path


def install_mcp_config(
    claude_config_dir: Path | None = None,
    client: str = "claude-code",
    *,
    daemon: bool = False,
    daemon_port: int = 7679,
    daemon_token: str | None = None,
) -> Path:
    """Register the Poppy MCP server in the chosen client."""
    if client == "codex":
        config_path, _, _ = _install_codex_mcp_config(
            daemon=daemon,
            daemon_port=daemon_port,
            daemon_token=daemon_token,
        )
        return config_path

    claude_dir = claude_config_dir or get_claude_config_dir()
    return _install_json_mcp_config(
        _client_settings_path(client, claude_dir),
        client,
        daemon=daemon,
        daemon_port=daemon_port,
        daemon_token=daemon_token,
    )


def is_mcp_installed(claude_config_dir: Path | None = None, client: str = "claude-code") -> bool:
    if client == "codex":
        settings = _read_codex_toml(_client_settings_path(client, get_claude_config_dir()))
        mcp_servers = settings.get("mcp_servers", {})
        return isinstance(mcp_servers, MutableMapping) and "poppy" in mcp_servers

    claude_dir = claude_config_dir or get_claude_config_dir()
    settings = _read_json(_client_settings_path(client, claude_dir))
    servers_key = "servers" if client == "vscode" else "mcpServers"
    # Guard non-object top-level JSON (`[]`, `null`, `"x"`): it parses but has no
    # `.get`, and this backs doctor's read path.
    if not isinstance(settings, MutableMapping):
        return False
    servers = settings.get(servers_key, {})
    return isinstance(servers, MutableMapping) and "poppy" in servers


def _authorization_header_from_mcp_entry(entry: MutableMapping) -> str | None:
    """Return the RAW ``Authorization`` header value baked into a client's Poppy
    MCP entry, VERBATIM — no strip/normalize/reconstruct.

    JSON clients nest it under ``headers``; Codex TOML uses ``http_headers``.
    Doctor sends this exact value when probing, so a malformed header (extra
    whitespace like ``"Bearer  secret"``, wrong case, ...) reproduces the SAME
    401 the client gets rather than being silently corrected into a false OK.
    """
    headers = entry.get("headers")
    if not isinstance(headers, MutableMapping):
        headers = entry.get("http_headers")
    if not isinstance(headers, MutableMapping):
        return None
    # HTTP header names are case-insensitive (RFC 7230), so a client that stored
    # `AUTHORIZATION` / `authorization` authenticates fine — match ANY case of the
    # key, else doctor would drop the header, probe with no credential, and WARN a
    # working client as unauthenticated.
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() == "authorization":
            return value if isinstance(value, str) else None
    return None


def poppy_daemon_registration(
    client: str = "claude-code", claude_config_dir: Path | None = None
) -> tuple[str, str | None] | None:
    """Return ``(url, authorization_header)`` when Poppy is registered for
    ``client`` via an HTTP(S) daemon URL, else ``None`` (absent, or a local stdio
    command). ``authorization_header`` is that client's RAW ``Authorization``
    header value (verbatim) or ``None`` when the entry has no auth header.

    Daemon-mode setup (`poppy setup <client> --daemon`) points the client at the
    shared authenticated HTTP daemon instead of spawning `poppy serve`. Doctor
    probes each client with its own EXACT header, so it catches a client whose
    stored credential the daemon 401s (stale, or malformed like ``"Bearer
    secret"`` with a double space) — which the current ``daemon.token`` would
    mask — plus a dead/unreachable daemon — otherwise silent dead MCP servers.

    This returns ANY http(s) URL registration; the CALLER decides locality by
    parsing the host exactly. It must NOT substring-match "127.0.0.1"/"localhost"
    here — ``http://127.0.0.1.evil.com/mcp`` or ``https://localhost.attacker.tld/mcp``
    would pass a substring test and be trusted as local while the client ships
    its bearer token off-box (security).
    """
    claude_dir = claude_config_dir or get_claude_config_dir()
    if client == "claude-desktop-msix":
        msix_path = get_claude_desktop_msix_config_path()
        settings = _read_json(msix_path) if msix_path is not None else {}
        servers_key = "mcpServers"
    elif client == "claude-desktop":
        settings = _read_json(get_claude_desktop_config_path())
        servers_key = "mcpServers"
    elif client == "codex":
        settings = _read_codex_toml(_client_settings_path(client, claude_dir))
        servers_key = "mcp_servers"
    else:
        settings = _read_json(_client_settings_path(client, claude_dir))
        servers_key = "servers" if client == "vscode" else "mcpServers"
    # A config whose top-level JSON is not an object (`[]`, `null`, `"x"`) parses
    # fine but has no `.get`; treat it as "no registration" instead of crashing
    # doctor.
    servers = settings.get(servers_key, {}) if isinstance(settings, MutableMapping) else {}
    if not isinstance(servers, MutableMapping):
        return None
    poppy = servers.get("poppy")
    if not isinstance(poppy, MutableMapping):
        return None
    # An entry with a `url` (or `httpUrl`) key IS a daemon-mode registration — the
    # user pointed the client at an HTTP daemon — even if that URL is malformed.
    # Return it RAW (no `http://` prefix requirement) so the caller validates it
    # and WARNs; collapsing a broken URL to None would make doctor treat the entry
    # as a non-daemon client and print a bare OK. Only an entry
    # with a `command` and no url is the stdio (non-daemon) case.
    url = poppy.get("url")
    if url is None:
        url = poppy.get("httpUrl")
    if isinstance(url, str):
        return url.strip(), _authorization_header_from_mcp_entry(poppy)
    return None


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------

# Hooks definition: event → (matcher, command). Matcher scopes the hook to specific
# tools (PreToolUse/PostToolUse only); empty for events without per-tool dispatch.
_HOOK_DEFS: dict[str, tuple[str, str]] = {
    "SessionStart": ("", "poppy hook session-start"),
    "UserPromptSubmit": ("", "poppy hook user-prompt-submit"),
    "PreToolUse": ("Edit|Write|NotebookEdit", "poppy hook pre-tool-use"),
    "SessionEnd": ("", "poppy hook session-end"),
    "PostCompact": ("", "poppy hook post-compact"),
}

# Only former Poppy defaults may be migrated or dropped; custom matchers stay.
_OBSOLETE_HOOK_MATCHERS = {"PreToolUse": {"Edit|Write", "Edit|Write|MultiEdit"}}

# Legacy hooks we used to install but no longer do (still removed during setup
# so an upgrade tidies the user's settings.json without breaking it).
_LEGACY_HOOK_COMMANDS: dict[str, list[str]] = {
    "Stop": ["poppy hook stop"],
}

# Codex 0.144.1 loads the same JSON hook schema as Claude Code, but only this
# lifecycle subset fires. Stop is per turn, so it is a liveness stamp rather
# than a session-end flush. The edit tool is normalized to ``apply_patch`` by
# the hook layer, even when the transcript records a generic code-mode call.
_CODEX_HOOK_DEFS: dict[str, tuple[str, str]] = {
    "SessionStart": ("", "poppy hook session-start"),
    "UserPromptSubmit": ("", "poppy hook user-prompt-submit"),
    "PreToolUse": ("apply_patch", "poppy hook pre-tool-use"),
    "Stop": ("", "poppy hook stop"),
}

# Cursor rejects the entire hooks file when any event key is not recognized.
# Keep this frozen to the documented event names. The
# installer only creates keys from this set; doctor warns about unknown keys in
# user-owned content that the merge deliberately preserves.
CURSOR_DOCUMENTED_HOOK_EVENTS = frozenset(
    {
        "sessionStart",
        "sessionEnd",
        "beforeSubmitPrompt",
        "preToolUse",
        "postToolUse",
        "postToolUseFailure",
        "subagentStart",
        "subagentStop",
        "beforeShellExecution",
        "afterShellExecution",
        "beforeMCPExecution",
        "afterMCPExecution",
        "beforeReadFile",
        "afterFileEdit",
        "preCompact",
        "stop",
        "afterAgentResponse",
        "afterAgentThought",
        "workspaceOpen",
    }
)

# Native Cursor schema: event -> a flat list of command entries. preToolUse is
# included because Poppy uses its Claude Code equivalent for file-specific
# recall before edits. No post-tool event participates in recall or capture.
_CURSOR_HOOK_DEFS: dict[str, str] = {
    "sessionStart": "poppy hook session-start",
    "beforeSubmitPrompt": "poppy hook user-prompt-submit",
    "preToolUse": "poppy hook pre-tool-use",
    "sessionEnd": "poppy hook session-end",
    "preCompact": "poppy hook post-compact",
}

assert _CURSOR_HOOK_DEFS.keys() <= CURSOR_DOCUMENTED_HOOK_EVENTS

_ALL_POPPY_HOOK_COMMANDS = {command for _matcher, command in (*_HOOK_DEFS.values(), *_CODEX_HOOK_DEFS.values())}


_VERSIONED_POPPY_NAME = re.compile(r"poppy[-_.]v?\d+(?:\.\d+)*(?:(?:a|b|rc|\.?dev|\.?post)\d*)?")


def split_hook_command(command: object) -> list[str] | None:
    """Split a hook command into argv, excluding a saved store assignment, or None."""
    if not isinstance(command, str):
        return None
    try:
        if command.lstrip().startswith("POPPY_DIR="):
            lexer = shlex.shlex(command, posix=True)
            lexer.whitespace_split = True
            lexer.commenters = ""
            lexer.get_token()
            command = lexer.instream.read()
        if os.name == "nt":
            argv = [part.strip('"') for part in shlex.split(command, posix=False)]
        else:
            argv = shlex.split(command)
        return argv
    except ValueError:
        return None


def _hook_tail(command: object) -> tuple[str, ...] | None:
    """Return the argv after the executable when ``command`` runs a Poppy hook.

    The definitions above hold the bare ``poppy hook <event>`` form, while setup
    writes the resolved executable in front. Comparing only the tail means both
    forms are recognised, so re-running setup over an older config replaces its
    bare entries instead of adding a second copy next to them.
    """
    argv = split_hook_command(command)
    if not argv or len(argv) < 3 or argv[1] != "hook":
        return None
    name = argv[0].replace("\\", "/").rsplit("/", 1)[-1].lower().removesuffix(".exe")
    # A pinned path can point at a versioned build such as `poppy-0.3.3` or
    # `poppy_v0.3.3`. Other names, like a user's `poppy-debug` wrapper, are not ours.
    if name != "poppy" and not _VERSIONED_POPPY_NAME.fullmatch(name):
        return None
    return tuple(argv[1:])


def _is_poppy_hook(command: object, canonical: str) -> bool:
    """True when ``command`` runs the same Poppy hook as ``canonical``, in any form."""
    tail = _hook_tail(command)
    return tail is not None and tail == tuple(canonical.split()[1:])


def _is_any_poppy_hook(command: object, canonicals: set[str] | frozenset[str]) -> bool:
    return any(_is_poppy_hook(command, canonical) for canonical in canonicals)


def poppy_hook_command(canonical: str) -> str:
    """The hook command setup writes for a ``poppy hook <event>`` definition.

    Clients run hooks through a shell with their own PATH, which on a fresh
    account often lacks the directory poppy was installed into. Using the same
    resolved executable as the MCP entry keeps hooks working there too. The
    path is quoted so install locations with spaces survive the shell. The
    PATH hit is kept unresolved: it is usually a stable shim, while its symlink
    target changes name on every upgrade.
    """
    executable = get_poppy_executable(resolve_symlinks=False)
    if os.name == "nt":
        # Forward slashes work in cmd too, and keep Git Bash from eating backslashes.
        quoted = subprocess.list2cmdline([executable.replace("\\", "/")])
    else:
        quoted = shlex.quote(executable)
    command = " ".join([quoted, *canonical.split()[1:]])
    if os.name != "nt" and (env := store_environment()):
        command = f"POPPY_DIR={shlex.quote(env['POPPY_DIR'])} {command}"
    return command


def poppy_hook_commands_in(settings: object) -> list[str]:
    """Every Poppy hook command in a Claude Code, Codex or Cursor hooks config."""
    hooks = settings.get("hooks") if isinstance(settings, MutableMapping) else None
    if not isinstance(hooks, MutableMapping):
        return []
    found: list[str] = []
    for entries in hooks.values():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, MutableMapping):
                continue
            # Claude Code and Codex nest commands in groups; Cursor lists them flat.
            commands = entry.get("hooks") if isinstance(entry.get("hooks"), list) else [entry]
            for h in commands:
                command = h.get("command") if isinstance(h, MutableMapping) else None
                if _hook_tail(command) is not None and command not in found:
                    found.append(command)
    return found


def _invalid_hooks_config(path: Path, reason: str) -> CorruptConfigError:
    return CorruptConfigError(
        f"Refusing to overwrite invalid hooks config at {path}: {reason}. Fix or remove it, then re-run `poppy setup`."
    )


def _validate_hooks_object(settings: object, path: Path, *, allow_null: bool = False) -> dict:
    """Check the root and hooks mapping shared by the hook writers."""
    if not isinstance(settings, dict):
        raise _invalid_hooks_config(path, "config root must be an object")
    hooks = settings.get("hooks", {})
    if hooks is None and allow_null:
        return {}
    if not isinstance(hooks, dict):
        raise _invalid_hooks_config(path, '"hooks" must be an object')
    return hooks


def _validate_claude_hooks_config(settings: object, path: Path) -> None:
    hooks = _validate_hooks_object(settings, path)
    for event, groups in hooks.items():
        event_key = f"hooks.{event}"
        if not isinstance(groups, list):
            raise _invalid_hooks_config(path, f'"{event_key}" must be a list')
        for index, group in enumerate(groups):
            group_key = f"{event_key}[{index}]"
            if not isinstance(group, dict):
                raise _invalid_hooks_config(path, f'"{group_key}" must be an object')
            commands = group.get("hooks", [])
            if not isinstance(commands, list):
                raise _invalid_hooks_config(path, f'"{group_key}.hooks" must be a list')
            for command_index, command in enumerate(commands):
                if not isinstance(command, dict):
                    raise _invalid_hooks_config(path, f'"{group_key}.hooks[{command_index}]" must be an object')


def _validate_cursor_hooks_config(settings: object, path: Path) -> str | None:
    """Reject refused shapes; return a reason for Cursor's existing reset cases."""
    if not isinstance(settings, dict):
        return "malformed hooks config (hooks config root is not an object)"
    hooks = _validate_hooks_object(settings, path, allow_null=True)
    invalid_owned_events = sorted(
        event for event in _CURSOR_HOOK_DEFS if event in hooks and not isinstance(hooks[event], list)
    )
    if invalid_owned_events:
        return "non-list values for Poppy-owned hook events: " + ", ".join(invalid_owned_events)
    return None


def _read_cursor_hooks_config(path: Path) -> tuple[dict, str | None]:
    # Only the writer and the setup preflight read hooks through here, so an
    # unfollowable symlink is refused before any file changes.
    _resolve_write_target(path)
    if not path.exists():
        return {}, None
    try:
        settings = json.loads(path.read_text())
    except UnicodeDecodeError as exc:
        raise CorruptConfigError(
            f"Refusing to overwrite unparseable config at {path}. Fix or remove it, then re-run `poppy setup`."
        ) from exc
    except (OSError, ValueError) as exc:
        return {}, f"malformed hooks config ({exc})"
    reset_reason = _validate_cursor_hooks_config(settings, path)
    return ({} if reset_reason else settings), reset_reason


def install_cursor_hooks(cursor_home: Path | None = None) -> Path:
    """Merge Poppy's hooks into Cursor's native global ``hooks.json``."""
    hooks_path = (cursor_home or get_cursor_home()) / "hooks.json"
    target = _resolve_write_target(hooks_path)
    settings, reset_reason = _read_cursor_hooks_config(target)
    if reset_reason is not None:
        backup = _backup_once(hooks_path, ".bak")
        sys.stderr.write(
            f"poppy setup cursor: found {reset_reason}; backed up {hooks_path} to {backup} "
            "and wrote a fresh valid hooks file\n"
        )

    hooks = settings.get("hooks")
    if hooks is None:
        hooks = {}

    # Only touch Poppy command entries under events Poppy owns. Every other
    # event key and entry is retained exactly as parsed, including unknown keys.
    merged: dict[str, object] = dict(hooks)
    poppy_commands = set(_CURSOR_HOOK_DEFS.values())
    for event, command in _CURSOR_HOOK_DEFS.items():
        entries = hooks.get(event)
        if entries is None:
            kept: list[object] = []
        elif isinstance(entries, list):
            kept = [
                entry
                for entry in entries
                if not (isinstance(entry, dict) and _is_any_poppy_hook(entry.get("command"), poppy_commands))
            ]
        else:
            sys.stderr.write(
                f"poppy setup cursor: kept unexpected non-list value for hook event {event!r}; "
                "skipped installing the Poppy hook there\n"
            )
            continue
        merged[event] = [*kept, {"command": poppy_hook_command(command)}]

    settings["version"] = 1
    settings["hooks"] = merged
    _write_json(hooks_path, settings, target=target)
    return hooks_path


def cursor_unknown_hook_events(hooks_path: Path) -> list[str]:
    """Return event keys that Cursor does not document and will reject."""
    settings = _read_json(hooks_path)
    hooks = settings.get("hooks") if isinstance(settings, dict) else None
    if not isinstance(hooks, dict):
        return []
    return sorted(set(hooks) - CURSOR_DOCUMENTED_HOOK_EVENTS)


def is_cursor_hooks_installed(cursor_home: Path | None = None) -> bool:
    """True when every current Cursor Poppy hook is present exactly once."""
    settings = _read_json((cursor_home or get_cursor_home()) / "hooks.json")
    if not isinstance(settings, dict):
        return False
    hooks = settings.get("hooks", {})
    if settings.get("version") != 1 or not isinstance(hooks, dict):
        return False
    for event, command in _CURSOR_HOOK_DEFS.items():
        entries = hooks.get(event, [])
        if not isinstance(entries, list):
            return False
        matches = [
            entry for entry in entries if isinstance(entry, dict) and _is_poppy_hook(entry.get("command"), command)
        ]
        if len(matches) != 1:
            return False
    return True


def install_codex_hooks(codex_home: Path | None = None) -> Path:
    """Merge Poppy's supported hooks into Codex's ``hooks.json``.

    Removes stale/duplicate Poppy commands first, including SessionEnd and
    PostCompact entries copied by Codex's settings import, while preserving all
    non-Poppy commands and groups. Re-appending the current definitions gives a
    deterministic, idempotent result.
    """
    hooks_path = (codex_home or get_codex_home()) / "hooks.json"
    target = _resolve_write_target(hooks_path)
    settings = _read_json(target, strict=True)
    original = json.dumps(settings, sort_keys=True)
    hooks = _validate_hooks_object(settings, hooks_path, allow_null=True)

    # Preserve verbatim any shape the merger does not positively recognize as a
    # poppy-command group; only entries it identifies as poppy commands are
    # stripped and re-appended below. This keeps user-authored config intact and
    # never crashes on an odd shape.
    merged: dict[str, object] = {}
    for event, groups in hooks.items():
        if not isinstance(groups, list):
            # A non-list event value is a shape we do not understand — keep it.
            merged[event] = groups
            continue
        kept_groups: list[object] = []
        for group in groups:
            # A group with no recognizable "hooks" list is not a poppy group; keep
            # it exactly (this covers e.g. {"matcher": "custom", "disabled": true}).
            if not isinstance(group, dict) or not isinstance(group.get("hooks"), list):
                kept_groups.append(group)
                continue
            commands = group["hooks"]
            kept = [
                h
                for h in commands
                if not isinstance(h, dict) or not _is_any_poppy_hook(h.get("command"), _ALL_POPPY_HOOK_COMMANDS)
            ]
            if len(kept) == len(commands):
                kept_groups.append(group)  # no poppy commands here — preserve as authored
            elif kept:
                kept_groups.append({**group, "hooks": kept})  # keep the non-poppy remainder
            # else: a purely-poppy group — drop it; the current def is re-appended below
        if kept_groups:
            merged[event] = kept_groups

    for event, (matcher, command) in _CODEX_HOOK_DEFS.items():
        poppy_group = {"matcher": matcher, "hooks": [{"type": "command", "command": poppy_hook_command(command)}]}
        existing = merged.get(event)
        if existing is None:
            merged[event] = [poppy_group]
        elif isinstance(existing, list):
            existing.append(poppy_group)
        else:
            # The user's event value is a non-list shape we preserved verbatim;
            # never overwrite it. Skip installing here (doctor will flag it as not
            # installed) rather than destroy the user's config or crash.
            sys.stderr.write(
                f"poppy setup codex: kept unexpected non-list value for hook event {event!r}; "
                "skipped installing the Poppy hook there\n"
            )

    settings["hooks"] = merged
    changed = json.dumps(settings, sort_keys=True) != original
    if changed:
        _write_json(hooks_path, settings, target=target)
    return hooks_path


def is_codex_hooks_installed(codex_home: Path | None = None) -> bool:
    """True when every current Codex Poppy hook is present exactly once."""
    settings = _read_json((codex_home or get_codex_home()) / "hooks.json")
    if not isinstance(settings, MutableMapping):
        return False
    hooks = settings.get("hooks", {})
    if not isinstance(hooks, MutableMapping):
        return False
    for event, (matcher, command) in _CODEX_HOOK_DEFS.items():
        entries = hooks.get(event, [])
        if not isinstance(entries, list):
            return False
        matches = [
            group
            for group in entries
            if isinstance(group, dict)
            and group.get("matcher") == matcher
            and isinstance(group.get("hooks"), list)
            and any(isinstance(h, dict) and _is_poppy_hook(h.get("command"), command) for h in group["hooks"])
        ]
        if len(matches) != 1:
            return False
    return True


def has_any_cursor_poppy_hook(cursor_home: Path | None = None) -> bool:
    """True if AT LEAST ONE Poppy Cursor hook is present. A PARTIAL install (some
    hooks removed) still counts as configured, so doctor keeps the client's
    footprint and surfaces exactly what's missing instead of going silent."""
    settings = _read_json((cursor_home or get_cursor_home()) / "hooks.json")
    if not isinstance(settings, MutableMapping):
        return False
    hooks = settings.get("hooks", {})
    if not isinstance(hooks, MutableMapping):
        return False
    for event, command in _CURSOR_HOOK_DEFS.items():
        entries = hooks.get(event, [])
        if isinstance(entries, list) and any(
            isinstance(entry, dict) and _is_poppy_hook(entry.get("command"), command) for entry in entries
        ):
            return True
    return False


def has_any_codex_poppy_hook(codex_home: Path | None = None) -> bool:
    """True if AT LEAST ONE Poppy Codex hook is present (partial install still
    counts as configured)."""
    settings = _read_json((codex_home or get_codex_home()) / "hooks.json")
    if not isinstance(settings, MutableMapping):
        return False
    hooks = settings.get("hooks", {})
    if not isinstance(hooks, MutableMapping):
        return False
    for event, (_matcher, command) in _CODEX_HOOK_DEFS.items():
        entries = hooks.get(event, [])
        if not isinstance(entries, list):
            continue  # a null / non-list event value means "no such hook", not a crash
        for group in entries:
            if (
                isinstance(group, dict)
                and isinstance(group.get("hooks"), list)
                and any(isinstance(h, dict) and _is_poppy_hook(h.get("command"), command) for h in group["hooks"])
            ):
                return True
    return False


def _install_hook(claude_dir: Path, event: str) -> Path:
    settings_path = claude_dir / "settings.json"
    target = _resolve_write_target(settings_path)
    settings = _read_json(target, strict=True)
    _validate_claude_hooks_config(settings, settings_path)
    settings.setdefault("hooks", {})
    settings["hooks"].setdefault(event, [])

    matcher, canonical = _HOOK_DEFS[event]
    command = poppy_hook_command(canonical)

    groups = settings["hooks"][event]
    changed = False

    # Point every Poppy command at the current executable wherever it appears,
    # including groups that also hold the user's hooks. Matchers stay as written.
    for group in groups:
        commands = group.get("hooks", [])
        for index, h in enumerate(commands):
            if _is_poppy_hook(h.get("command"), canonical) and h.get("command") != command:
                commands[index] = {**h, "command": command}
                changed = True

    def owned(group: dict) -> bool:
        commands = group.get("hooks", [])
        return len(commands) == 1 and _is_poppy_hook(commands[0].get("command"), canonical)

    # Move a former default only if no group (including mixed groups) already
    # runs Poppy with the current matcher.
    obsolete_matchers = _OBSOLETE_HOOK_MATCHERS.get(event, set())
    if not any(
        g.get("matcher") == matcher and any(_is_poppy_hook(h.get("command"), canonical) for h in g.get("hooks", []))
        for g in groups
    ):
        stale = next((g for g in groups if owned(g) and g.get("matcher") in obsolete_matchers), None)
        if stale is not None:
            stale["matcher"] = matcher
            changed = True

    # Drop obsolete owned defaults and exact copies of any owned group.
    # Other matchers may be deliberate user customizations.
    seen: set[str] = set()
    deduped: list[dict] = []
    for group in groups:
        if owned(group):
            key = json.dumps(group, sort_keys=True)
            if group.get("matcher") in obsolete_matchers or key in seen:
                changed = True
                continue
            seen.add(key)
        deduped.append(group)
    settings["hooks"][event] = deduped

    if not any(
        g.get("matcher") == matcher and any(_is_poppy_hook(h.get("command"), canonical) for h in g.get("hooks", []))
        for g in deduped
    ):
        deduped.append({"matcher": matcher, "hooks": [{"type": "command", "command": command}]})
        changed = True
    if changed:
        _write_json(settings_path, settings, target=target)
    return settings_path


def install_session_start_hook(claude_config_dir: Path | None = None) -> Path:
    return _install_hook(claude_config_dir or get_claude_config_dir(), "SessionStart")


def install_user_prompt_submit_hook(claude_config_dir: Path | None = None) -> Path:
    return _install_hook(claude_config_dir or get_claude_config_dir(), "UserPromptSubmit")


def install_pre_tool_use_hook(claude_config_dir: Path | None = None) -> Path:
    return _install_hook(claude_config_dir or get_claude_config_dir(), "PreToolUse")


def install_session_end_hook(claude_config_dir: Path | None = None) -> Path:
    return _install_hook(claude_config_dir or get_claude_config_dir(), "SessionEnd")


def install_post_compact_hook(claude_config_dir: Path | None = None) -> Path:
    return _install_hook(claude_config_dir or get_claude_config_dir(), "PostCompact")


def remove_legacy_hooks(claude_config_dir: Path | None = None) -> list[str]:
    """Remove poppy hook entries that are no longer installed by current setup.

    Returns a list of (event, command) descriptors that were removed. Idempotent.
    Honors the user's other hook entries — only Poppy-owned commands are touched.
    """
    claude_dir = claude_config_dir or get_claude_config_dir()
    settings_path = claude_dir / "settings.json"
    target = _resolve_write_target(settings_path)
    settings = _read_json(target, strict=True)
    _validate_claude_hooks_config(settings, settings_path)
    hooks = settings.get("hooks", {})
    removed: list[str] = []

    for event, legacy_commands in _LEGACY_HOOK_COMMANDS.items():
        if event not in hooks:
            continue
        new_groups: list[dict] = []
        for group in hooks[event]:
            kept = [h for h in group.get("hooks", []) if not _is_any_poppy_hook(h.get("command"), set(legacy_commands))]
            for h in group.get("hooks", []):
                if _is_any_poppy_hook(h.get("command"), set(legacy_commands)):
                    removed.append(f"{event}:{h.get('command')}")
            if kept:
                new_groups.append({**group, "hooks": kept})
        if new_groups:
            hooks[event] = new_groups
        else:
            hooks.pop(event)

    if removed:
        settings["hooks"] = hooks
        _write_json(settings_path, settings, target=target)
    return removed


def is_hook_installed(claude_config_dir: Path | None = None, event: str = "SessionEnd") -> bool:
    claude_dir = claude_config_dir or get_claude_config_dir()
    settings = _read_json(claude_dir / "settings.json")
    if event not in _HOOK_DEFS:
        return False
    # Guard non-object top-level JSON and non-object nested nodes (`[]`/`null`/a
    # string): they parse but have no `.get`, and this backs doctor's read path.
    if not isinstance(settings, MutableMapping):
        return False
    _, command = _HOOK_DEFS[event]
    hooks = settings.get("hooks", {})
    events = hooks.get(event, []) if isinstance(hooks, MutableMapping) else []
    for group in events if isinstance(events, list) else []:
        if not isinstance(group, MutableMapping):
            continue
        for h in group.get("hooks", []) if isinstance(group.get("hooks"), list) else []:
            if isinstance(h, MutableMapping) and _is_poppy_hook(h.get("command"), command):
                return True
    return False


# ---------------------------------------------------------------------------
# Claude Code plugin
# ---------------------------------------------------------------------------

# The plugin in plugins/poppy, installed from this repo's marketplace. It ships
# the same MCP server, hooks and primer that setup writes.
CLAUDE_CODE_PLUGIN_ID = "poppy@trags-garden"


def claude_code_plugins_root(claude_config_dir: Path | None = None) -> Path:
    """Where Claude Code keeps plugin files and install records.

    ``CLAUDE_CODE_PLUGIN_CACHE_DIR`` moves the whole plugins root, records
    included; otherwise it is ``plugins`` inside the config directory.
    """
    env_dir = os.environ.get("CLAUDE_CODE_PLUGIN_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return (claude_config_dir or get_claude_config_dir()) / "plugins"


def claude_code_plugin_install(claude_config_dir: Path | None = None) -> dict | None:
    """The user-scope install record of the Poppy plugin, or None.

    Claude Code records installs in ``installed_plugins.json`` under the
    plugins root and the on/off switch in ``enabledPlugins`` in
    ``settings.json``. Only an enabled user-scope install counts: a project or
    local install covers one folder, not every session the way setup does.
    An unreadable file raises OSError, like the rest of this module.
    """
    claude_dir = claude_config_dir or get_claude_config_dir()
    installed = _read_json(claude_code_plugins_root(claude_dir) / "installed_plugins.json")
    plugins = installed.get("plugins") if isinstance(installed, MutableMapping) else None
    entries = plugins.get(CLAUDE_CODE_PLUGIN_ID) if isinstance(plugins, MutableMapping) else None
    if not isinstance(entries, list):
        return None
    entry = next((e for e in entries if isinstance(e, MutableMapping) and e.get("scope") == "user"), None)
    if entry is None:
        return None
    settings = _read_json(claude_dir / "settings.json")
    enabled = settings.get("enabledPlugins") if isinstance(settings, MutableMapping) else None
    if isinstance(enabled, MutableMapping) and enabled.get(CLAUDE_CODE_PLUGIN_ID) is False:
        return None
    return dict(entry)


def is_claude_code_plugin_installed(claude_config_dir: Path | None = None) -> bool:
    """True when the Poppy plugin is installed for the user and not disabled."""
    return claude_code_plugin_install(claude_config_dir) is not None


# ---------------------------------------------------------------------------
# Managed CLAUDE.md block
# ---------------------------------------------------------------------------


def install_primer_md_block(md_path: Path) -> Path:
    """Insert (or update) a managed Poppy primer block in an instructions file.

    Used for Claude Code (CLAUDE.md), Codex and Pi (AGENTS.md), and Copilot CLI
    (copilot-instructions.md).
    The block is bracketed with `POPPY:BEGIN`/`POPPY:END` markers so subsequent
    runs replace it cleanly without disturbing surrounding user content.
    """
    target = _resolve_write_target(md_path)
    block = f"{CLAUDE_MD_BEGIN}\n{CLAUDE_MD_BODY}\n{CLAUDE_MD_END}"

    if md_path.exists():
        text = md_path.read_text()
        if CLAUDE_MD_BEGIN in text and CLAUDE_MD_END in text:
            start = text.index(CLAUDE_MD_BEGIN)
            end = text.index(CLAUDE_MD_END) + len(CLAUDE_MD_END)
            new_text = text[:start] + block + text[end:]
        else:
            sep = "" if text.endswith("\n\n") else ("\n" if text.endswith("\n") else "\n\n")
            new_text = text + sep + block + "\n"
    else:
        new_text = block + "\n"

    _write_text(md_path, new_text, target=target)
    return md_path


def install_claude_md_block(claude_config_dir: Path | None = None) -> Path:
    """Insert (or update) a managed Poppy block in ~/.claude/CLAUDE.md."""
    claude_dir = claude_config_dir or get_claude_config_dir()
    return install_primer_md_block(claude_dir / "CLAUDE.md")


def managed_primer_present(md_path: Path) -> bool:
    if not md_path.exists():
        return False
    return CLAUDE_MD_BEGIN in md_path.read_text()


def managed_claude_md_present(claude_config_dir: Path | None = None) -> bool:
    claude_dir = claude_config_dir or get_claude_config_dir()
    return managed_primer_present(claude_dir / "CLAUDE.md")


def _remove_managed_primer_block(md_path: Path) -> None:
    """Remove only Poppy's managed primer block, deleting empty regular files."""
    target = _resolve_write_target(md_path)
    if not md_path.exists():
        return
    text = md_path.read_text()
    if CLAUDE_MD_BEGIN not in text or CLAUDE_MD_END not in text:
        return
    start = text.index(CLAUDE_MD_BEGIN)
    end_marker = text.find(CLAUDE_MD_END, start)
    if end_marker == -1:
        return
    end = end_marker + len(CLAUDE_MD_END)
    remaining = text[:start] + text[end:]
    if remaining.strip():
        _write_text(md_path, remaining, target=target)
    elif md_path.is_symlink():
        # Keep a user's link and empty its target; only empty regular files are deleted.
        _write_text(md_path, "", target=target)
    else:
        _check_write_target(md_path, target).unlink()


def _legacy_primer_path(client: str) -> Path | None:
    if client == "copilot-cli":
        return _copilot_home() / "AGENTS.md"
    if client == "pi":
        return Path.home() / ".pi" / "AGENTS.md"
    return None


def _client_primer_path(client: str) -> Path | None:
    """Return the client's auto-loaded global instructions file, if supported.

    Copilot CLI uses ``$COPILOT_HOME/copilot-instructions.md`` and Pi uses
    ``$PI_CODING_AGENT_DIR/AGENTS.md``. Their documented environment overrides
    fall back to ``~/.copilot`` and ``~/.pi/agent`` respectively.
    """
    if client == "codex":
        return get_codex_home() / "AGENTS.md"
    if client == "copilot-cli":
        return _copilot_home() / "copilot-instructions.md"
    if client == "pi":
        return _pi_agent_dir() / "AGENTS.md"
    return None


# ---------------------------------------------------------------------------
# Top-level installer used by the CLI
# ---------------------------------------------------------------------------


def _remove_poppy_hooks(settings: dict, *, flat: bool) -> list[str]:
    """Strip recognized commands, retaining empty containers we did not empty."""
    hooks = settings.get("hooks")
    if not isinstance(hooks, dict):
        return []
    removed: list[str] = []
    for event, groups in list(hooks.items()):
        if not isinstance(groups, list):
            continue
        kept_groups = []
        event_removed = False
        for group in groups:
            commands = [group] if flat else group.get("hooks") if isinstance(group, dict) else None
            if not isinstance(commands, list):
                kept_groups.append(group)
                continue
            kept = []
            for command in commands:
                if isinstance(command, dict) and _is_any_poppy_hook(command.get("command"), _ALL_POPPY_HOOK_COMMANDS):
                    removed.append(f"{event}: {command['command']}")
                else:
                    kept.append(command)
            if len(kept) == len(commands):
                kept_groups.append(group)
            else:
                event_removed = True
                if kept:
                    kept_groups.append({**group, "hooks": kept})
        if event_removed:
            if kept_groups:
                hooks[event] = kept_groups
            else:
                del hooks[event]
    if removed and not hooks:
        del settings["hooks"]
    return removed


def remove_for_client(*, client: str, claude_config_dir: Path | None = None) -> dict[Path, list[str]]:
    """Remove setup-owned entries after validating every affected file."""
    if client not in {"claude-code", "cursor", "codex"}:
        raise ValueError(f"Removal is not supported for {client}")
    claude_dir = claude_config_dir or get_claude_config_dir()
    validate_client_config(client=client, claude_config_dir=claude_dir)
    config = _client_settings_path(client, claude_dir)
    hooks_path = {
        "claude-code": claude_dir / "settings.json",
        "cursor": get_cursor_home() / "hooks.json",
        "codex": get_codex_home() / "hooks.json",
    }[client]
    primer = claude_dir / "CLAUDE.md" if client == "claude-code" else _client_primer_path(client)
    configs = [config, config.with_suffix(".json")] if client == "codex" else [config]
    changes: dict[Path, list[str]] = {}
    writes: list[tuple[Path, Path, str]] = []
    primers: list[Path] = []

    # Plan all edits before writing: even a later corrupt hooks file must leave
    # the MCP registration and instructions untouched.
    for path in configs:
        target = _resolve_write_target(path)
        is_toml = client == "codex" and path == config
        settings = _read_codex_toml(path, strict=True) if is_toml else _read_json(path, strict=True)
        key = "mcp_servers" if is_toml else "mcpServers"
        if not isinstance(settings, MutableMapping) or (
            key in settings and not isinstance(settings[key], MutableMapping)
        ):
            raise CorruptConfigError(
                f"Refusing to overwrite invalid {key} config at {path}. Fix or remove it, then re-run `poppy setup`."
            )
        servers = settings.get(key, {})
        if "poppy" in servers:
            del servers["poppy"]
            # An explicit TOML table can carry the user's comments even when
            # it is empty. Only discard the implicit parent of Poppy's table.
            if not servers and (not is_toml or getattr(servers, "is_super_table", lambda: False)()):
                del settings[key]
            content = tomlkit.dumps(settings) if is_toml else json.dumps(settings, indent=2)
            writes.append((path, target, content))
            changes[path] = ["MCP entry (poppy)"]

    hooks_target = _resolve_write_target(hooks_path)
    hook_settings = _read_json(hooks_path, strict=True)
    if client == "cursor":
        reason = _validate_cursor_hooks_config(hook_settings, hooks_path)
        if reason:
            raise _invalid_hooks_config(hooks_path, reason)
    else:
        _validate_hooks_object(hook_settings, hooks_path, allow_null=client == "codex")
    removed_hooks = _remove_poppy_hooks(hook_settings, flat=client == "cursor")
    if removed_hooks:
        writes.append((hooks_path, hooks_target, json.dumps(hook_settings, indent=2)))
        changes[hooks_path] = [f"hook ({hook})" for hook in removed_hooks]

    for path in (primer, _legacy_primer_path(client)):
        if path is None:
            continue
        _resolve_write_target(path)
        if path.exists():
            try:
                text = path.read_text()
            except UnicodeDecodeError as exc:
                raise CorruptConfigError(
                    f"Refusing to overwrite unparseable config at {path}. Fix or remove it, then re-run `poppy setup`."
                ) from exc
            start = text.find(CLAUDE_MD_BEGIN)
            if start != -1 and text.find(CLAUDE_MD_END, start) != -1:
                primers.append(path)
                changes[path] = ["managed primer block"]

    for path, target, content in writes:
        _backup_once(path, CONFIG_BACKUP_SUFFIX)
        _write_text(path, content, target=target)
    for path in primers:
        _backup_once(path, CONFIG_BACKUP_SUFFIX)
        _remove_managed_primer_block(path)
    return changes


def validate_client_config(
    *,
    client: str = "claude-code",
    claude_config_dir: Path | None = None,
    install_hooks: bool = True,
    install_claude_md: bool = True,
) -> None:
    """Reject unparseable or structurally invalid configs before any changes."""
    claude_dir = claude_config_dir or get_claude_config_dir()
    primer_path = _client_primer_path(client)
    if client == "claude-code" and install_claude_md:
        primer_path = claude_dir / "CLAUDE.md"
    for path in (primer_path, _legacy_primer_path(client)):
        if path is not None:
            _resolve_write_target(path)
    config_path = _client_settings_path(client, claude_dir)
    if client == "codex":
        _read_codex_toml(config_path, strict=True)
        json_paths = [config_path.with_suffix(".json")]
    else:
        json_paths = [config_path]
        if client == "claude-desktop":
            msix_path = get_claude_desktop_msix_config_path()
            if msix_path is not None and msix_path != config_path:
                json_paths.append(msix_path)
    for path in json_paths:
        _read_json(path, strict=True)

    if install_hooks:
        if client == "claude-code":
            path = claude_dir / "settings.json"
            _validate_claude_hooks_config(_read_json(path, strict=True), path)
        elif client == "codex":
            path = get_codex_home() / "hooks.json"
            _validate_hooks_object(_read_json(path, strict=True), path, allow_null=True)
        elif client == "cursor":
            # Validate without performing the writer's intentional backup/reset.
            _read_cursor_hooks_config(get_cursor_home() / "hooks.json")


def install_for_client(
    *,
    client: str = "claude-code",
    claude_config_dir: Path | None = None,
    install_hooks: bool = True,
    install_claude_md: bool = True,
    daemon: bool = False,
    daemon_port: int = 7679,
    daemon_token: str | None = None,
) -> dict[str, Path]:
    """Install Poppy into the given client. Returns a {label: path} map."""
    validate_client_config(
        client=client,
        claude_config_dir=claude_config_dir,
        install_hooks=install_hooks,
        install_claude_md=install_claude_md,
    )
    paths: dict[str, Path] = {}

    if client == "claude-desktop":
        # Surface the backup path before the merge writes the file, so the
        # user sees what was preserved.
        target = _client_settings_path(client, claude_config_dir or get_claude_config_dir())
        backup = _backup_once(target, CLAUDE_DESKTOP_BACKUP_SUFFIX)
        if backup is not None:
            paths["backup"] = backup

    if client == "codex":
        config_path, backup, migrated = _install_codex_mcp_config(
            daemon=daemon,
            daemon_port=daemon_port,
            daemon_token=daemon_token,
        )
        paths["MCP config"] = config_path
        if backup is not None:
            paths["backup"] = backup
        if migrated is not None:
            paths["Removed legacy MCP config"] = migrated
        if install_hooks:
            paths["Codex hooks"] = install_codex_hooks()
    else:
        if client == "claude-desktop":
            paths["MCP config"] = _install_json_mcp_config(
                _client_settings_path(client, claude_config_dir or get_claude_config_dir()),
                client,
                daemon=daemon,
                daemon_port=daemon_port,
                daemon_token=daemon_token,
                backup_existing=False,
            )
        else:
            paths["MCP config"] = install_mcp_config(
                claude_config_dir,
                client=client,
                daemon=daemon,
                daemon_port=daemon_port,
                daemon_token=daemon_token,
            )
        if client == "claude-desktop":
            msix_path = get_claude_desktop_msix_config_path()
            if msix_path is not None and msix_path != paths["MCP config"]:
                msix_backup = _backup_once(msix_path, CLAUDE_DESKTOP_BACKUP_SUFFIX)
                if msix_backup is not None:
                    paths["MSIX backup"] = msix_backup
                paths["MSIX MCP config"] = _install_json_mcp_config(msix_path, client, backup_existing=False)

        if client == "cursor" and install_hooks:
            paths["Cursor hooks"] = install_cursor_hooks()

    primer_path = _client_primer_path(client)
    if primer_path is not None:
        legacy_primer = _legacy_primer_path(client)
        if legacy_primer is not None:
            _remove_managed_primer_block(legacy_primer)
        paths[f"Primer ({primer_path.name})"] = install_primer_md_block(primer_path)

    if client == "claude-code":
        if install_hooks:
            paths["SessionStart hook"] = install_session_start_hook(claude_config_dir)
            paths["UserPromptSubmit hook"] = install_user_prompt_submit_hook(claude_config_dir)
            paths["PreToolUse hook"] = install_pre_tool_use_hook(claude_config_dir)
            paths["SessionEnd hook"] = install_session_end_hook(claude_config_dir)
            paths["PostCompact hook"] = install_post_compact_hook(claude_config_dir)
            # Migrate older installs: Stop hook used to run consolidation, but it
            # fires after every assistant turn — SessionEnd is the right event.
            remove_legacy_hooks(claude_config_dir)
        if install_claude_md:
            paths["CLAUDE.md block"] = install_claude_md_block(claude_config_dir)

    return paths
