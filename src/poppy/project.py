"""Resolve a project name from a working directory.

Both the recall hooks and the auto-capture consolidator tag memories with a
project so recall can scope to the current repo. They MUST agree on how a cwd
maps to a project name, or a memory captured under one rule never resurfaces
under the other. This is the single shared resolver; do not reintroduce a naive
``Path(cwd).name`` variant — it mis-tags cases like ``~/code/personal``,
``~/scratch``, and bare home directories, burying those captures under a bogus
project tag they can never be recalled by.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import unquote

# Markers that indicate a project root, in priority order. CLAUDE.md / AGENTS.md
# beat package files because the user authored them deliberately; package files
# beat .git because a monorepo .git can sit far above the actual project.
# Scanning stops at the first match walking up from cwd.
PROJECT_MARKERS: tuple[str, ...] = (
    "CLAUDE.md",
    "AGENTS.md",
    "pyproject.toml",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "build.gradle",
    "build.gradle.kts",
    "Gemfile",
    ".git",
)


class ProjectName(str):
    """A project name that remembers the folder it was resolved from.

    The name alone is what memories are stored under, what sync sends and what
    the lists of turned-off projects hold. What it carries here is for telling
    apart what the name cannot, without every caller passing more values.
    """

    # Earlier versions used a worktree's folder name as its project, so stored
    # memories and the capture deny-list can still hold that name.
    worktree_folder: str | None = None
    # The git address, and the folder it was read in. Two folders with the same
    # name but different addresses are different projects.
    origin: str | None = None
    folder: str = ""


def _main_checkout(root: Path) -> Path | None:
    """The main checkout when ``root`` is a linked git worktree, else None.

    A linked worktree has a ``.git`` file, not a folder, that points at its
    private git directory. The ``commondir`` file there leads to the shared one.
    A submodule also has a ``.git`` file, but no ``commondir``.

    The main checkout must list the worktree in return. Otherwise a downloaded
    folder could name any repository in its ``.git`` file and be shown that
    project's memories.
    """
    try:
        if (root / ".git").is_symlink():
            return None
        pointer = (root / ".git").read_text(encoding="utf-8").strip()
        if not pointer.startswith("gitdir:"):
            return None
        git_dir = Path(os.path.realpath(root / pointer.removeprefix("gitdir:").strip()))
        common = Path(os.path.realpath(git_dir / (git_dir / "commondir").read_text(encoding="utf-8").strip()))
        listed = os.path.realpath(git_dir / (git_dir / "gitdir").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if git_dir.parent != common / "worktrees" or listed != os.path.realpath(root / ".git"):
        return None
    if common.is_relative_to(os.path.realpath(root)):
        return None
    # shortcut: worktrees of a bare repository have no main checkout to be named
    # after, so each keeps its own folder name; upgrade when projects get an
    # identity other than a folder name.
    return common.parent if common.name == ".git" else None


def _remote_url(config: Path) -> str | None:
    """The URL of the remote called origin in a git config file."""
    try:
        lines = config.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return None
    in_origin = False
    for line in map(str.strip, lines):
        if line.startswith("["):
            in_origin = re.match(r'\[\s*remote\s+"origin"\s*\]', line, re.IGNORECASE) is not None
        elif in_origin:
            key, _, value = line.partition("=")
            if key.strip().lower() == "url":
                return value.strip().strip('"') or None
    return None


def _address(url: str) -> str:
    """The owner and repository in a remote URL, the same for every way to write it.

    The host is left out: an SSH alias for a second account (`github-work:`)
    replaces it, and two clones of one repository must not count as two projects.
    Leaving it out also means a token in the URL is never stored. A token can also
    sit in the query, or in a URL inside the URL when a proxy is used.

    A remote that is a folder on this computer keeps a leading slash. It means
    nothing on another computer, so sync leaves it out.
    """
    local = url.lower().startswith("file://")
    if local:
        path = url[len("file://") :]
    elif "://" in url:
        path = url
        while "://" in path:
            # Drop the login and host before decoding: a password can hold an
            # encoded slash, and decoding it first would leave half of it behind.
            path = re.split(r"[?#]", path.partition("://")[2])[0].partition("/")[2]
            if "://" not in path:
                path = unquote(path)
    elif re.match(r"[^/\\]{2,}:", url):
        path = url.partition(":")[2]
    else:
        local, path = True, url
    if not local:
        # What is left of a proxied URL can still hold "user:token@host/".
        path = re.sub(r"^.*[^/@]@[^/]+/", "", path)
    path = path.strip("/").removesuffix(".git").lower()
    return f"/{path}" if local and path else path


def _git_origin(root: Path) -> str | None:
    """The git address of the repository ``root`` is in, and where in it, or None."""
    top = next((folder for folder in (root, *root.parents) if (folder / ".git").exists()), None)
    if top is None:
        return None
    git = top / ".git"
    try:
        if git.is_file():
            # A worktree or submodule. Only a worktree has a commondir, which
            # leads to the config it shares with the main checkout.
            git = top / git.read_text(encoding="utf-8").strip().removeprefix("gitdir:").strip()
            if (git / "commondir").is_file():
                git = git / (git / "commondir").read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    address = _address(_remote_url(git / "config") or "")
    if not address:
        return None
    # One repository can hold several projects, even several with the same name.
    inside = root.relative_to(top).as_posix()
    return address if inside == "." else f"{address}#{inside}"


def _project_name(root: Path) -> str | None:
    main = _main_checkout(root)
    folder = main if main is not None and main.name else root
    if not folder.name:
        return None
    name = ProjectName(folder.name)
    if folder.name != root.name:
        name.worktree_folder = root.name
    name.origin = _git_origin(folder)
    name.folder = str(folder)
    return name


def project_from_cwd(cwd: str | None, max_depth: int = 6) -> str | None:
    """Resolve a project name from cwd by walking up looking for project markers.

    Returns the basename of the directory containing the first marker found. A
    linked git worktree counts as its main checkout, so work on a branch in its
    own folder shares the project's memories.
    Returns None if cwd is unset or no marker is found within ``max_depth``
    parents. Falling back to ``Path(cwd).name`` would mis-tag cases like
    ``~/code/personal`` where the basename ("personal") is not actually a
    project — better to return None, which stores and looks up memories without
    a project, than to bury the memory under a tag it can never be recalled by.

    The path is canonicalized (symlinks resolved) before the name is derived, so
    a repo reached through a differently-named symlink alias yields the same
    project name as its physical path. Every consumer keys on this name — recall
    tagging, capture tagging, and the per-project capture deny-list — so
    they must agree; a symlink-dependent name would let the exact-string deny-list
    be silently bypassed. The CLI side already sees physical paths via
    ``os.getcwd()``, so this makes the hook side (whose payload cwd can be an
    unresolved alias) agree with it.
    """
    if not cwd:
        return None
    start = Path(cwd)
    if not start.is_absolute():
        return start.name or None
    # realpath() never raises (unlike strict resolve) and canonicalizes symlinks
    # even when the tail does not exist — safe on any hook payload cwd.
    current = Path(os.path.realpath(start))
    for _ in range(max_depth):
        for marker in PROJECT_MARKERS:
            if (current / marker).exists():
                return _project_name(current)
        if current.parent == current:
            break
        current = current.parent
    return None


def stored_project_names(project: str | None) -> list[str]:
    """The names this project's memories are stored under.

    In a git worktree that is also the worktree's folder name, which earlier
    versions used as the project.
    """
    if not project:
        return []
    folder = getattr(project, "worktree_folder", None)
    if not folder:
        return [project]
    older = ProjectName(folder)
    older.origin, older.folder = project.origin, project.folder
    return [project, older]


def in_current_project(name: str | None, current: str | None) -> str | None:
    """``name``, as the current project when that is the one it names.

    Someone who types or passes "api" while working in a folder called that
    means this one, not every folder with the name.
    """
    return next((known for known in stored_project_names(current) if known == name), name)
