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
from pathlib import Path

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
    """A project name that remembers the worktree folder it was resolved from.

    Earlier versions used a worktree's folder name as its project, so stored
    memories and the capture deny-list can still hold that name. Carrying it
    here lets both keep working without every caller passing a second value.
    """

    worktree_folder: str | None = None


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


def _project_name(root: Path) -> str | None:
    main = _main_checkout(root)
    if main is None or not main.name or main.name == root.name:
        return root.name or None
    name = ProjectName(main.name)
    name.worktree_folder = root.name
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
    return [project, folder] if folder else [project]
