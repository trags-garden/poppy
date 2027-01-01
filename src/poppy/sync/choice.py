"""What this machine may upload to Trags: the person's answer, and the projects left out.

Kept in ``config.json`` under ``sync_choice``, because ``sync_state.json`` can
be deleted to reset sync and the answer must survive that:

```json
{"servers": ["https://api.trags.ai"], "left_out": ["client-acme"], "no_project": false}
```

``servers`` holds the servers the question was answered for. Nothing is uploaded
to any other server. ``no_project`` is true when memories without a project are
left out.

Two rules keep this safe. A value that cannot be read stops sync instead of
counting as "everything". And an install that uploaded before this question
existed counts as having answered "everything", once: the record written then
ends that, so a pull or an empty push can never pass for an answer later.
"""

from __future__ import annotations

import json
import uuid
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from poppy.config import CONFIG_FILENAME, PoppyConfig, update_config
from poppy.errors import ConfigError, PoppyError
from poppy.sync.state import load, mutate_remote, normalize_remote_url

if TYPE_CHECKING:
    from poppy.models import Memory

NO_PROJECT_LABEL = "(no project)"


class SyncChoiceError(PoppyError):
    """The saved choice is damaged, so nobody can say what may be uploaded."""

    def __init__(self) -> None:
        super().__init__(
            "The saved list of projects to sync cannot be read, so nothing syncs. Run `poppy sync choose`."
        )


def project_key(project: str | None) -> str:
    """One key per project, ignoring case as trags.ai does. Empty means no project."""
    return (project or "").strip().lower().rstrip("/")


@dataclass(frozen=True)
class SyncChoice:
    servers: tuple[str, ...] = ()
    left_out: tuple[str, ...] = ()
    no_project: bool = False

    def answered(self, url: str) -> bool:
        return normalize_remote_url(url) in self.servers

    def leaves_out(self, project: str | None) -> bool:
        key = project_key(project)
        return key in {project_key(name) for name in self.left_out} if key else self.no_project

    def may_upload(self, project: str | None, url: str) -> bool:
        return self.answered(url) and not self.leaves_out(project)

    def left_out_labels(self) -> list[str]:
        return [*self.left_out, *([NO_PROJECT_LABEL] if self.no_project else [])]

    def left_out_keys(self) -> set[str]:
        return {project_key(name) for name in self.left_out} | ({""} if self.no_project else set())


def _parse(raw: object) -> SyncChoice:
    if not isinstance(raw, dict):
        raise SyncChoiceError()
    servers, left_out, no_project = raw.get("servers"), raw.get("left_out"), raw.get("no_project")
    for names in (servers, left_out):
        if not isinstance(names, list) or not all(isinstance(name, str) and name.strip() for name in names):
            raise SyncChoiceError()
    if not isinstance(no_project, bool):
        raise SyncChoiceError()
    return SyncChoice(tuple(normalize_remote_url(url) for url in servers), tuple(left_out), no_project)


def _uploaded_before(poppy_dir: Path) -> SyncChoice:
    """The choice of an install with no record: every server it has pushed to is answered.

    Only a push counts. A pull alone uploads nothing, so it is no evidence that
    the person was fine with uploading.
    """
    return SyncChoice(
        tuple(
            url
            for url, remote in load(poppy_dir).remotes.items()
            if remote.last_pushed_at or remote.pushed_count or remote.push_watermark_v
        )
    )


def read(poppy_dir: Path) -> SyncChoice:
    """The choice as it is on disk now. Raises rather than guess.

    Reads the file directly: push asks again before every upload, and a full
    config load can touch the keychain.
    """
    path = poppy_dir / CONFIG_FILENAME
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        data = {}
    except (OSError, ValueError) as exc:
        raise ConfigError(path, str(exc)) from exc
    if not isinstance(data, dict):
        raise ConfigError(path, "expected a JSON object")
    raw = data.get("sync_choice")
    return _uploaded_before(poppy_dir) if raw is None else _parse(raw)


def _stored(config: PoppyConfig) -> SyncChoice:
    return _uploaded_before(config.poppy_dir) if config.sync_choice is None else _parse(config.sync_choice)


def _store(config: PoppyConfig, choice: SyncChoice) -> None:
    config.sync_choice = {
        "servers": list(choice.servers),
        "left_out": list(choice.left_out),
        "no_project": choice.no_project,
    }


def settle(poppy_dir: Path) -> SyncChoice:
    """``read``, writing the record first if there is none yet.

    Push calls this before it saves any state, since that state would otherwise
    look like an earlier upload.
    """
    path = poppy_dir / CONFIG_FILENAME
    choice = read(poppy_dir)
    try:
        recorded = json.loads(path.read_text()).get("sync_choice") is not None
    except FileNotFoundError:
        recorded = False
    if recorded:
        return choice

    def record(config: PoppyConfig) -> SyncChoice:
        current = _stored(config)
        _store(config, current)
        return current

    return update_config(poppy_dir, record)


def _owe(poppy_dir: Path, url: str, keys: Iterable[str]) -> None:
    """Note that these projects need a full pass, since both watermarks moved on without them."""
    keys = list(keys)
    if not keys:
        return

    def note(remote) -> None:
        for key in keys:
            # A new token each time, so a sync already running can't settle a
            # debt it took on before this.
            remote.owed_push[key] = remote.owed_pull[key] = uuid.uuid4().hex

    for server in {normalize_remote_url(url), *load(poppy_dir).remotes}:
        mutate_remote(poppy_dir, server, note)


def prepare_answer(poppy_dir: Path, url: str, answer: SyncChoice) -> None:
    """Before saving ``answer``, note what it brings back. Too early only costs a retry."""
    try:
        before = read(poppy_dir).left_out_keys()
    except SyncChoiceError:
        # The old list is gone, so any project may have been on it.
        before = {"*"}
    _owe(poppy_dir, url, before - answer.left_out_keys())


def apply_answer(config: PoppyConfig, url: str, answer: SyncChoice) -> None:
    """Put a full answer for ``url`` into ``config``, which the caller is saving."""
    try:
        servers = _stored(config).servers
    except SyncChoiceError:
        servers = ()
    _store(config, replace(answer, servers=tuple(dict.fromkeys([*servers, normalize_remote_url(url)]))))


def save_answer(poppy_dir: Path, url: str, answer: SyncChoice) -> None:
    prepare_answer(poppy_dir, url, answer)
    update_config(poppy_dir, lambda config: apply_answer(config, url, answer))


def leave_out(poppy_dir: Path, projects: Iterable[str], *, no_project: bool = False) -> None:
    def change(config: PoppyConfig) -> None:
        current = _stored(config)
        names = {project_key(name): name for name in [*projects, *current.left_out]}
        _store(config, replace(current, left_out=tuple(names.values()), no_project=current.no_project or no_project))

    update_config(poppy_dir, change)


def include(poppy_dir: Path, url: str, projects: Iterable[str], *, no_project: bool = False) -> bool:
    """Sync these again. Returns False when none of them was left out."""
    keys = {project_key(name) for name in projects} | ({""} if no_project else set())
    back = keys & read(poppy_dir).left_out_keys()
    if not back:
        return False
    _owe(poppy_dir, url, back)

    def change(config: PoppyConfig) -> None:
        current = _stored(config)
        kept = tuple(name for name in current.left_out if project_key(name) not in keys)
        _store(config, replace(current, left_out=kept, no_project=current.no_project and not no_project))

    update_config(poppy_dir, change)
    return True


@dataclass(frozen=True)
class ProjectCount:
    name: str | None
    memories: int

    @property
    def label(self) -> str:
        return self.name or NO_PROJECT_LABEL


def count_projects(memories: Iterable["Memory"], choice: SyncChoice) -> list[ProjectCount]:
    """Memories per project, most first, then those without a project.

    Includes left-out projects that hold nothing yet, or they could not be seen.
    """
    spellings: dict[str, Counter[str]] = {project_key(name): Counter({name: 0}) for name in choice.left_out}
    without = 0
    for memory in memories:
        if key := project_key(memory.project):
            spellings.setdefault(key, Counter())[memory.project] += 1
        else:
            without += 1
    rows = [ProjectCount(names.most_common(1)[0][0], names.total()) for names in spellings.values()]
    rows.sort(key=lambda row: (-row.memories, project_key(row.name)))
    if without or choice.no_project:
        rows.append(ProjectCount(None, without))
    return rows
