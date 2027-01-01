"""The sync question, asked by `poppy setup trags` and `poppy sync choose`, and the
commands that change the answer. What the answer means is in ``poppy/sync/choice.py``.
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import click

from poppy.config import load_config
from poppy.project import project_from_cwd
from poppy.runtime import get_engine, get_poppy_dir

# poppy.sync loads the HTTP client, and every hook runs this CLI, so each function
# imports it for itself.
if TYPE_CHECKING:
    from poppy.sync.choice import ProjectCount, SyncChoice

NO_PROJECT = "(no project)"
DISCLOSURE = (
    "Sync sends your memories to Trags, so you can use them on other machines\n"
    "and in the Claude app. They are stored on Trags, and Trags can read them."
)


def choice_options(command):
    """The options that answer the question without a terminal."""
    for option in (
        click.option("--leave-out-no-project", is_flag=True, help="Leave out memories that have no project."),
        click.option("--leave-out", multiple=True, metavar="NAME", help="Leave out this project. Can be repeated."),
        click.option("--all", "everything", is_flag=True, help="Sync every project."),
    ):
        command = option(command)
    return command


def _interactive() -> bool:
    # sys.stdin is None when the command starts with stdin closed.
    return sys.stdin is not None and sys.stdin.isatty()


def _counted(rows: list[ProjectCount]) -> str:
    projects = sum(1 for row in rows if row.name and row.memories)
    total = sum(row.memories for row in rows)
    text = f"{total} {'memory' if total == 1 else 'memories'} in {projects} project{'' if projects == 1 else 's'}"
    if any(row.name is None and row.memories for row in rows):
        text += ", and some without a project" if projects else ""
    return text


def _select(rows: list[ProjectCount], picked: list[int]) -> SyncChoice:
    from poppy.sync.choice import SyncChoice

    chosen = [rows[number - 1] for number in picked]
    return SyncChoice(
        left_out=tuple(row.name for row in chosen if row.name),
        no_project=any(row.name is None for row in chosen),
    )


def _ask(rows: list[ProjectCount], current: SyncChoice) -> SyncChoice:
    from poppy.sync.choice import SyncChoice

    click.echo(f"\n{DISCLOSURE}\n")
    labels = current.left_out_labels()
    if rows:
        width = max(len(row.label) for row in rows)
        for number, row in enumerate(rows, 1):
            mark = "  left out now" if current.leaves_out(row.name) else ""
            click.echo(f"  {number:>2}  {row.label:<{width}}  {row.memories:>5}{mark}")
        click.echo(f"\n{_counted(rows)}. New projects sync too.\n")
    else:
        click.echo("Nothing is saved on this machine yet. New memories will sync, from every project.\n")

    if labels:
        text = (
            "Press Enter to keep this, type the numbers to leave out instead (2 4),\n"
            "'all' to sync everything, or q to stop"
        )
    elif rows:
        text = "Press Enter to sync everything, type numbers to leave out (2 4), or q to stop"
    else:
        text = "Press Enter to continue, or q to stop"

    while True:
        answer = click.prompt(text, default="", show_default=False).strip().lower()
        if answer == "q":
            click.echo("Stopped. Nothing was changed.")
            raise click.exceptions.Exit(1)
        if not answer:
            return SyncChoice(left_out=current.left_out, no_project=current.no_project)
        if answer == "all":
            return SyncChoice()
        words = answer.replace(",", " ").split()
        if words and all(word.isdecimal() and 1 <= int(word) <= len(rows) for word in words):
            return _select(rows, [int(word) for word in words])
        click.echo("That is not in the list. Type only the numbers, with spaces between them.")


def decide(
    poppy_dir: Path,
    url: str,
    *,
    everything: bool,
    leave_out: tuple[str, ...],
    leave_out_no_project: bool,
    command: str,
    keep_answer: bool = False,
) -> tuple[SyncChoice, list[ProjectCount]]:
    """The person's answer for ``url``, from the options or by asking. Saves nothing.

    With no option and no terminal this stops, unless ``keep_answer`` is set and
    the question was already answered for this server.
    """
    from poppy.sync import choice as sync_choice
    from poppy.sync.choice import SyncChoice, project_key

    if everything and (leave_out or leave_out_no_project):
        raise click.UsageError("--all can't be combined with --leave-out or --leave-out-no-project.")
    given = everything or leave_out or leave_out_no_project
    try:
        current = sync_choice.read(poppy_dir)
    except sync_choice.SyncChoiceError:
        if leave_out or leave_out_no_project or not (given or _interactive()):
            # An option adds to the saved list, and that list is gone.
            raise click.ClickException(
                "The saved list of projects to sync cannot be read. "
                "Run `poppy sync choose` in a terminal to choose again."
            ) from None
        click.echo("The saved list of projects to sync cannot be read, so please choose again.")
        current = SyncChoice()

    if not given and not _interactive() and not (keep_answer and current.answered(url)):
        raise click.UsageError(
            "Sync sends the memories on this machine to Trags, so a person has to choose what to send. "
            "Ask them, then run one of these:\n"
            f"  {command} --all\n"
            f"  {command} --leave-out NAME\n"
            f"  {command} --leave-out-no-project\n"
            "`poppy sync projects` lists the projects."
        )

    rows = sync_choice.count_projects(get_engine(poppy_dir).list_all(filters=None, limit=10**9), current)
    if everything:
        return SyncChoice(), rows
    if given:
        known = {project_key(row.name): row.name for row in rows if row.name}
        unknown = [name for name in leave_out if project_key(name) not in known]
        if unknown:
            # A typo here would upload the very project the person wanted to keep.
            raise click.UsageError(
                f"No memories are filed under {', '.join(unknown)}. "
                f"Projects here: {', '.join(known.values()) or 'none'}. "
                "To leave out a project before saving anything in it, run `poppy sync leave-out --project NAME` first."
            )
        # Added to what is left out already. Only --all or `sync include` brings a project back.
        names = {project_key(name): name for name in [*leave_out, *current.left_out]}
        return SyncChoice(left_out=tuple(names.values()), no_project=leave_out_no_project or current.no_project), rows
    if not _interactive():
        return SyncChoice(left_out=current.left_out, no_project=current.no_project), rows
    return _ask(rows, current), rows


def start_sync(poppy_dir: Path, answer: SyncChoice, rows: list[ProjectCount]) -> None:
    """Start uploading what was agreed, and say so."""
    from poppy.sync.auto import trigger

    count = sum(row.memories for row in rows if not answer.leaves_out(row.name))
    what = f"{count} {'memory' if count == 1 else 'memories'}"
    left_out = answer.left_out_labels()
    suffix = f" Left out: {', '.join(left_out)}." if left_out else ""
    if trigger(poppy_dir):
        click.echo(f"  Syncing {what} in the background.{suffix}")
        click.echo("  See how it goes: poppy sync status")
    else:
        click.echo(f"  {what} ready to sync.{suffix}")
        click.echo("  Try: poppy sync run")


def _count_text(count: int) -> str:
    return f"{count} {'memory' if count == 1 else 'memories'}"


def left_out_keys(poppy_dir: Path) -> set[str]:
    """The projects left out now. Empty when the list is damaged."""
    from poppy.sync import choice as sync_choice

    try:
        return sync_choice.read(poppy_dir).left_out_keys()
    except sync_choice.SyncChoiceError:
        return set()


def offer_removal(poppy_dir: Path, keys: set[str], label: str, *, remove: bool = False) -> None:
    """Say what a newly left-out project still has on Trags, and offer to remove it.

    Removing reaches the person's other machines, so it needs a yes here or
    ``remove``, which stands for --remove-from-trags.
    """
    from poppy.config import resolve_trags_api_key
    from poppy.sync import TragsClient, TragsError, removal
    from poppy.tombstones import TombstoneStore

    here = removal.ids_here(get_engine(poppy_dir), keys)
    config = load_config(poppy_dir)
    api_key = resolve_trags_api_key(config)
    if not here or not api_key:
        if remove and here:
            raise click.ClickException("Nothing was removed from Trags: no Trags API key is set.")
        return
    command = f"poppy sync leave-out --project {shlex.quote(label)} --remove-from-trags"
    if label == NO_PROJECT:
        command = "poppy sync leave-out --no-project --remove-from-trags"
    elif ", " in label:
        command = "poppy sync leave-out --project NAME --remove-from-trags"
    tombstones = TombstoneStore(poppy_dir / "memories.db")
    with TragsClient(base_url=config.trags_api_url, api_key=api_key) as client:
        try:
            there = removal.still_on_server(client, here)
            if not there:
                if remove:
                    click.echo(f"None of this machine's memories from {label} are on Trags.")
                return
            count = _count_text(len(there))
            click.echo(f"\n{count} from {label} {'is' if len(there) == 1 else 'are'} already on Trags.")
            click.echo(
                "If you remove them there, this machine keeps its copies. Your other synced machines lose\n"
                "theirs: they move to Trash and can be restored for 7 days. Trags wipes the text after 7 days."
            )
            if not remove:
                if not _interactive():
                    click.echo(f"To remove them, run: {command}")
                    return
                if not click.confirm("Remove them from Trags?", default=False):
                    click.echo(f"They stay on Trags. To remove them later, run: {command}")
                    return
            removal.remove(there, tombstones, client, on_wait=print_wait)
        except TragsError as exc:
            message = f"Could not reach or finish on Trags: {exc}\nTo remove what is still there, run: {command}"
            if remove:
                raise click.ClickException(message) from exc
            click.echo(message, err=True)
            return
    click.echo(f"Removed {count} from Trags. This machine keeps its copies.")


def offer_newly_left_out(poppy_dir: Path, before: set[str], answer: SyncChoice) -> None:
    from poppy.sync.choice import project_key

    new = [label for label in answer.left_out if project_key(label) not in before]
    if answer.no_project and "" not in before:
        new.append(NO_PROJECT)
    keys = {"" if label == NO_PROJECT else project_key(label) for label in new}
    if keys:
        offer_removal(poppy_dir, keys, ", ".join(new))


def print_wait(seconds: float, done: int, total: int) -> None:
    click.echo(f"  Trags asked to slow down. {done} of {total} sent, continuing in {seconds:.0f} s.", err=True)


def waiting_note(poppy_dir: Path, url: str) -> str | None:
    """Why nothing is uploaded, when that is because nobody has answered."""
    from poppy.sync import choice as sync_choice

    try:
        if sync_choice.read(poppy_dir).answered(url):
            return None
    except sync_choice.SyncChoiceError as exc:
        return str(exc)
    return "Nothing is uploaded until you choose what to sync. Run `poppy sync choose`."


@click.command("choose")
@choice_options
def choose(everything: bool, leave_out: tuple[str, ...], leave_out_no_project: bool):
    """Choose which projects sync, as `poppy setup trags` asks."""
    from poppy.sync import choice as sync_choice

    poppy_dir = get_poppy_dir()
    url = load_config(poppy_dir).trags_api_url
    answer, rows = decide(
        poppy_dir,
        url,
        everything=everything,
        leave_out=leave_out,
        leave_out_no_project=leave_out_no_project,
        command="poppy sync choose",
    )
    before = left_out_keys(poppy_dir)
    sync_choice.save_answer(poppy_dir, url, answer)
    click.echo("Saved.")
    offer_newly_left_out(poppy_dir, before, answer)
    start_sync(poppy_dir, answer, rows)


@click.command("projects")
def projects():
    """List projects, how many memories each has, and whether they sync."""
    from poppy.sync import choice as sync_choice

    poppy_dir = get_poppy_dir()
    url = load_config(poppy_dir).trags_api_url
    choice = sync_choice.read(poppy_dir)
    rows = sync_choice.count_projects(get_engine(poppy_dir).list_all(filters=None, limit=10**9), choice)
    if not rows:
        click.echo("Nothing is saved on this machine yet.")
    else:
        width = max(len(row.label) for row in rows)
        for row in rows:
            state = "left out" if choice.leaves_out(row.name) else "syncs" if choice.answered(url) else "waiting"
            click.echo(f"  {row.label:<{width}}  {row.memories:>5}  {state}")
    if note := waiting_note(poppy_dir, url):
        click.echo(note)


def _target(project: str | None, no_project: bool) -> tuple[list[str], str]:
    """The project names to change, and what to call them."""
    from poppy.sync.choice import NO_PROJECT_LABEL, project_key

    if project and no_project:
        raise click.UsageError("--project and --no-project can't be combined.")
    if no_project:
        return [], NO_PROJECT_LABEL
    if project and project_key(project):
        return [project], project
    found = project_from_cwd(os.getcwd()) if project is None else None
    if not found:
        raise click.UsageError(
            "Could not identify a project for the current directory. Run this inside a project, "
            "or pass --project NAME or --no-project."
        )
    # Older memories from a git worktree are filed under the folder's own name.
    folder = getattr(found, "worktree_folder", None)
    return [str(found), *([folder] if folder else [])], str(found)


_project_option = click.option("--project", default=None, metavar="NAME", help="Defaults to the project you are in.")
_no_project_option = click.option("--no-project", is_flag=True, help="The memories that have no project.")


@click.command("leave-out")
@_project_option
@_no_project_option
@click.option("--remove-from-trags", is_flag=True, help="Also remove what this machine already synced, without asking.")
def leave_out_command(project: str | None, no_project: bool, remove_from_trags: bool):
    """Keep a project on this machine only."""
    from poppy.sync import choice as sync_choice
    from poppy.sync.choice import project_key

    names, label = _target(project, no_project)
    poppy_dir = get_poppy_dir()
    sync_choice.leave_out(poppy_dir, names, no_project=no_project)

    keys = {project_key(name) for name in names} or {""}
    memories = get_engine(poppy_dir).list_all(filters=None, limit=10**9)
    here = {memory.id for memory in memories if project_key(memory.project) in keys}
    click.echo(f"{label} no longer syncs on this machine. Changes stay here, and changes on Trags don't come in.")
    if not here:
        click.echo("No memories on this machine are filed under that name yet.")
    click.echo(
        "A machine that still syncs it keeps sending its own memories, so leave it out there too. "
        "Undo with `poppy sync include`."
    )
    offer_removal(poppy_dir, keys, label, remove=remove_from_trags)


@click.command("include")
@_project_option
@_no_project_option
def include_command(project: str | None, no_project: bool):
    """Sync a left-out project again, with everything saved in the meantime."""
    from poppy.sync import choice as sync_choice
    from poppy.sync.auto import trigger

    names, label = _target(project, no_project)
    poppy_dir = get_poppy_dir()
    url = load_config(poppy_dir).trags_api_url
    if not sync_choice.include(poppy_dir, url, names, no_project=no_project):
        click.echo(f"{label} was not left out.")
        return
    click.echo(f"{label} syncs again. Memories you removed from Trags when you left it out go back.")
    click.echo("What was forgotten on Trags or another machine in the meantime moves to Trash here.")
    if note := waiting_note(poppy_dir, url):
        click.echo(note)
    elif not trigger(poppy_dir):
        click.echo("Try: poppy sync run")


COMMANDS = (choose, projects, leave_out_command, include_command)
