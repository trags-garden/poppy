"""Which project an MCP client works in, so a search can stay inside it.

A client that starts ``poppy serve`` starts it in its own working folder. The
shared daemon has no such folder, so the forwarder sends the project along.
"""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import quote, unquote

PROJECTS_HEADER = "X-Poppy-Projects"


def encode_projects(projects: Iterable[str]) -> str:
    # Header values are ASCII, and folder names can hold anything, commas included.
    return ",".join(quote(name, safe="") for name in projects)


def projects_from_context(ctx: object) -> tuple[str, ...]:
    """The projects the forwarder named for this request, or none."""
    request = getattr(getattr(ctx, "request_context", None), "request", None)
    value = request.headers.get(PROJECTS_HEADER, "") if request is not None else ""
    return tuple(unquote(name) for name in value.split(",") if name)
