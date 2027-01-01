"""Which project an MCP client works in, so a search can stay inside it.

A client that starts ``poppy serve`` starts it in its own working folder. The
shared daemon has no such folder, so the forwarder sends the project along.
"""

from __future__ import annotations

from urllib.parse import parse_qs, urlencode

from poppy.project import ProjectName

PROJECT_HEADER = "X-Poppy-Project"
_DETAILS = ("worktree_folder", "origin", "folder")


def encode_project(project: str) -> str:
    # Header values are ASCII, and folder names can hold anything.
    details = {key: getattr(project, key, None) for key in _DETAILS}
    return urlencode({"name": str(project), **{key: value for key, value in details.items() if value}})


def project_from_context(ctx: object) -> ProjectName | None:
    """The project the forwarder named for this request, if any."""
    request = getattr(getattr(ctx, "request_context", None), "request", None)
    fields = parse_qs(request.headers.get(PROJECT_HEADER, "")) if request is not None else {}
    if "name" not in fields:
        return None
    project = ProjectName(fields["name"][0])
    for key in _DETAILS:
        if key in fields:
            setattr(project, key, fields[key][0])
    return project
