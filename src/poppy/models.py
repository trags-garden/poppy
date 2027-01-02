import unicodedata
from dataclasses import dataclass
from datetime import datetime

from poppy.project import stored_project_names

# Canonical memory types in use across the codebase: the CLI's four writable
# types (fact/decision/preference/lesson), the LLM-consolidation "summary", and
# the UI/session "context" pin. `normalize_memory_type` coerces anything else to
# the safe default on cloud ingest and when rendering stored session notes.
# MCP writes reject types outside this set.
WRITABLE_MEMORY_TYPES: tuple[str, ...] = ("fact", "decision", "preference", "lesson")
MEMORY_TYPES: frozenset[str] = frozenset((*WRITABLE_MEMORY_TYPES, "summary", "context"))
DEFAULT_MEMORY_TYPE = "fact"


def normalize_memory_type(value: str | None) -> str:
    """Return a canonical memory type, coercing unknown/empty values to the default."""
    if value is None:
        return DEFAULT_MEMORY_TYPE
    candidate = value.strip().lower()
    return candidate if candidate in MEMORY_TYPES else DEFAULT_MEMORY_TYPE


def renderable_memory_fields(memory_type: str | None, content: str) -> tuple[str, str]:
    """Return normalized fields safe to render as a single memory bullet."""
    flattened_type = " ".join(memory_type.split()) if memory_type is not None else None
    return normalize_memory_type(flattened_type), " ".join(content.split())


def shorten(text: str, limit: int) -> str:
    """Cut ``text`` to at most ``limit`` characters, ending in ``…``, between words.

    Half a number, path or identifier still reads as a real one: port 54321 cut
    to "54…" is a different port. So a word that does not fit is left out whole,
    even when it is the only one. Chinese, Japanese and Korean text has few or no
    spaces, so it can be cut next to any of its characters.
    """
    if len(text) <= limit:
        return text
    for cut in range(limit - 1, 0, -1):
        around = text[cut - 1 : cut + 1]
        if any(c.isspace() or unicodedata.east_asian_width(c) in "WF" for c in around):
            return text[:cut].rstrip() + "…"
    return "…"


@dataclass
class Source:
    type: str  # claude-code | cursor | manual | obsidian
    session_id: str | None
    timestamp: datetime


@dataclass
class Memory:
    id: str
    content: str
    memory_type: str  # fact | decision | preference | lesson | context
    source: Source
    project: str | None
    related_to: list[str]
    created_at: datetime
    updated_at: datetime
    confidence: float = 1.0
    expires_at: datetime | None = None


@dataclass
class Filters:
    project: str | None = None
    since: datetime | None = None
    memory_type: str | None = None
    min_confidence: float | None = None
    include_expired: bool = False
    # Only memories saved without a project. ``project=None`` means "any project".
    without_project: bool = False
    # The project being worked in: its memories, and those saved without a project.
    current_project: str | None = None

    def project_sql(self, table: str = "memories") -> tuple[list[str], list[str]]:
        """SQL conditions and their values for which projects to include.

        A project that carries its git address leaves out memories known to come
        from another repository whose folder has the same name.
        """
        clauses: list[str] = []
        params: list[str] = []
        column = f"{table}.project"
        if self.project:
            clauses.append(f"{column} = ?")
            params.append(self.project)
        if self.without_project:
            clauses.append(f"({column} IS NULL OR {column} = '')")
        if self.current_project:
            names = stored_project_names(self.current_project)
            marks = ", ".join("?" for _ in names)
            clauses.append(f"({column} IS NULL OR {column} = '' OR {column} IN ({marks}))")
            params.extend(names)
        named = self.project or self.current_project
        if origin := getattr(named, "origin", None):
            # Addresses this folder had before count as well: a repository that
            # moves to another owner keeps its memories.
            clauses.append(
                f"""NOT EXISTS (
                    SELECT 1 FROM memory_origins o
                    WHERE o.id = {table}.id AND o.project = {column} AND o.origin <> ?
                    AND o.origin NOT IN (SELECT origin FROM memory_origins WHERE folder = ?))"""
            )
            params.extend((origin, named.folder))
        return clauses, params


@dataclass
class ScoredMemory:
    memory: Memory
    score: float
    # Keyword ranks are not cross-encoder logits and cannot use semantic floors.
    keyword_only: bool = False
