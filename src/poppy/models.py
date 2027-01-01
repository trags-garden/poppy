from dataclasses import dataclass
from datetime import datetime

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
    # Memories in any of these projects, and those saved without a project.
    current_projects: tuple[str, ...] = ()

    def project_sql(self, column: str = "project") -> tuple[list[str], list[str]]:
        """SQL conditions and their values for which projects to include."""
        clauses: list[str] = []
        params: list[str] = []
        if self.project:
            clauses.append(f"{column} = ?")
            params.append(self.project)
        if self.without_project:
            clauses.append(f"({column} IS NULL OR {column} = '')")
        if self.current_projects:
            marks = ", ".join("?" for _ in self.current_projects)
            clauses.append(f"({column} IS NULL OR {column} = '' OR {column} IN ({marks}))")
            params.extend(self.current_projects)
        return clauses, params


@dataclass
class ScoredMemory:
    memory: Memory
    score: float
    # Keyword ranks are not cross-encoder logits and cannot use semantic floors.
    keyword_only: bool = False
