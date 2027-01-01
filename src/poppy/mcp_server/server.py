import asyncio
import datetime
from collections import deque
from collections.abc import Callable
from pathlib import Path

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from poppy import __version__
from poppy.engine.interface import RetrievalEngine
from poppy.mcp_server.scope import project_from_context
from poppy.models import MEMORY_TYPES, Filters, renderable_memory_fields
from poppy.paths import ensure_poppy_dir
from poppy.project import in_current_project
from poppy.runtime import get_engine
from poppy.sources import client_name_from_context
from poppy.sources import resolve_source as _resolve_source
from poppy.write_flow import RememberResult


def _conflicts_payload(result: RememberResult) -> list[dict]:
    """Serialize a remember flow's conflicts for the MCP JSON contract.

    A detection error surfaces as a single ``{"error": ...}`` entry (the write
    still proceeded); otherwise one entry per detected conflict.
    """
    if result.conflict_error:
        return [{"error": result.conflict_error}]
    return [
        {
            "id": c.memory.id,
            "confidence": c.confidence,
            "reason": c.reason,
            "content": c.memory.content,
        }
        for c in result.conflicts
    ]


# Output bounds: a single tool call must not dump the whole store into
# the calling agent's context. `recall` per-memory content is already budgeted
# by the assembly layer; these clamp the surfaces that layer doesn't:
# the result count on every search, the batch size on `recall_full`, and the
# per-memory content on `context` (which otherwise emits full content uncapped).
MAX_RECALL_LIMIT = 50
MAX_RECALL_FULL_IDS = 100
CONTEXT_CONTENT_BUDGET = 500


def _clamp_limit(limit: int) -> int:
    """Bound a caller-supplied result count to [1, MAX_RECALL_LIMIT]."""
    if limit < 1:
        return 1
    return min(limit, MAX_RECALL_LIMIT)


def _truncate_content(content: str, budget: int = CONTEXT_CONTENT_BUDGET) -> str:
    if len(content) > budget:
        return content[: budget - 1].rstrip() + "…"
    return content


def _close_note(saved: list[dict]) -> str:
    """Show an agent the older memories close to what it just saved, and how to hide them."""
    new_ids = {r["id"] for r in saved}
    lines = [
        f"  {m['id']} (close to {r['id']}): {_truncate_content(renderable_memory_fields('fact', m['content'])[1])}"
        for r in saved
        for m in r.get("close", [])
        if m["id"] not in new_ids
    ]
    if not lines:
        return ""
    return (
        "\nOlder memories close to it. If a new one makes one of these untrue or already says everything in it, "
        "call forget with that id and replaced_by set to the new id. Otherwise leave it. "
        "Read one that ends in … with recall_full first:\n" + "\n".join(lines)
    )


def _parameter_error(exc: ValueError) -> str:
    return str(exc).replace("--ttl", "ttl").replace("--expires-at", "expires_at").replace("--since", "since")


def _validate_memory_type(memory_type: str) -> None:
    if memory_type not in MEMORY_TYPES:
        raise ValueError(f"memory_type must be one of: {', '.join(sorted(MEMORY_TYPES))}")


def _resolve_tool_expiry(ttl: str | None, expires_at: str | None) -> datetime.datetime | None:
    from poppy.lifecycle import resolve_expiry

    try:
        return resolve_expiry(ttl, expires_at)
    except ValueError as exc:
        parameter = "ttl" if ttl is not None else "expires_at"
        raise ValueError(f"{parameter}: {_parameter_error(exc)}") from exc


class PoppyMcpServer:
    """Core logic for Poppy MCP tools. Used by both MCP server and tests."""

    def __init__(
        self,
        poppy_dir: Path,
        engine: RetrievalEngine | None = None,
        source: str = "mcp",
        *,
        engine_error_sink: Callable[[str], None] | None = None,
    ) -> None:
        ensure_poppy_dir(poppy_dir)
        self._poppy_dir = poppy_dir
        # The sink fires on every keyword-only call while models are unavailable;
        # keep one notice so a long offline run doesn't grow this without bound.
        engine_errors: deque[str] = deque(maxlen=1)
        if engine is not None:
            self._engine = engine
        elif engine_error_sink is None:
            self._engine = get_engine(poppy_dir)
        else:

            def capture_engine_error(message: str) -> None:
                engine_errors.append(message)
                engine_error_sink(message)

            self._engine = get_engine(poppy_dir, error_sink=capture_engine_error)
        self._engine_error = "; ".join(engine_errors) or None
        # The configured source app. Each editor's `poppy setup` passes its own
        # (e.g. "claude-code"); the "mcp" sentinel means "unset" and defers to the
        # live clientInfo at write time (see `resolve_source`).
        self._source = source or "mcp"

    def resolve_source(self, ctx: object) -> str:
        """Resolve the source app to stamp for a memory written over `ctx`.

        Prefers an explicit configured `--source`, else the connecting client's
        normalized `clientInfo.name`, else the generic "agent" — never "mcp".
        """
        return _resolve_source(client_name=client_name_from_context(ctx), configured=self._source)

    def _record_returned(self, memories: list) -> None:
        """Count a lookup that found something towards today's ``daily_use``."""
        if memories:
            from poppy import telemetry

            telemetry.capture_daily_use(self._poppy_dir, "returned", "asked")

    async def handle_remember(
        self,
        content: str,
        memory_type: str = "fact",
        project: str | None = None,
        related_to: list[str] | None = None,
        ttl: str | None = None,
        expires_at: str | None = None,
        supersedes: str | None = None,
        check_conflicts: bool = False,
        auto_supersede: bool = False,
        source: str | None = None,
    ) -> dict:
        from poppy.write_flow import remember as _remember

        # `source` is the resolved source app from the MCP tool wrapper. Direct
        # callers (tests, importers) omit it; fall back to the configured source,
        # which still avoids ever stamping the transport string "mcp".
        resolved_source = source if source is not None else _resolve_source(client_name=None, configured=self._source)
        try:
            _validate_memory_type(memory_type)
            _resolve_tool_expiry(ttl, expires_at)
            result = _remember(
                self._engine,
                self._poppy_dir,
                content=content,
                memory_type=memory_type,
                project=project,
                related_to=related_to,
                ttl=ttl,
                expires_at=expires_at,
                supersedes=supersedes,
                check_conflicts=check_conflicts,
                auto_supersede=auto_supersede,
                source=resolved_source,
            )
        except ValueError as exc:
            return {"error": _parameter_error(exc)}
        except KeyError as exc:
            return {"error": exc.args[0]}

        conflicts_payload = _conflicts_payload(result)
        if result.mode == "check":
            # Dry-run: never write.
            return {"conflicts": conflicts_payload, "wrote": False}

        if result.superseded_id:
            out = {"id": result.memory.id, "supersedes": result.superseded_id, "tombstoned": True}
        else:
            out = {"id": result.memory.id}
        if conflicts_payload:
            out["conflicts"] = conflicts_payload
        elif not result.superseded_id:
            from poppy.capture.reconciler import close_memories

            try:
                close = await asyncio.to_thread(close_memories, self._engine, result.memory)
            except Exception:  # The memory is saved; a failed lookup must not look like a failed save.
                close = []
            if close:
                out["close"] = [{"id": m.id, "content": _truncate_content(m.content)} for m in close]
        return out

    async def handle_edit(
        self,
        id: str,
        content: str | None = None,
        memory_type: str | None = None,
        project: str | None = None,
        clear_project: bool = False,
        ttl: str | None = None,
        expires_at: str | None = None,
        clear_expiry: bool = False,
    ) -> dict:
        from poppy.lifecycle import edit_memory

        try:
            if memory_type is not None:
                _validate_memory_type(memory_type)
            new_expiry = _resolve_tool_expiry(ttl, expires_at)
        except ValueError as exc:
            return {"error": _parameter_error(exc)}
        try:
            result = await asyncio.to_thread(
                edit_memory,
                self._engine,
                id,
                content=content,
                memory_type=memory_type,
                project=project,
                project_unset=clear_project,
                expires_at=new_expiry,
                clear_expiry=clear_expiry,
                poppy_dir=self._poppy_dir,
            )
        except KeyError as exc:
            return {"error": exc.args[0]}
        except ValueError as exc:
            return {"error": _parameter_error(exc)}
        if result.changed:
            from poppy.sync.auto import trigger as _trigger_autosync

            _trigger_autosync(self._poppy_dir)
        return {
            "id": result.memory.id,
            "changed": result.changed,
            "expires_at": result.memory.expires_at.isoformat() if result.memory.expires_at else None,
        }

    async def handle_recall(
        self,
        query: str,
        project: str | None = None,
        memory_type: str | None = None,
        since: str | None = None,
        limit: int = 10,
        include_expired: bool = False,
        current_project: str | None = None,
    ) -> dict:
        # `since` goes through the same parse path as the CLI's --since
        # (ISO date/datetime or a duration like "7d"), normalized to UTC so
        # engine string comparison against stored '+00:00' timestamps is
        # correct.
        since_dt = None
        if since is not None:
            from poppy.lifecycle import parse_since

            try:
                since_dt = parse_since(since).astimezone(datetime.UTC)
            except ValueError as exc:
                return {"error": _parameter_error(exc)}
        limit = _clamp_limit(limit)
        filters = Filters(
            project=project,
            memory_type=memory_type,
            since=since_dt,
            include_expired=include_expired,
            current_project=current_project,
        )
        results = self._engine.retrieve(query, filters=filters, limit=limit)

        # Relevance floor / abstention: drop candidates whose
        # cross-encoder score doesn't clear the configured probability floor, so
        # a weak-match query returns nothing rather than padding to top-k. Floor
        # 0.0 (default) keeps everything — an exact no-op. Post-retrieve filter
        # only; engine ranking is untouched. Keyword-only results are exempt:
        # their BM25-derived scores are not on the reranker's probability scale
        # (often below 0.01), so the floor would hide every offline match.
        from poppy.config import load_config
        from poppy.relevance import clears_floor

        min_score = load_config(self._poppy_dir).recall_min_score
        if self._engine.apply_recall_score_floor:
            results = [r for r in results if r.keyword_only or clears_floor(r.score, min_score)]

        # Deterministic order: unrounded score desc, newest first on exact ties,
        # then id. Stable multi-key sort applied least-significant key first.
        results.sort(key=lambda r: r.memory.id)
        results.sort(key=lambda r: r.memory.created_at.isoformat(), reverse=True)
        results.sort(key=lambda r: r.score, reverse=True)

        # Enrich each result with the signals the calling agent needs to reason
        # over the context (score, date anchor, staleness markers). The engine
        # is untouched — this is assembly only.
        from poppy.mcp_server.assembly import lifecycle_markers, lookup_superseded

        now = datetime.datetime.now(datetime.UTC)
        superseded_ids = lookup_superseded(self._poppy_dir, [r.memory.id for r in results])
        memories = [
            {
                "id": r.memory.id,
                "content": r.memory.content,
                "memory_type": r.memory.memory_type,
                "project": r.memory.project,
                "confidence": r.memory.confidence,
                "created_at": r.memory.created_at.isoformat(),
                "score": round(r.score, 3),
                "expires_at": r.memory.expires_at.isoformat() if r.memory.expires_at else None,
                "markers": lifecycle_markers(
                    expires_at=r.memory.expires_at,
                    superseded=r.memory.id in superseded_ids,
                    now=now,
                ),
            }
            for r in results
        ]

        self._record_returned(memories)
        return {"memories": memories}

    async def handle_recall_index(
        self,
        query: str,
        project: str | None = None,
        memory_type: str | None = None,
        limit: int = 20,
        current_project: str | None = None,
    ) -> dict:
        """Return a compact index (id + snippet + score). Use before recall_full."""
        limit = _clamp_limit(limit)
        filters = Filters(project=project, memory_type=memory_type, current_project=current_project)
        results = self._engine.retrieve(query, filters=filters, limit=limit)

        # Same relevance floor as handle_recall; 0.0 default is a no-op.
        from poppy.config import load_config
        from poppy.relevance import clears_floor

        min_score = load_config(self._poppy_dir).recall_min_score
        if self._engine.apply_recall_score_floor:
            results = [r for r in results if r.keyword_only or clears_floor(r.score, min_score)]
        self._record_returned(results)
        return {
            "results": [
                {
                    "id": r.memory.id,
                    "type": r.memory.memory_type,
                    "snippet": r.memory.content[:120],
                    "score": round(r.score, 3),
                    "created_at": r.memory.created_at.isoformat(),
                }
                for r in results
            ]
        }

    async def handle_recall_full(self, ids: list[str]) -> dict:
        """Fetch full memory content for a batch of IDs."""
        # Full content is intentionally uncapped here (this is the "fetch full"
        # path), so bound the batch size instead.
        ids = ids[:MAX_RECALL_FULL_IDS]
        memories = []
        unknown_ids = []
        for mem_id in ids:
            m = self._engine.get(mem_id)
            if m is None:
                unknown_ids.append(mem_id)
                continue
            memories.append(
                {
                    "id": m.id,
                    "content": m.content,
                    "memory_type": m.memory_type,
                    "project": m.project,
                    "confidence": m.confidence,
                    "created_at": m.created_at.isoformat(),
                    "related_to": m.related_to,
                }
            )
        self._record_returned(memories)
        return {"memories": memories, "unknown_ids": unknown_ids}

    async def handle_forget(self, id: str, replaced_by: str | None = None) -> dict:
        # The core flow tombstones-before-delete (restorable and sync-visible)
        # and triggers autosync on success.
        from poppy.write_flow import forget as _forget

        try:
            result = await asyncio.to_thread(_forget, self._engine, self._poppy_dir, id, replaced_by=replaced_by)
        except (KeyError, ValueError) as exc:
            return {"error": exc.args[0]}
        return {"deleted": result.deleted}

    async def handle_consolidate(
        self,
        session_summary: str,
        facts: list[str],
        project: str | None = None,
        source: str | None = None,
    ) -> dict:
        if not session_summary.strip():
            return {"error": "session_summary must not be empty or whitespace-only"}
        for index, fact in enumerate(facts):
            if not fact.strip():
                return {"error": f"facts[{index}] must not be empty or whitespace-only"}
        memory_ids = []
        saved = []
        if session_summary:
            r = await self.handle_remember(
                content=session_summary, memory_type="summary", project=project, source=source
            )
            memory_ids.append(r["id"])
        for fact in facts:
            r = await self.handle_remember(content=fact, memory_type="fact", project=project, source=source)
            memory_ids.append(r["id"])
            saved.append(r)
        return {"memory_ids": memory_ids, "saved": saved}

    async def handle_context(
        self, project: str | None = None, limit: int = 20, current_project: str | None = None
    ) -> dict:
        """Top-N most recent memories scoped to a project, ranked by recency."""
        limit = _clamp_limit(limit)
        filters = Filters(project=project, current_project=current_project)
        memories = self._engine.list_all(filters=filters, limit=limit)
        self._record_returned(memories)
        if not memories:
            return {"context": ""}
        lines = []
        for m in memories:
            memory_type, content = renderable_memory_fields(m.memory_type, m.content)
            lines.append(f"- [{memory_type}] {_truncate_content(content)}")
        return {"context": "\n".join(lines)}


def create_mcp_server(
    poppy_dir: Path | None = None,
    source: str = "mcp",
    engine: RetrievalEngine | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    json_response: bool = False,
    stateless_http: bool = False,
    engine_error_sink: Callable[[str], None] | None = None,
    current_project: str | None = None,
) -> FastMCP:
    """Create and configure the MCP server with Poppy tools.

    ``current_project`` is what the client works in, when this process serves
    one client. It is not read from the working folder here: an app can start the
    server in a folder of its own, which would hide every memory.
    """
    poppy_dir = poppy_dir or Path.home() / ".poppy"
    handler = PoppyMcpServer(
        poppy_dir=poppy_dir,
        engine=engine,
        source=source,
        engine_error_sink=engine_error_sink,
    )

    mcp = FastMCP(
        "poppy",
        host=host,
        port=port,
        streamable_http_path="/mcp",
        json_response=json_response,
        stateless_http=stateless_http,
    )
    mcp._mcp_server.version = __version__
    # Status introspection shares this already-created engine and never constructs
    # a second holder or forces model loading.
    mcp._poppy_engine = handler._engine
    mcp._poppy_engine_error = handler._engine_error

    def working_in(ctx: Context) -> str | None:
        return current_project or project_from_context(ctx)

    def search_scope(ctx: Context, project: str | None, all_projects: bool) -> tuple[str | None, str | None]:
        """The project asked for, and the one to stay in when none was."""
        if project or all_projects:
            return in_current_project(project, working_in(ctx)), None
        return None, working_in(ctx)

    def nothing_found(message: str, scope: str | None) -> str:
        if not scope:
            return message
        return f"{message} Only searched project {str(scope)!r}. Set all_projects to search every project."

    @mcp.tool()
    async def remember(
        ctx: Context,
        content: str,
        memory_type: str = "fact",
        project: str | None = None,
        related_to: list[str] | None = None,
        ttl: str | None = None,
        expires_at: str | None = None,
        supersedes: str | None = None,
        check_conflicts: bool = False,
        auto_supersede: bool = False,
    ) -> str:
        """Store a memory. Use for facts, decisions, preferences, or lessons learned during coding.

        Args:
            content: The memory to store
            memory_type: One of: fact, decision, preference, lesson, summary, context
            project: Project name (optional, for scoping)
            related_to: IDs of related memories (optional)
            ttl: Expire after duration (e.g. "30d", "12h", "1w3d") for time-sensitive facts
            expires_at: ISO-8601 datetime to expire at (mutually exclusive with ttl)
            supersedes: ID of a memory this one replaces; the old one moves to Trash and can be restored
            check_conflicts: Dry-run LLM conflict detection only; returns candidates, writes nothing
            auto_supersede: If a high-confidence conflict (>=0.85) is found, supersede that memory
        """
        result = await handler.handle_remember(
            content,
            memory_type,
            in_current_project(project, working_in(ctx)),
            related_to,
            ttl=ttl,
            expires_at=expires_at,
            supersedes=supersedes,
            check_conflicts=check_conflicts,
            auto_supersede=auto_supersede,
            source=handler.resolve_source(ctx),
        )
        if "error" in result:
            raise ToolError(result["error"])
        if result.get("wrote") is False:
            # check_conflicts dry-run — surface the candidates only.
            cs = result.get("conflicts") or []
            if cs and "error" in cs[0]:
                return f"{cs[0]['error']} (Nothing was written.)"
            if not cs:
                return "No conflict candidates. (Nothing was written.)"
            lines = [f"{len(cs)} conflict candidate(s):"]
            for c in cs:
                lines.append(
                    f"  {c['id']}  conf={c.get('confidence', 0):.2f}  {c.get('reason') or 'No reason provided'}"
                )
            return "\n".join(lines)
        base = (
            f"Remembered: {result['id']} (supersedes {result['supersedes']})"
            if result.get("supersedes")
            else f"Remembered: {result['id']}"
        )
        cs = result.get("conflicts") or []
        if cs and "error" in cs[0]:
            base += f"\n  {cs[0]['error']}"
        elif cs:
            tail = "; ".join(f"{c['id']}@{c.get('confidence', 0):.2f}" for c in cs[:3])
            base += f"\n  ⚠ may supersede: {tail}"
        return base + _close_note([result])

    @mcp.tool()
    async def edit(
        id: str,
        content: str | None = None,
        memory_type: str | None = None,
        project: str | None = None,
        clear_project: bool = False,
        ttl: str | None = None,
        expires_at: str | None = None,
        clear_expiry: bool = False,
    ) -> str:
        """Edit a memory in place. Preserves id, created_at, and source. Bumps updated_at.

        Pass only the fields you want to change. clear_project / clear_expiry explicitly null those fields.

        Args:
            id: Memory ID to edit
            content: New content (optional)
            memory_type: New type: fact, decision, preference, lesson, summary, context (optional)
            project: New project name (optional)
            clear_project: Set project to null
            ttl: Reset expiry to a duration (e.g. "30d")
            expires_at: Reset expiry to an ISO-8601 datetime
            clear_expiry: Remove expiry: make memory permanent
        """
        result = await handler.handle_edit(
            id,
            content=content,
            memory_type=memory_type,
            project=project,
            clear_project=clear_project,
            ttl=ttl,
            expires_at=expires_at,
            clear_expiry=clear_expiry,
        )
        if "error" in result:
            raise ToolError(result["error"])
        if not result["changed"]:
            return f"No changes for {id}."
        msg = f"Updated {id}"
        if result.get("expires_at"):
            msg += f" (expires {result['expires_at']})"
        return msg

    @mcp.tool()
    async def recall(
        ctx: Context,
        query: str,
        project: str | None = None,
        memory_type: str | None = None,
        since: str | None = None,
        limit: int = 10,
        all_projects: bool = False,
    ) -> str:
        """Search memories by natural language query.

        Searches the current project, and memories saved without a project.

        Args:
            query: What to search for
            project: Search this project instead of the current one (optional)
            memory_type: Filter by type: fact, decision, preference, lesson (optional)
            since: Only memories created at or after this point: ISO date (2026-06-01) or duration (7d, 1w3d)
            limit: Max results (default 10)
            all_projects: Search every project, not only the current one. Use when the user asks for it
        """
        project, scope = search_scope(ctx, project, all_projects)
        result = await handler.handle_recall(
            query, project, memory_type, since=since, limit=limit, current_project=scope
        )
        if "error" in result:
            raise ToolError(result["error"])
        if not result["memories"]:
            # Nothing in the store, or nothing cleared the relevance floor
            # — abstain rather than pad with weak matches.
            return nothing_found("No relevant memories.", scope)
        from poppy.mcp_server.assembly import assemble_recall_context

        return assemble_recall_context(result["memories"])

    @mcp.tool()
    async def recall_index(
        ctx: Context,
        query: str,
        project: str | None = None,
        memory_type: str | None = None,
        limit: int = 20,
        all_projects: bool = False,
    ) -> str:
        """Cheap first pass: returns IDs and snippets only. Use recall_full to fetch full content for relevant IDs.

        Searches the current project, and memories saved without a project.

        Args:
            query: What to search for
            project: Search this project instead of the current one (optional)
            memory_type: Filter by type (optional)
            limit: Max results (default 20)
            all_projects: Search every project, not only the current one. Use when the user asks for it
        """
        project, scope = search_scope(ctx, project, all_projects)
        result = await handler.handle_recall_index(query, project, memory_type, limit=limit, current_project=scope)
        if not result["results"]:
            return nothing_found("No memories found.", scope)
        lines = []
        for r in result["results"]:
            lines.append(f"{r['id']} [{r['type']}] ({r['score']}): {r['snippet']}")
        return "\n".join(lines)

    @mcp.tool()
    async def recall_full(ids: list[str]) -> str:
        """Fetch full content for a batch of memory IDs returned by recall_index. Always batch.

        Args:
            ids: Memory IDs from a prior recall_index call
        """
        result = await handler.handle_recall_full(ids)
        lines = []
        for m in result["memories"]:
            project_tag = f" [{m['project']}]" if m["project"] else ""
            lines.append(f"{m['id']} [{m['memory_type']}]{project_tag}\n  {m['content']}")
        if result["unknown_ids"]:
            lines.append(f"Unknown memory IDs: {', '.join(result['unknown_ids'])}")
        if not lines:
            return "No memories found for given IDs."
        return "\n\n".join(lines)

    @mcp.tool()
    async def forget(id: str, replaced_by: str | None = None) -> str:
        """Delete a memory by ID, or hide an outdated one that a newer memory replaces.

        Args:
            id: The memory ID to delete
            replaced_by: ID of the saved memory that replaces this one. The old one then stays restorable (optional)
        """
        result = await handler.handle_forget(id, replaced_by)
        if "error" in result:
            raise ToolError(result["error"])
        if result["deleted"] and replaced_by:
            return f"Replaced: {id} by {replaced_by}"
        if result["deleted"]:
            return f"Forgotten: {id}"
        return f"Memory {id} not found."

    @mcp.tool()
    async def consolidate(
        ctx: Context,
        session_summary: str,
        facts: list[str],
        project: str | None = None,
    ) -> str:
        """Store learnings from a coding session. Call at session end to persist what you learned.

        Args:
            session_summary: Brief summary of what was done in the session (stored as a 'summary' memory)
            facts: List of facts, decisions, preferences, or lessons learned
            project: Project name (optional, for scoping)
        """
        result = await handler.handle_consolidate(
            session_summary,
            facts,
            project=in_current_project(project, working_in(ctx)),
            source=handler.resolve_source(ctx),
        )
        if "error" in result:
            raise ToolError(result["error"])
        return f"Stored {len(result['memory_ids'])} memories from session." + _close_note(result["saved"])

    @mcp.tool()
    async def context(ctx: Context, project: str | None = None, limit: int = 20, all_projects: bool = False) -> str:
        """Get the top-N most recent memories for a project. Useful for session-start priming.

        Args:
            project: Use this project instead of the current one (optional)
            limit: Max memories to return (default 20)
            all_projects: Include every project, not only the current one. Use when the user asks for it
        """
        project, scope = search_scope(ctx, project, all_projects)
        result = await handler.handle_context(project, limit=limit, current_project=scope)
        if not result["context"]:
            if project is not None:
                return f"No memories for project {project!r}."
            return nothing_found("No memories stored yet.", scope)
        return result["context"]

    return mcp
