"""Tests for CaptureReconciler (automatic candidate reconciliation).

The reconciler decides ADD / SUPERSEDE / SKIP for each captured candidate before
ingest. The cheap lexical prefilter resolves clear duplicates (SKIP) and clearly
unrelated candidates (ADD) without an LLM call; the rest go to one LLM verdict
per batch, and an uncertain verdict biases to ADD. A SUPERSEDE is reversible.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from test_engine_bloom import _FakeBiEncoder, _FakeCrossEncoder

from poppy.capture.reconciler import (
    Action,
    Decision,
    decide,
    find_candidates,
    reconcile_and_ingest,
)
from poppy.config import PoppyConfig
from poppy.engine.bloom import BloomEngine
from poppy.engine.seed import SeedEngine
from poppy.models import Filters, Memory, ScoredMemory, Source


def _mk(mid: str, content: str, *, project: str | None = "poppy", memory_type: str = "decision") -> Memory:
    n = datetime.now(timezone.utc)
    return Memory(
        id=mid,
        content=content,
        memory_type=memory_type,
        source=Source(type="claude-code", session_id="sess", timestamp=n),
        project=project,
        related_to=[],
        created_at=n,
        updated_at=n,
        confidence=0.7,
    )


@pytest.fixture
def engine(tmp_path: Path) -> SeedEngine:
    return SeedEngine(db_path=tmp_path / "memories.db")


@pytest.mark.parametrize("min_score", [None, 0.0, 0.30])
@pytest.mark.parametrize("offline", [False, True])
def test_keyword_conflict_candidates_keep_common_term_match(
    engine: SeedEngine, min_score: float | None, offline: bool, monkeypatch
) -> None:
    engine.ingest(_mk("conflict", "Do not use SQLite in production", project="p", memory_type="fact"))
    for i in range(5):
        engine.ingest(_mk(f"release{i}", f"Release note number {i}", project="p", memory_type="fact"))
    for i in range(10):
        engine.ingest(_mk(f"other{i}", "Use SQLite in production", project="other", memory_type="fact"))
    new = _mk("new", "Use SQLite in production", project="p", memory_type="fact")

    if offline:
        from poppy.errors import ModelUnavailableError

        engine = BloomEngine(engine._db_path)

        def unavailable(text):
            raise ModelUnavailableError("models unavailable")

        monkeypatch.setattr(engine, "_embed", unavailable)

    # Common terms have near-zero FTS scores even for a real match.
    matches = engine.retrieve(new.content, filters=Filters(project="p", memory_type="fact"))
    assert [match.memory.id for match in matches] == ["conflict"]
    assert 0.0 < matches[0].score < 0.00001

    candidates = (
        find_candidates(engine, new, top_k=5)
        if min_score is None
        else find_candidates(engine, new, top_k=5, min_score=min_score)
    )

    ids = [candidate.memory.id for candidate in candidates]
    if min_score == 0.30:
        assert "conflict" not in ids
    else:
        assert ids[0] == "conflict"
    assert len(candidates) == 5
    assert all(candidate.memory.project == "p" for candidate in candidates)


@pytest.mark.parametrize(
    ("min_score", "expected_ids"),
    [(None, ["high", "boundary"]), (0.0, ["high", "boundary", "low"]), (0.5, ["high"])],
)
def test_bloom_conflict_candidate_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, min_score: float | None, expected_ids: list[str]
) -> None:
    engine = BloomEngine(
        db_path=tmp_path / "memories.db", bi_encoder=_FakeBiEncoder(), cross_encoder=_FakeCrossEncoder()
    )
    scored = [
        ScoredMemory(memory=_mk(mid, "existing fact"), score=score)
        for mid, score in [("high", 0.6), ("boundary", 0.3), ("low", 0.1)]
    ]
    monkeypatch.setattr(engine, "retrieve", lambda *args, **kwargs: scored)
    monkeypatch.setattr(engine, "list_all", lambda **kwargs: [])
    new = _mk("new", "new fact")

    candidates = (
        find_candidates(engine, new) if min_score is None else find_candidates(engine, new, min_score=min_score)
    )

    assert [candidate.memory.id for candidate in candidates] == expected_ids


def _ban_llm(monkeypatch: pytest.MonkeyPatch) -> list:
    """Make any LLM call a test failure; returns the (empty) call log."""
    called: list = []

    def boom(prompt, *, transcript_path, cfg, **kwargs):
        called.append(prompt)
        return []

    monkeypatch.setattr("poppy.consolidation.call_llm", boom)
    return called


def test_clear_duplicate_skips_without_llm(engine: SeedEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    engine.ingest(_mk("a", "The team uses ruff for linting and formatting."))
    called = _ban_llm(monkeypatch)

    dup = _mk("dup", "The team uses ruff for linting and formatting.")
    [decision] = decide(engine, [dup], cfg=PoppyConfig())

    assert decision.action is Action.SKIP
    assert decision.target_id == "a"
    assert called == [], "a clear duplicate must not spend an LLM call"


def test_nothing_close_adds_without_llm(engine: SeedEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    engine.ingest(_mk("a", "The team uses ruff for linting and formatting.", project="other"))
    called = _ban_llm(monkeypatch)

    novel = _mk("new", "Deployments run on Kubernetes via Helm charts in us-east-1.")
    [decision] = decide(engine, [novel], cfg=PoppyConfig())

    assert decision.action is Action.ADD
    assert called == [], "a clearly novel candidate must not spend an LLM call"


def test_contradiction_supersedes_above_threshold(
    engine: SeedEngine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    engine.ingest(_mk("existing", "Use all-MiniLM for embeddings."))

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude" if name == "claude" else None)
    monkeypatch.setattr(
        "poppy.consolidation.call_host_cli",
        lambda prompt, *, cli, **kwargs: '[{"id": "existing", "confidence": 0.9, "lost": "", "reason": "replaces"}]',
    )

    replacement = _mk("new", "Use bge-large for embeddings instead.")
    summary = reconcile_and_ingest(
        [replacement], engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path, app="claude-code"
    )

    assert summary.superseded == 1
    assert summary.added == 0
    # Old is tombstoned (gone from the engine), new points back at it.
    assert engine.get("existing") is None
    survivors = engine.list_all(filters=Filters(), limit=50)
    assert len(survivors) == 1
    assert "existing" in survivors[0].related_to


def test_uncertain_verdict_biases_to_add(engine: SeedEngine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    engine.ingest(_mk("existing", "Use all-MiniLM for embeddings."))

    called: list = []

    def low_confidence(prompt, *, transcript_path, cfg, **kwargs):
        called.append(prompt)
        return [{"id": "existing", "confidence": 0.5, "lost": "", "reason": "maybe related"}]

    monkeypatch.setattr("poppy.consolidation.call_llm", low_confidence)

    candidate = _mk("new", "Use bge-large for embeddings instead.")
    summary = reconcile_and_ingest([candidate], engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path)

    assert called, "an ambiguous candidate must consult the LLM"
    assert summary.added == 1
    assert summary.superseded == 0
    # Both kept — adding never loses information.
    assert engine.get("existing") is not None
    assert {m.id for m in engine.list_all(filters=Filters(), limit=50)} == {"existing", "new"}


def test_same_content_twice_does_not_accumulate(
    engine: SeedEngine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression: re-consolidating the same content must not pile up near-dups."""
    _ban_llm(monkeypatch)
    cfg = PoppyConfig()

    first = reconcile_and_ingest(
        [_mk("c1", "Prefer asyncpg over psycopg for Postgres access.")],
        engine=engine,
        cfg=cfg,
        poppy_dir=tmp_path,
    )
    second = reconcile_and_ingest(
        [_mk("c2", "Prefer asyncpg over psycopg for Postgres access.")],
        engine=engine,
        cfg=cfg,
        poppy_dir=tmp_path,
    )

    assert first.added == 1
    assert second.skipped == 1
    assert second.added == 0
    assert len(engine.list_all(filters=Filters(), limit=50)) == 1


def test_intra_batch_dedup(engine: SeedEngine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Two near-identical candidates in one batch store only once."""
    _ban_llm(monkeypatch)
    batch = [
        _mk("c1", "CI runs on GitHub Actions with Node 24."),
        _mk("c2", "CI runs on GitHub Actions with Node 24."),
    ]
    summary = reconcile_and_ingest(batch, engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path)
    assert summary.added == 1
    assert summary.skipped == 1


def test_ambiguous_candidate_retrieves_once(engine: SeedEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Double-retrieval kill: the ambiguous band reuses the neighbours
    the prefilter already fetched — one engine.retrieve per candidate, not two."""
    engine.ingest(_mk("existing", "Use all-MiniLM for embeddings."))

    calls = {"n": 0}
    real_retrieve = engine.retrieve

    def counting_retrieve(*a, **k):
        calls["n"] += 1
        return real_retrieve(*a, **k)

    monkeypatch.setattr(engine, "retrieve", counting_retrieve)
    # A low-confidence verdict proves we reached the ambiguous band (the LLM ran)
    # without superseding, so the assertion is purely about the retrieval count.
    monkeypatch.setattr(
        "poppy.consolidation.call_llm",
        lambda prompt, *, transcript_path, cfg, **kwargs: [
            {"id": "existing", "confidence": 0.5, "lost": "", "reason": "maybe"}
        ],
    )

    [decision] = decide(engine, [_mk("new", "Use bge-large for embeddings instead.")], cfg=PoppyConfig())

    assert decision.action is Action.ADD  # ambiguous → LLM → low confidence → ADD
    assert calls["n"] == 1, "the ambiguous band must not trigger a second engine.retrieve"


def test_supersede_is_reversible_tombstone_written(
    engine: SeedEngine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from poppy.ui.tombstones import TombstoneStore

    engine.ingest(_mk("existing", "Use all-MiniLM for embeddings."))
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude" if name == "claude" else None)
    monkeypatch.setattr(
        "poppy.consolidation.call_host_cli",
        lambda prompt, *, cli, **kwargs: '[{"id": "existing", "confidence": 0.9, "lost": "", "reason": "replaces"}]',
    )

    new = _mk("new", "Use bge-large for embeddings instead.")
    reconcile_and_ingest([new], engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path, app="claude-code")

    tomb = TombstoneStore(tmp_path / "memories.db").get("existing")
    assert tomb is not None, "superseded memory must be restorable from a tombstone"
    assert tomb.superseded_by == "new"


@pytest.mark.parametrize("target_state", ["missing", "refused"])
def test_supersede_target_failure_keeps_processing_batch(engine, monkeypatch, tmp_path, target_state):
    engine.ingest(_mk("existing", "old decision"))
    replacement = _mk("new", "replacement decision")
    following = _mk("following", "another decision")

    def decide_batch(engine, memories, **kwargs):
        if target_state == "missing":
            engine.delete("existing")
        return [Decision(Action.SUPERSEDE, replacement, target_id="existing"), Decision(Action.ADD, following)]

    def refuse(*args, **kwargs):
        raise ValueError("target cannot be superseded")

    monkeypatch.setattr("poppy.capture.reconciler.decide", decide_batch)
    if target_state == "refused":
        monkeypatch.setattr("poppy.capture.reconciler.supersede_memory", refuse)

    summary = reconcile_and_ingest([replacement, following], engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path)

    assert summary.superseded == 0
    assert summary.added == (2 if target_state == "missing" else 1)
    assert summary.skipped == (0 if target_state == "missing" else 1)
    assert engine.get("following") == following
    if target_state == "missing":
        assert engine.get("new") == replacement
        assert engine.get("existing") is None
    else:
        assert engine.get("new") is None
        assert engine.get("existing") is not None


def test_supersede_key_error_with_live_target_skips_item(engine, monkeypatch, tmp_path):
    engine.ingest(_mk("existing", "old decision"))
    replacement = _mk("new", "replacement decision")

    def decide_batch(engine, memories, **kwargs):
        return [Decision(Action.SUPERSEDE, replacement, target_id="existing")]

    def broken(*args, **kwargs):
        raise KeyError("unrelated")

    monkeypatch.setattr("poppy.capture.reconciler.decide", decide_batch)
    monkeypatch.setattr("poppy.capture.reconciler.supersede_memory", broken)

    summary = reconcile_and_ingest([replacement], engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path)

    assert (summary.added, summary.skipped) == (0, 1)
    assert engine.get("new") is None
    assert engine.get("existing") is not None


def _verdict(monkeypatch: pytest.MonkeyPatch, *entries: dict) -> list[str]:
    prompts: list[str] = []

    def answer(prompt, **kwargs):
        prompts.append(prompt)
        return list(entries)

    monkeypatch.setattr("poppy.consolidation.call_llm", answer)
    return prompts


def test_replaces_a_differently_worded_memory_of_another_kind(engine, monkeypatch, tmp_path) -> None:
    engine.ingest(_mk("old", "The repo must stay private.", memory_type="preference"))
    _verdict(monkeypatch, {"new": 1, "id": "old", "lost": "", "reason": "now public"})

    new = _mk("new", "Anyone can read the code since the launch, so keep names out of it.", memory_type="fact")
    summary = reconcile_and_ingest([new], engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path)

    assert summary.superseded == 1
    assert engine.get("old") is None


def test_older_memory_that_still_adds_something_stays(engine, monkeypatch, tmp_path) -> None:
    engine.ingest(_mk("old", "No agent names in commits, and no model names either."))
    _verdict(monkeypatch, {"new": 1, "id": "old", "lost": "no model names", "reason": "same rule"})

    summary = reconcile_and_ingest(
        [_mk("new", "No agent names in commits.")], engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path
    )

    assert (summary.added, summary.superseded) == (1, 0)
    assert engine.get("old") is not None


def test_one_verdict_call_covers_the_batch_and_every_old_copy(engine, monkeypatch, tmp_path) -> None:
    from poppy.tombstones import TombstoneStore

    for mid in ("old1", "old2"):
        engine.ingest(_mk(mid, f"Deploys run on Fridays, says note {mid}."))
    prompts = _verdict(
        monkeypatch,
        {"new": 2, "id": "old1", "lost": "", "reason": "changed"},
        {"new": 2, "id": "old2", "lost": "", "reason": "changed"},
        {"new": 1, "id": "old2", "lost": "", "reason": "already taken by the first answer or this one"},
        {"new": 9, "id": "old1", "lost": ""},
        {"new": 1, "id": "made-up", "lost": ""},
    )
    batch = [_mk("new1", "Lint with ruff."), _mk("new2", "Deploys run on Mondays now.")]
    summary = reconcile_and_ingest(batch, engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path)

    assert len(prompts) == 1
    assert summary.stored == 2
    assert {m.id for m in engine.list_all(limit=10)} == {"new1", "new2"}
    store = TombstoneStore(tmp_path / "memories.db")
    assert store.get("old1").superseded_by == "new2"
    assert store.get("old2").superseded_by in {"new1", "new2"}


def test_memory_without_a_project_never_replaces_one_with_a_project(engine, monkeypatch, tmp_path) -> None:
    engine.ingest(_mk("old", "Deploys run on Fridays."))
    prompts = _verdict(monkeypatch, {"new": 1, "id": "old", "lost": ""})
    new = _mk("new", "Deploys run on Mondays.", project=None)
    reconcile_and_ingest([new], engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path)
    assert prompts == []
    assert engine.get("old") is not None


def test_verdict_sees_the_whole_older_memory_or_none_of_it(engine, monkeypatch, tmp_path) -> None:
    engine.ingest(_mk("long", "Clone over HTTPS. " + "x " * 900 + "Never force-push."))
    engine.ingest(_mk("huge", "Clone over SSH. " + "x " * 4000))
    prompts = _verdict(monkeypatch, {"new": 1, "id": "huge", "lost": ""})
    new = _mk("new", "Clone over HTTPS.")
    reconcile_and_ingest([new], engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path)
    assert "Never force-push." in prompts[0]
    assert "id=huge" not in prompts[0]
    assert engine.get("huge") is not None


@pytest.mark.parametrize("entry", [{}, {"lost": None}, {"lost": False}, {"lost": ["a detail"]}])
def test_only_an_explicit_nothing_is_lost_replaces(engine, monkeypatch, tmp_path, entry) -> None:
    engine.ingest(_mk("old", "Deploys run on Fridays."))
    _verdict(monkeypatch, {"new": 1, "id": "old", "confidence": 1.0, **entry})
    new = _mk("new", "Deploys run on Mondays.")
    summary = reconcile_and_ingest([new], engine=engine, cfg=PoppyConfig(), poppy_dir=tmp_path)
    assert summary.superseded == 0
    assert engine.get("old") is not None
