from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from test_engine_bloom import _FakeBiEncoder, _FakeCrossEncoder

from poppy.engine.bloom import BloomEngine
from poppy.engine.seed import SeedEngine
from poppy.models import Filters, Memory, Source
from poppy.project import ProjectName


def _memory(memory_id: str, content: str) -> Memory:
    now = datetime.now(timezone.utc)
    return Memory(
        id=memory_id,
        content=content,
        memory_type="fact",
        source=Source(type="cli", session_id=None, timestamp=now),
        project=None,
        related_to=[],
        created_at=now,
        updated_at=now,
        confidence=1.0,
    )


@pytest.mark.parametrize("engine_kind", ["seed", "bloom"])
def test_local_same_text_ingest_preserves_created_at(tmp_path, engine_kind):
    db_path = tmp_path / "memories.db"
    engine = (
        SeedEngine(db_path=db_path)
        if engine_kind == "seed"
        else BloomEngine(db_path=db_path, bi_encoder=_FakeBiEncoder(), cross_encoder=_FakeCrossEncoder())
    )
    original = _memory("m1", "same text")
    engine.ingest(original)
    rewritten = replace(
        original,
        created_at=original.created_at - timedelta(days=1),
        updated_at=original.updated_at + timedelta(seconds=1),
    )

    engine.ingest(rewritten)

    assert engine.get(original.id) == replace(rewritten, created_at=original.created_at)


@pytest.mark.parametrize("engine_kind", ["seed", "bloom"])
def test_retrieve_scores_rise_with_relevance(tmp_path, engine_kind):
    db_path = tmp_path / "memories.db"
    engine = (
        SeedEngine(db_path=db_path)
        if engine_kind == "seed"
        else BloomEngine(db_path=db_path, bi_encoder=_FakeBiEncoder(), cross_encoder=_FakeCrossEncoder())
    )
    for i, repetitions in enumerate((8, 4, 1)):
        engine.ingest(_memory(f"m{i}", " ".join(["python"] * repetitions)))
    # A larger corpus keeps full-text ranks far enough from zero to expose direction.
    for i in range(30):
        engine.ingest(_memory(f"filler{i}", "other"))

    results = engine.retrieve("python", limit=3)

    assert len(results) == 3
    assert results[0].memory.id == "m0"
    scores = [result.score for result in results]
    assert scores[0] > scores[1] > scores[2], scores
    if engine_kind == "seed":
        assert all(0.0 <= score <= 1.0 for score in scores)


@pytest.mark.parametrize("engine_kind", ["seed", "bloom"])
def test_without_project_filter_leaves_out_every_project(tmp_path, engine_kind):
    db_path = tmp_path / "memories.db"
    engine = (
        SeedEngine(db_path=db_path)
        if engine_kind == "seed"
        else BloomEngine(db_path=db_path, bi_encoder=_FakeBiEncoder(), cross_encoder=_FakeCrossEncoder())
    )
    engine.ingest(_memory("everywhere", "python"))
    engine.ingest(replace(_memory("scoped", "python"), project="client-a"))
    filters = Filters(without_project=True)

    assert [r.memory.id for r in engine.retrieve("python", filters=filters)] == ["everywhere"]
    assert [m.id for m in engine.list_all(filters=filters)] == ["everywhere"]


@pytest.mark.parametrize("engine_kind", ["seed", "bloom"])
def test_current_project_filter_keeps_other_projects_out(tmp_path, engine_kind):
    db_path = tmp_path / "memories.db"
    engine = (
        SeedEngine(db_path=db_path)
        if engine_kind == "seed"
        else BloomEngine(db_path=db_path, bi_encoder=_FakeBiEncoder(), cross_encoder=_FakeCrossEncoder())
    )
    engine.ingest(_memory("everywhere", "python"))
    for project in ("client-a", "client-b", "old-worktree"):
        engine.ingest(replace(_memory(project, "python"), project=project))
    current = ProjectName("client-b")
    current.worktree_folder = "old-worktree"
    filters = Filters(current_project=current)

    expected = {"everywhere", "client-b", "old-worktree"}
    assert {r.memory.id for r in engine.retrieve("python", filters=filters)} == expected
    assert {m.id for m in engine.list_all(filters=filters)} == expected
