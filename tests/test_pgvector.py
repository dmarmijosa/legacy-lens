"""Integration test against a real PostgreSQL + pgvector (skipped unless LL_TEST_DATABASE_URL is set)."""

import os
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from legacy_lens.ingest.chunker import Chunker
from legacy_lens.ingest.models import SourceFile
from legacy_lens.rag.indexer import embed_text, index_directory
from legacy_lens.rag.store import DimensionMismatchError, PgVectorChunkStore

DB_URL = os.environ.get("LL_TEST_DATABASE_URL")
pytestmark = [pytest.mark.pg, pytest.mark.skipif(not DB_URL, reason="LL_TEST_DATABASE_URL not set")]


def test_index_and_search_roundtrip(sample_repo: Path) -> None:
    assert DB_URL
    emb = DeterministicFakeEmbedding(size=32)
    store = PgVectorChunkStore(DB_URL, dim=32, schema="test_ll")
    try:
        report = index_directory(
            sample_repo,
            source="fixture",
            store=store,
            embeddings=emb,
            chunker=Chunker(),
            max_file_bytes=100_000,
        )
        assert store.repo_exists(report.repo_id)
        assert not store.repo_exists("not-a-uuid")

        listed = store.list_chunks(report.repo_id)
        assert len(listed) == report.chunks
        assert listed == sorted(listed, key=lambda c: (c.path, c.start_line))

        # Querying with a chunk's own embedding text must return that chunk first.
        target = "src/main/java/com/acme/LoginService.java"
        chunk = Chunker().chunk(SourceFile(target, "java", (sample_repo / target).read_text()))[0]
        query = emb.embed_query(embed_text(chunk.path, chunk.symbol, chunk.content))
        hits = store.search(report.repo_id, query, 3)
        assert hits[0].chunk.path == target
        assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    finally:
        store.close()


def test_dimension_mismatch_is_reported() -> None:
    assert DB_URL
    PgVectorChunkStore(DB_URL, dim=32, schema="test_ll").close()
    with pytest.raises(DimensionMismatchError):
        PgVectorChunkStore(DB_URL, dim=16, schema="test_ll")
