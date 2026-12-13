"""Vector storage for code chunks: PostgreSQL + pgvector, plus an in-memory twin for tests."""

import math
import uuid
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from legacy_lens.ingest.models import Chunk


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float  # cosine similarity, higher is better


class ChunkStore(Protocol):
    def create_repo(self, source: str) -> str: ...
    def add_chunks(self, repo_id: str, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...
    def search(self, repo_id: str, vector: list[float], k: int) -> list[ScoredChunk]: ...
    def repo_exists(self, repo_id: str) -> bool: ...
    def list_chunks(self, repo_id: str) -> list[Chunk]: ...


class InMemoryChunkStore:
    def __init__(self) -> None:
        self._repos: dict[str, str] = {}
        self._rows: dict[str, list[tuple[Chunk, list[float]]]] = {}

    def create_repo(self, source: str) -> str:
        repo_id = str(uuid.uuid4())
        self._repos[repo_id] = source
        self._rows[repo_id] = []
        return repo_id

    def repo_exists(self, repo_id: str) -> bool:
        return repo_id in self._repos

    def add_chunks(self, repo_id: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self._rows[repo_id].extend(zip(chunks, vectors, strict=True))

    def list_chunks(self, repo_id: str) -> list[Chunk]:
        rows = [c for c, _ in self._rows.get(repo_id, [])]
        return sorted(rows, key=lambda c: (c.path, c.start_line))

    def search(self, repo_id: str, vector: list[float], k: int) -> list[ScoredChunk]:
        scored = [ScoredChunk(c, _cosine(vector, v)) for c, v in self._rows.get(repo_id, [])]
        return sorted(scored, key=lambda s: s.score, reverse=True)[:k]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


_SCHEMA = """
CREATE TABLE IF NOT EXISTS repos (
    id uuid PRIMARY KEY,
    source text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS chunks (
    id bigserial PRIMARY KEY,
    repo_id uuid NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    path text NOT NULL,
    language text NOT NULL,
    kind text NOT NULL,
    symbol text,
    start_line int NOT NULL,
    end_line int NOT NULL,
    content text NOT NULL,
    embedding vector({dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_repo_idx ON chunks (repo_id);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
"""


class DimensionMismatchError(RuntimeError):
    pass


class PgVectorChunkStore:
    def __init__(self, database_url: str, *, dim: int, schema: str = "public") -> None:
        if not schema.isidentifier():
            raise ValueError(f"Invalid schema name: {schema!r}")
        self.dim = dim
        self.schema = schema
        self._bootstrap(database_url)
        self._pool = ConnectionPool(
            database_url,
            configure=register_vector,
            open=True,
            kwargs={"autocommit": True, "options": f"-c search_path={schema},public"},
        )
        self._init_schema()

    def _bootstrap(self, database_url: str) -> None:
        # The extension must exist before register_vector() runs on pooled connections.
        with Connection.connect(database_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"')

    def _init_schema(self) -> None:
        with self._pool.connection() as conn:
            conn.execute(_SCHEMA.format(dim=int(self.dim)))
            row = conn.execute(
                "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunks'::regclass"
                " AND attname = 'embedding'"
            ).fetchone()
        if row is not None and row[0] != self.dim:
            self._pool.close()
            raise DimensionMismatchError(
                f"Table {self.schema}.chunks stores {row[0]}-dim vectors but the embedding model "
                f"produces {self.dim}. Use another schema or re-create the table."
            )

    def close(self) -> None:
        self._pool.close()

    def create_repo(self, source: str) -> str:
        repo_id = str(uuid.uuid4())
        with self._pool.connection() as conn:
            conn.execute("INSERT INTO repos (id, source) VALUES (%s, %s)", (repo_id, source))
        return repo_id

    def repo_exists(self, repo_id: str) -> bool:
        try:
            uuid.UUID(repo_id)
        except ValueError:
            return False
        with self._pool.connection() as conn:
            row = conn.execute("SELECT 1 FROM repos WHERE id = %s", (repo_id,)).fetchone()
        return row is not None

    def add_chunks(self, repo_id: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        rows = [
            (
                repo_id,
                c.path,
                c.language,
                c.kind,
                c.symbol,
                c.start_line,
                c.end_line,
                c.content,
                np.asarray(v, dtype=np.float32),
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (repo_id, path, language, kind, symbol, start_line, end_line,"
                " content, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                rows,
            )

    def list_chunks(self, repo_id: str) -> list[Chunk]:
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT path, language, kind, symbol, start_line, end_line, content FROM chunks"
                " WHERE repo_id = %s ORDER BY path, start_line",
                (repo_id,),
            )
            return [Chunk(**r) for r in cur.fetchall()]

    def search(self, repo_id: str, vector: list[float], k: int) -> list[ScoredChunk]:
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT path, language, kind, symbol, start_line, end_line, content,"
                " 1 - (embedding <=> %s) AS score FROM chunks WHERE repo_id = %s"
                " ORDER BY embedding <=> %s LIMIT %s",
                (np.asarray(vector, dtype=np.float32), repo_id, np.asarray(vector, dtype=np.float32), k),
            )
            return [
                ScoredChunk(
                    Chunk(
                        path=r["path"],
                        language=r["language"],
                        kind=r["kind"],
                        symbol=r["symbol"],
                        start_line=r["start_line"],
                        end_line=r["end_line"],
                        content=r["content"],
                    ),
                    float(r["score"]),
                )
                for r in cur.fetchall()
            ]
