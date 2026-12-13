"""Ingestion pipeline: files → chunks → embeddings → store."""

from dataclasses import dataclass
from pathlib import Path

from langchain_core.embeddings import Embeddings

from legacy_lens.ingest.chunker import Chunker
from legacy_lens.ingest.files import iter_source_files
from legacy_lens.ingest.models import Chunk
from legacy_lens.rag.store import ChunkStore

_BATCH = 64


@dataclass(frozen=True, slots=True)
class IndexReport:
    repo_id: str
    files: int
    chunks: int


def embed_text(chunk_path: str, symbol: str | None, content: str) -> str:
    """Prefix the location so retrieval can match on file and symbol names too."""
    head = f"// {chunk_path}" + (f" :: {symbol}" if symbol else "")
    return f"{head}\n{content}"


def index_directory(
    root: Path,
    *,
    source: str,
    store: ChunkStore,
    embeddings: Embeddings,
    chunker: Chunker,
    max_file_bytes: int,
) -> IndexReport:
    repo_id = store.create_repo(source)
    files = chunks_total = 0
    pending: list[Chunk] = []
    for src in iter_source_files(root, max_file_bytes=max_file_bytes):
        files += 1
        pending.extend(chunker.chunk(src))
        while len(pending) >= _BATCH:
            batch, pending = pending[:_BATCH], pending[_BATCH:]
            _flush(repo_id, batch, store, embeddings)
            chunks_total += len(batch)
    if pending:
        _flush(repo_id, pending, store, embeddings)
        chunks_total += len(pending)
    return IndexReport(repo_id=repo_id, files=files, chunks=chunks_total)


def _flush(repo_id: str, batch: list[Chunk], store: ChunkStore, embeddings: Embeddings) -> None:
    vectors = embeddings.embed_documents([embed_text(c.path, c.symbol, c.content) for c in batch])
    store.add_chunks(repo_id, batch, vectors)
