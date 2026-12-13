"""HTTP API.

POST /repos            index a public repository (or a local path in dev mode)
POST /repos/{id}/ask   ask a question, get an answer with file:line citations
GET  /health
"""

import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, model_validator

from legacy_lens import __version__
from legacy_lens.config import Settings, get_settings
from legacy_lens.ingest.chunker import Chunker
from legacy_lens.ingest.repo import RepoFetchError, clone
from legacy_lens.rag.answer import answer_question
from legacy_lens.rag.indexer import IndexReport, index_directory
from legacy_lens.rag.providers import build_chat_model, build_embeddings
from legacy_lens.rag.store import ChunkStore, PgVectorChunkStore


@dataclass
class Services:
    settings: Settings
    store: ChunkStore
    embeddings: Embeddings
    chat: BaseChatModel
    chunker: Chunker


class IndexRequest(BaseModel):
    repo_url: str | None = Field(
        default=None, examples=["https://github.com/spring-projects/spring-petclinic"]
    )
    local_path: str | None = Field(default=None, description="Dev only (LL_ALLOW_LOCAL_PATHS=true)")

    @model_validator(mode="after")
    def exactly_one_source(self) -> "IndexRequest":
        if (self.repo_url is None) == (self.local_path is None):
            raise ValueError("Provide exactly one of repo_url or local_path")
        return self


class IndexResponse(BaseModel):
    repo_id: str
    files: int
    chunks: int


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    ref: int
    path: str
    start_line: int
    end_line: int
    symbol: str | None
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is None:
            settings = get_settings()
            store = PgVectorChunkStore(settings.database_url, dim=settings.embedding_dim)
            app.state.services = Services(
                settings=settings,
                store=store,
                embeddings=build_embeddings(settings),
                chat=build_chat_model(settings),
                chunker=Chunker(max_chunk_lines=settings.max_chunk_lines),
            )
            yield
            store.close()
        else:
            app.state.services = services
            yield

    app = FastAPI(title="legacy-lens", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/repos", response_model=IndexResponse, status_code=201)
    def index_repo(body: IndexRequest, svc: ServicesDep) -> IndexResponse:
        s = svc.settings

        def run(root: Path, source: str) -> IndexReport:
            return index_directory(
                root,
                source=source,
                store=svc.store,
                embeddings=svc.embeddings,
                chunker=svc.chunker,
                max_file_bytes=s.max_file_bytes,
            )

        if body.local_path is not None:
            if not s.allow_local_paths:
                raise HTTPException(403, "Local paths are disabled (set LL_ALLOW_LOCAL_PATHS=true)")
            root = Path(body.local_path).expanduser()
            if not root.is_dir():
                raise HTTPException(400, f"Not a directory: {root}")
            report = run(root, str(root))
        else:
            assert body.repo_url is not None
            with tempfile.TemporaryDirectory(prefix="legacy-lens-") as tmp:
                try:
                    clone(body.repo_url, Path(tmp) / "repo")
                except RepoFetchError as exc:
                    raise HTTPException(400, str(exc)) from exc
                report = run(Path(tmp) / "repo", body.repo_url)
        return IndexResponse(repo_id=report.repo_id, files=report.files, chunks=report.chunks)

    @app.post("/repos/{repo_id}/ask", response_model=AskResponse)
    def ask(repo_id: str, body: AskRequest, svc: ServicesDep) -> AskResponse:
        if not svc.store.repo_exists(repo_id):
            raise HTTPException(404, "Unknown repo_id")
        k = body.k or svc.settings.top_k
        vector = svc.embeddings.embed_query(body.question)
        hits = svc.store.search(repo_id, vector, k)
        result = answer_question(svc.chat, body.question, hits)
        return AskResponse(
            answer=result.text,
            sources=[
                Source(
                    ref=i,
                    path=h.chunk.path,
                    start_line=h.chunk.start_line,
                    end_line=h.chunk.end_line,
                    symbol=h.chunk.symbol,
                    score=round(h.score, 4),
                )
                for i, h in enumerate(result.sources, start=1)
            ],
        )

    return app
