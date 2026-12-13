"""HTTP API.

POST /repos                       index a public repository (or a local path in dev mode)
POST /repos/{id}/ask              ask a question, get an answer with file:line citations
POST /repos/{id}/docs             start a documentation run (LangGraph), returns run_id
GET  /runs/{id}                   run status, token usage and cost
GET  /runs/{id}/events            progress as Server-Sent Events
GET  /runs/{id}/docs/index.html   generated documentation (single page)
GET  /runs/{id}/docs/{path}.md    generated Markdown files
GET  /health
"""

import asyncio
import json
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, model_validator

from legacy_lens import __version__
from legacy_lens.config import Settings, get_settings
from legacy_lens.graph.analyzer import FAKE_ANALYSIS
from legacy_lens.graph.budget import BudgetTracker
from legacy_lens.graph.pipeline import GraphDeps
from legacy_lens.graph.runs import Run, RunRegistry
from legacy_lens.graph.synthesizer import FAKE_OVERVIEW
from legacy_lens.ingest.chunker import Chunker
from legacy_lens.ingest.repo import RepoFetchError, clone
from legacy_lens.rag.answer import answer_question
from legacy_lens.rag.indexer import IndexReport, index_directory
from legacy_lens.rag.providers import NodeModel, build_chat_model, build_embeddings, build_node_model
from legacy_lens.rag.store import ChunkStore, PgVectorChunkStore


@dataclass
class Services:
    settings: Settings
    store: ChunkStore
    embeddings: Embeddings
    chat: BaseChatModel
    chunker: Chunker
    # Graph node models; default to ``chat`` when not given.
    analyzer: NodeModel | None = None
    synthesizer: NodeModel | None = None
    runs: RunRegistry = field(default_factory=RunRegistry)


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


class RunCreated(BaseModel):
    run_id: str
    events_url: str


class RunInfo(BaseModel):
    run_id: str
    repo_id: str
    status: str
    error: str | None
    usage: dict[str, object]
    docs: list[str]


# The generated page only needs inline styles and the Mermaid ESM bundle from jsDelivr.
_DOCS_CSP = (
    "default-src 'none'; script-src https://cdn.jsdelivr.net; style-src 'unsafe-inline'; "
    "img-src data:; font-src data:; base-uri 'none'; form-action 'none'"
)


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
                analyzer=build_node_model(settings, settings.analyzer_model, fake_response=FAKE_ANALYSIS),
                synthesizer=build_node_model(
                    settings, settings.synthesizer_model, fake_response=FAKE_OVERVIEW
                ),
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

    def get_run(run_id: str, svc: Services) -> Run:
        run = svc.runs.get(run_id)
        if run is None:
            raise HTTPException(404, "Unknown run_id")
        return run

    @app.post("/repos/{repo_id}/docs", response_model=RunCreated, status_code=202)
    def start_docs(repo_id: str, svc: ServicesDep) -> RunCreated:
        if not svc.store.repo_exists(repo_id):
            raise HTTPException(404, "Unknown repo_id")
        s = svc.settings
        default = NodeModel(svc.chat, s.chat_model)

        def make_deps(budget: BudgetTracker) -> GraphDeps:
            return GraphDeps(
                store=svc.store,
                analyzer=svc.analyzer or default,
                synthesizer=svc.synthesizer or default,
                budget=budget,
                settings=s,
                title=f"Documentation for repository {repo_id}",
            )

        run = svc.runs.start(
            repo_id,
            make_deps,
            BudgetTracker(max_tokens=s.max_tokens_per_run, prices=s.prices),
            max_concurrency=s.max_concurrency,
        )
        return RunCreated(run_id=run.id, events_url=f"/runs/{run.id}/events")

    @app.get("/runs/{run_id}", response_model=RunInfo)
    def run_info(run_id: str, svc: ServicesDep) -> RunInfo:
        run = get_run(run_id, svc)
        return RunInfo(
            run_id=run.id,
            repo_id=run.repo_id,
            status=run.status,
            error=run.error,
            usage=run.budget.snapshot(),
            docs=sorted(run.docs),
        )

    @app.get("/runs/{run_id}/events")
    async def run_events(run_id: str, svc: ServicesDep) -> StreamingResponse:
        run = get_run(run_id, svc)

        async def stream() -> AsyncIterator[str]:
            sent = 0
            while True:
                events, finished = await asyncio.to_thread(run.wait_events, sent, 1.0)
                for event in events:
                    yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                sent += len(events)
                if finished and not events:
                    return
                if not events:
                    yield ": keep-alive\n\n"

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.get("/runs/{run_id}/docs/index.html", response_class=HTMLResponse)
    def docs_html(run_id: str, svc: ServicesDep) -> HTMLResponse:
        run = get_run(run_id, svc)
        if "index.html" not in run.docs:
            raise HTTPException(409, f"Run is {run.status}; documentation not ready")
        return HTMLResponse(run.docs["index.html"], headers={"Content-Security-Policy": _DOCS_CSP})

    @app.get("/runs/{run_id}/docs/{path:path}")
    def docs_markdown(run_id: str, path: str, svc: ServicesDep) -> PlainTextResponse:
        run = get_run(run_id, svc)
        # Docs live in memory: lookup by key, no filesystem access, no traversal.
        if not path.endswith(".md") or path not in run.docs:
            raise HTTPException(404, "Unknown document")
        return PlainTextResponse(run.docs[path], media_type="text/markdown; charset=utf-8")

    return app
