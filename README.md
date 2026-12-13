# legacy-lens

**Multi-agent documentation and Q&A for legacy codebases.**
Point it at a repository (Java, Angular/TypeScript, JavaScript, Python) and ask questions about the code. Every answer cites the exact `file:line` ranges it was built from.

![CI](https://github.com/dmarmijosa/legacy-lens/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-3670A0?logo=python&logoColor=ffdd54)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![pgvector](https://img.shields.io/badge/pgvector-PostgreSQL-316192?logo=postgresql&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)

> **Status: week 2 of 3.** Ingestion, pgvector RAG with citations, and the LangGraph multi-agent pipeline
> that writes Markdown/HTML documentation (with SSE progress and a per-run token budget) are done.
> Next up: an evaluation set and a deployed demo (see [Roadmap](#roadmap)).

## How it works

```
git clone --depth 1 ─► file filter ─► tree-sitter chunker ─► embeddings ─► PostgreSQL + pgvector (HNSW, cosine)
                                                                                  │
question ─► embed ─► top-k chunks ─► LLM (Claude / OpenAI / Gemini) ─► answer with [n] citations
```

### Documentation agents (LangGraph)

```mermaid
graph LR
  START --> planner
  planner -- "Send × N" --> module_analyzer
  module_analyzer --> synthesizer
  synthesizer --> doc_writer
  doc_writer --> END
```

| Node | LLM? | What it does |
|---|---|---|
| `planner` | no | Groups the indexed files into modules by directory (split every `LL_MODULE_MAX_FILES`, capped at `LL_MAX_MODULES`; dropped modules are listed, never silent). Builds a **deterministic** Mermaid dependency diagram from symbol references between modules. |
| `module_analyzer` | yes, in parallel | One call per module via `langgraph.types.Send`, bounded by `LL_MAX_CONCURRENCY`. Returns JSON validated into a Pydantic `ModuleAnalysis` (summary, responsibilities, key symbols, dependencies, risks). Invalid JSON falls back to a deterministic summary instead of failing the run. |
| `synthesizer` | yes | Writes the repository overview (purpose, architecture, main flows, modernization priorities). |
| `doc_writer` | no | Produces `index.md`, `modules/<module>.md` and one `index.html`. |

- **Token and cost budget per run.** Every LLM call reserves its estimated prompt tokens first; real usage from `usage_metadata` replaces the estimate afterwards (thread-safe for the parallel analyzers). When `LL_MAX_TOKENS_PER_RUN` is reached, remaining modules are marked *skipped (budget)* with a deterministic summary, the overview degrades the same way, and the docs say so. Cost is computed from `LL_PRICES`.
- **Model per node.** `LL_ANALYZER_MODEL=anthropic:claude-haiku-5-5` and `LL_SYNTHESIZER_MODEL=anthropic:claude-sonnet-5-5` (any `provider:model`): a cheap model for the many module calls, a stronger one for the single overview.
- **Safe HTML.** Markdown is rendered with markdown-it-py with raw HTML disabled, so `<script>` in code or model output is escaped. The page is served with a strict Content-Security-Policy (only the Mermaid bundle from jsDelivr may load). The prompts treat code as data and tell the model to ignore instructions inside it.

### Q&A and ingestion

- **Syntax-aware chunking.** Chunks follow declarations (classes, methods, functions) instead of fixed windows. Classes over the size limit are split into a header chunk plus one chunk per member, so `OwnerController.addPaginationModel` can be cited on its own.
- **Provider-agnostic.** Embeddings and chat models are configured per environment. `fake` providers make the whole pipeline run offline for tests and CI.
- **Safe by default.** Only public `https://host/owner/repo` URLs are cloned (`git clone -- <url>`, no option injection). Indexing server-side paths is disabled unless `LL_ALLOW_LOCAL_PATHS=true`.
- **Guarded storage.** The store refuses to start if the table's vector dimension doesn't match the embedding model, instead of failing on the first insert.

## Quick start

```bash
cp .env.example .env            # choose providers, add API keys
docker compose up -d db
uv sync --extra anthropic --extra openai
LL_ALLOW_LOCAL_PATHS=true uv run legacy-lens
```

```bash
curl -X POST localhost:8000/repos -H 'content-type: application/json' \
  -d '{"repo_url": "https://github.com/spring-projects/spring-petclinic"}'
# {"repo_id": "…", "files": 50, "chunks": 126}

curl -X POST localhost:8000/repos/<repo_id>/ask -H 'content-type: application/json' \
  -d '{"question": "Where are owners validated?"}'
```

Generate documentation and follow progress:

```bash
curl -X POST localhost:8000/repos/<repo_id>/docs
# {"run_id": "…", "events_url": "/runs/…/events"}

curl -N localhost:8000/runs/<run_id>/events      # Server-Sent Events
# event: planned          data: {"type": "planned", "modules": ["…"], …}
# event: module_analyzed  data: {"type": "module_analyzed", "module": "…", "status": "ok"}
# event: done             data: {"type": "done", "usage": {"total_tokens": …, "cost_usd": …}}

open http://localhost:8000/runs/<run_id>/docs/index.html
```

| Endpoint | Description |
|---|---|
| `POST /repos` | Index a public repository (or a local path in dev mode) |
| `POST /repos/{id}/ask` | Question → answer with `[n]` citations to `file:line` |
| `POST /repos/{id}/docs` | Start a documentation run (202 + `run_id`) |
| `GET /runs/{id}` | Status, token usage per node and model, cost, generated files |
| `GET /runs/{id}/events` | Progress as Server-Sent Events |
| `GET /runs/{id}/docs/index.html` | The generated documentation as one page |
| `GET /runs/{id}/docs/{path}.md` | Generated Markdown (`index.md`, `modules/<module>.md`) |

Runs are kept in memory for now (lost on restart); persisting them with a LangGraph Postgres checkpointer is on the roadmap.

Interactive API docs: <http://localhost:8000/docs>

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `LL_DATABASE_URL` | `postgresql://legacy:legacy@localhost:5432/legacy_lens` | PostgreSQL with the `vector` extension |
| `LL_EMBEDDING_PROVIDER` | `fake` | `fake`, `openai`, `google` |
| `LL_EMBEDDING_DIM` | `1536` | Must match the model; the store checks it at startup |
| `LL_CHAT_PROVIDER` | `fake` | `fake`, `anthropic`, `openai`, `google` |
| `LL_CHAT_MODEL` | `claude-sonnet-5-5` | Any model id the chosen provider accepts |
| `LL_TOP_K` | `6` | Chunks retrieved per question |
| `LL_ALLOW_LOCAL_PATHS` | `false` | Dev only |
| `LL_ANALYZER_MODEL` | chat model | `provider:model` for the module analyzers |
| `LL_SYNTHESIZER_MODEL` | chat model | `provider:model` for the overview |
| `LL_MAX_TOKENS_PER_RUN` | `300000` | Token budget per documentation run |
| `LL_PRICES` | `{}` | USD per million tokens by model, e.g. `{"claude-haiku-5-5": [1, 5]}` |
| `LL_MAX_CONCURRENCY` | `4` | Analyzer calls running at once |
| `LL_MAX_MODULES` | `60` | Largest modules kept; the rest are listed in the notes |
| `LL_MODULE_MAX_FILES` | `40` | Directories with more files are split |
| `LL_MODULE_CONTEXT_CHARS` | `24000` | Code sent per analyzer call (truncation is flagged in the docs) |

## Development

```bash
uv sync
uv run pytest                    # unit + API tests (in-memory store, fake models)
LL_TEST_DATABASE_URL=postgresql://legacy:legacy@localhost:5432/legacy_lens uv run pytest   # + pgvector integration
uv run ruff check . && uv run ruff format --check . && uv run mypy   # strict typing
```

CI runs all of the above against a `pgvector/pgvector:pg17` service container.

## Roadmap

- [x] **Week 1:** FastAPI, Docker Compose, pgvector, tree-sitter chunking, RAG Q&A with citations, CI
- [x] **Week 2:** LangGraph pipeline (planner → parallel module analyzers via `Send` → synthesizer → Markdown/HTML doc writer), SSE progress streaming, per-run token and cost budget, model choice per node
- [ ] **Week 3:** evaluation set (LLM-as-judge) with published results, deployed demo, optional Angular UI
- [ ] Later: persist runs with a LangGraph Postgres checkpointer (resume after restart)

## Project layout

```
src/legacy_lens/
├── api/        FastAPI app and request/response models
├── graph/      LangGraph pipeline: state, planner, analyzers, synthesizer, writer, budget, runs
├── ingest/     repo cloning, file selection, tree-sitter chunker
└── rag/        embeddings/chat factories, pgvector store, indexer, answering
tests/          unit, graph, API (incl. SSE) and pgvector integration tests (+ a small multi-language fixture repo)
```

## License

MIT
