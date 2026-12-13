# legacy-lens

**Multi-agent documentation and Q&A for legacy codebases.**
Point it at a repository (Java, Angular/TypeScript, JavaScript, Python) and ask questions about the code. Every answer cites the exact `file:line` ranges it was built from.

![CI](https://github.com/dmarmijosa/legacy-lens/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-3670A0?logo=python&logoColor=ffdd54)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![pgvector](https://img.shields.io/badge/pgvector-PostgreSQL-316192?logo=postgresql&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)

> **Status: week 1 of 3.** Ingestion, syntax-aware chunking, pgvector RAG and the Q&A API are done.
> Next up: the LangGraph agent pipeline that writes Markdown/HTML documentation (see [Roadmap](#roadmap)).

## How it works

```
git clone --depth 1 ─► file filter ─► tree-sitter chunker ─► embeddings ─► PostgreSQL + pgvector (HNSW, cosine)
                                                                                  │
question ─► embed ─► top-k chunks ─► LLM (Claude / OpenAI / Gemini) ─► answer with [n] citations
```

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
- [ ] **Week 2:** LangGraph pipeline (planner → parallel module analyzers via `Send` → synthesizer → Markdown/HTML doc writer), SSE progress streaming, per-run token and cost budget, model choice per node
- [ ] **Week 3:** evaluation set (LLM-as-judge) with published results, deployed demo, optional Angular UI

## Project layout

```
src/legacy_lens/
├── api/        FastAPI app and request/response models
├── ingest/     repo cloning, file selection, tree-sitter chunker
└── rag/        embeddings/chat factories, pgvector store, indexer, answering
tests/          unit, API and pgvector integration tests (+ a small multi-language fixture repo)
```

## License

MIT
