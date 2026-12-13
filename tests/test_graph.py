import json
import threading
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult

from legacy_lens.config import Settings
from legacy_lens.graph.analyzer import build_context, parse_analysis
from legacy_lens.graph.budget import BudgetTracker
from legacy_lens.graph.diagram import dependency_edges, group_chunks
from legacy_lens.graph.pipeline import GraphDeps, build_graph
from legacy_lens.graph.planner import plan_modules
from legacy_lens.graph.state import Module
from legacy_lens.ingest.models import Chunk
from legacy_lens.rag.providers import NodeModel, parse_model_spec
from legacy_lens.rag.store import InMemoryChunkStore

ANALYSIS = json.dumps(
    {
        "summary": "Handles things. More detail.",
        "responsibilities": ["Do X"],
        "key_symbols": ["Thing"],
        "dependencies": ["db"],
        "risks": ["no tests"],
    }
)


def chunk(path: str, symbol: str | None, content: str, start: int = 1) -> Chunk:
    lines = content.count("\n") + 1
    return Chunk(path, "java", "class_declaration", symbol, start, start + lines - 1, content)


CHUNKS = [
    chunk(
        "app/web/OwnerController.java", "OwnerController", "class OwnerController { OwnerRepository repo; }"
    ),
    chunk("app/web/VetController.java", "VetController", "class VetController { VetService s; }"),
    chunk("app/data/OwnerRepository.java", "OwnerRepository", "interface OwnerRepository { Owner find(); }"),
    chunk("app/data/VetService.java", "VetService", "class VetService { }"),
    chunk("Main.java", "Main", "class Main { OwnerController c; }"),
]


class CountingFake(FakeListChatModel):
    """Thread-safe fake that counts calls and the peak number running at once."""

    calls: int = 0
    active: int = 0
    peak: int = 0
    lock: Any = None

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        assert self.lock is not None
        with self.lock:
            self.calls += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            threading.Event().wait(0.05)
            return super()._generate(*args, **kwargs)
        finally:
            with self.lock:
                self.active -= 1


def make_deps(
    store: InMemoryChunkStore, *, max_tokens: int = 100_000, analyzer_reply: str = ANALYSIS
) -> GraphDeps:
    analyzer = CountingFake(responses=[analyzer_reply], lock=threading.Lock())
    return GraphDeps(
        store=store,
        analyzer=NodeModel(analyzer, "fake-analyzer"),
        synthesizer=NodeModel(FakeListChatModel(responses=["### Purpose\nA pet clinic."]), "fake-synth"),
        budget=BudgetTracker(max_tokens=max_tokens),
        settings=Settings(module_max_files=10, max_modules=10),
        title="Docs",
    )


def seeded_store() -> tuple[InMemoryChunkStore, str]:
    store = InMemoryChunkStore()
    repo_id = store.create_repo("fixture")
    store.add_chunks(repo_id, CHUNKS, [[1.0, 0.0]] * len(CHUNKS))
    return store, repo_id


def test_planner_groups_by_directory_and_splits_large_dirs() -> None:
    modules, notes = plan_modules(CHUNKS, max_files=1, max_modules=10)
    names = [m.name for m in modules]
    assert names == ["(root)", "app/data (1)", "app/data (2)", "app/web (1)", "app/web (2)"]
    assert len({m.slug for m in modules}) == len(modules)
    assert notes == []


def test_planner_caps_module_count_and_reports_dropped() -> None:
    modules, notes = plan_modules(CHUNKS, max_files=10, max_modules=2)
    assert len(modules) == 2
    assert "(root)" in notes[0]


def test_dependency_edges_from_symbol_references() -> None:
    modules, _ = plan_modules(CHUNKS, max_files=10, max_modules=10)
    slug = {m.name: m.slug for m in modules}
    edges = dependency_edges(modules, group_chunks(CHUNKS))
    assert (slug["app/web"], slug["app/data"]) in edges
    assert (slug["(root)"], slug["app/web"]) in edges
    assert (slug["app/data"], slug["app/web"]) not in edges


def test_full_graph_documents_every_module_in_parallel() -> None:
    store, repo_id = seeded_store()
    deps = make_deps(store)
    out = build_graph(deps).invoke({"repo_id": repo_id}, {"max_concurrency": 3})

    docs = out["docs"]
    assert {"index.md", "index.html"} <= docs.keys()
    module_docs = [k for k in docs if k.startswith("modules/")]
    assert len(module_docs) == len(out["modules"]) == 3
    assert all(r.status == "ok" for r in out["analyses"])
    analyzer = deps.analyzer.model
    assert isinstance(analyzer, CountingFake)
    assert analyzer.calls == 3
    assert analyzer.peak > 1  # analyzers really ran concurrently
    assert "A pet clinic." in docs["index.md"]
    assert "```mermaid" in docs["index.md"]
    assert "-->" in out["diagram"]
    assert "Do X" in docs["modules/app-web.md"]
    usage = deps.budget.snapshot()
    assert {n["node"] for n in usage["by_node"]} == {"module_analyzer", "synthesizer"}


def test_budget_exhaustion_degrades_gracefully() -> None:
    store, repo_id = seeded_store()
    deps = make_deps(store, max_tokens=10)
    out = build_graph(deps).invoke({"repo_id": repo_id})

    assert {r.status for r in out["analyses"]} == {"skipped_budget"}
    assert out["overview_status"] == "skipped_budget"
    assert "Token budget exhausted" in out["docs"]["index.md"]
    assert "OwnerController" in out["docs"]["modules/app-web.md"]  # deterministic fallback symbols
    assert deps.budget.total_tokens == 0


def test_invalid_json_falls_back() -> None:
    store, repo_id = seeded_store()
    out = build_graph(make_deps(store, analyzer_reply="Sorry, I cannot do JSON")).invoke({"repo_id": repo_id})
    assert {r.status for r in out["analyses"]} == {"fallback"}


def test_html_escapes_raw_script() -> None:
    store = InMemoryChunkStore()
    repo_id = store.create_repo("x")
    evil = chunk("evil/Evil.java", "Evil", "class Evil {}")
    store.add_chunks(repo_id, [evil], [[1.0]])
    reply = json.dumps(
        {"summary": "<script>alert(1)</script> bad", "risks": ["<img src=x onerror=alert(1)>"]}
    )
    out = build_graph(make_deps(store, analyzer_reply=reply)).invoke({"repo_id": repo_id})
    page = out["docs"]["index.html"]
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<img src=x" not in page


def test_parse_analysis_accepts_fenced_json() -> None:
    assert parse_analysis(f"Here you go:\n```json\n{ANALYSIS}\n```") is not None
    assert parse_analysis('{"summary": ""}') is None
    assert parse_analysis("no json") is None


def test_build_context_truncates() -> None:
    module = Module(name="m", slug="m", files=["a"])
    big = [chunk("a", f"S{i}", "x" * 500, start=i * 10) for i in range(10)]
    text, truncated = build_context(module, big, max_chars=1200)
    assert truncated
    assert len(text) < 1300


def test_budget_records_real_usage_and_cost() -> None:
    budget = BudgetTracker(max_tokens=10_000, prices={"m": (3.0, 15.0)})
    res = budget.reserve(400)
    assert res is not None
    msg = AIMessage("ok", usage_metadata={"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200})
    budget.record("n", "m", res, msg, 400)
    snap = budget.snapshot()
    assert snap["total_tokens"] == 1200
    assert snap["cost_usd"] == pytest.approx(0.006)
    assert snap["by_node"][0]["estimated"] is False


def test_model_spec_parsing() -> None:
    assert parse_model_spec("anthropic:claude-haiku-5-5") == ("anthropic", "claude-haiku-5-5")
    with pytest.raises(ValueError):
        parse_model_spec("claude-haiku")
    with pytest.raises(ValueError):
        parse_model_spec("acme:model")
