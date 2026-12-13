"""The documentation graph.

    START → planner ─┬─ Send → module_analyzer ─┐
                     ├─ Send → module_analyzer ─┼→ synthesizer → doc_writer → END
                     └─ Send → module_analyzer ─┘

The planner and the diagram are deterministic; only the analyzers (in parallel, bounded by
``max_concurrency``) and the synthesizer call an LLM, each through the run's budget.
"""

from dataclasses import dataclass, field
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from legacy_lens.config import Settings
from legacy_lens.graph.analyzer import analyze_module
from legacy_lens.graph.budget import BudgetTracker
from legacy_lens.graph.diagram import dependency_edges, group_chunks, mermaid
from legacy_lens.graph.planner import plan_modules
from legacy_lens.graph.state import AnalyzerTask, DocState
from legacy_lens.graph.synthesizer import synthesize
from legacy_lens.graph.writer import write_docs
from legacy_lens.ingest.models import Chunk
from legacy_lens.rag.providers import NodeModel
from legacy_lens.rag.store import ChunkStore

DocGraph = CompiledStateGraph[DocState, None, DocState, DocState]


@dataclass
class GraphDeps:
    store: ChunkStore
    analyzer: NodeModel
    synthesizer: NodeModel
    budget: BudgetTracker
    settings: Settings
    title: str = "Codebase documentation"
    _chunks: dict[str, list[Chunk]] = field(default_factory=dict, init=False)
    _edges: list[str] = field(default_factory=list, init=False)


def build_graph(deps: GraphDeps) -> DocGraph:
    s = deps.settings

    def planner(state: DocState) -> dict[str, Any]:
        chunks = deps.store.list_chunks(state["repo_id"])
        deps._chunks.update(group_chunks(chunks))
        modules, notes = plan_modules(chunks, max_files=s.module_max_files, max_modules=s.max_modules)
        edges = dependency_edges(modules, deps._chunks)
        names = {m.slug: m.name for m in modules}
        deps._edges[:] = [f"{names[a]} -> {names[b]}" for a, b in sorted(edges)]
        return {"modules": modules, "notes": notes, "diagram": mermaid(modules, edges)}

    def fan_out(state: DocState) -> list[Send] | str:
        modules = state.get("modules", [])
        if not modules:
            return "synthesizer"
        return [Send("module_analyzer", AnalyzerTask(module=m)) for m in modules]

    def module_analyzer(state: AnalyzerTask) -> dict[str, Any]:
        module = state["module"]
        chunks = [c for f in module.files for c in deps._chunks.get(f, [])]
        report = analyze_module(
            module, chunks, llm=deps.analyzer, budget=deps.budget, max_chars=s.module_context_chars
        )
        return {"analyses": [report]}

    def synthesizer(state: DocState) -> dict[str, Any]:
        reports = sorted(state.get("analyses", []), key=lambda r: r.module.name)
        overview, status = synthesize(reports, deps._edges, llm=deps.synthesizer, budget=deps.budget)
        return {"overview": overview, "overview_status": status}

    def doc_writer(state: DocState) -> dict[str, Any]:
        docs = write_docs(
            title=deps.title,
            overview=state.get("overview", ""),
            diagram=state.get("diagram", "graph LR"),
            reports=state.get("analyses", []),
            notes=state.get("notes", []),
            usage=deps.budget.snapshot(),
        )
        return {"docs": docs}

    graph = StateGraph(DocState)
    graph.add_node("planner", planner)
    graph.add_node("module_analyzer", module_analyzer, input_schema=AnalyzerTask)
    graph.add_node("synthesizer", synthesizer)
    graph.add_node("doc_writer", doc_writer)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", fan_out, ["module_analyzer", "synthesizer"])
    graph.add_edge("module_analyzer", "synthesizer")
    graph.add_edge("synthesizer", "doc_writer")
    graph.add_edge("doc_writer", END)
    return graph.compile()
