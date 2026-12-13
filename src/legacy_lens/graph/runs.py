"""In-memory registry of documentation runs, executed in worker threads.

Each run streams graph updates (``stream_mode="updates"``) into an append-only event list
that SSE clients follow. State is lost on restart; a Postgres checkpointer is on the roadmap.
"""

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from legacy_lens.graph.budget import BudgetTracker
from legacy_lens.graph.pipeline import GraphDeps, build_graph
from legacy_lens.graph.state import ModuleReport

RunStatus = Literal["queued", "running", "done", "failed"]
TERMINAL: frozenset[RunStatus] = frozenset({"done", "failed"})


@dataclass
class Run:
    id: str
    repo_id: str
    budget: BudgetTracker
    status: RunStatus = "queued"
    events: list[dict[str, Any]] = field(default_factory=list)
    docs: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    _cond: threading.Condition = field(default_factory=threading.Condition, repr=False)

    def emit(self, event: dict[str, Any], status: RunStatus | None = None) -> None:
        with self._cond:
            self.events.append(event)
            if status is not None:
                self.status = status
            self._cond.notify_all()

    def wait_events(self, after: int, timeout: float) -> tuple[list[dict[str, Any]], bool]:
        """Events after index ``after`` (blocking up to ``timeout``) and whether the run ended."""
        with self._cond:
            if len(self.events) <= after and self.status not in TERMINAL:
                self._cond.wait(timeout)
            return self.events[after:], self.status in TERMINAL


def _event(node: str, update: dict[str, Any] | None) -> dict[str, Any]:
    update = update or {}
    match node:
        case "planner":
            modules = update.get("modules", [])
            return {"type": "planned", "modules": [m.name for m in modules], "notes": update.get("notes", [])}
        case "module_analyzer":
            report: ModuleReport = update["analyses"][0]
            return {"type": "module_analyzed", "module": report.module.name, "status": report.status}
        case "synthesizer":
            return {"type": "overview", "status": update.get("overview_status")}
        case "doc_writer":
            return {"type": "docs_written", "files": sorted(update.get("docs", {}))}
        case _:
            return {"type": "node", "node": node}


class RunRegistry:
    def __init__(self) -> None:
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()

    def get(self, run_id: str) -> Run | None:
        with self._lock:
            return self._runs.get(run_id)

    def start(
        self,
        repo_id: str,
        make_deps: Callable[[BudgetTracker], GraphDeps],
        budget: BudgetTracker,
        max_concurrency: int,
    ) -> Run:
        run = Run(id=str(uuid.uuid4()), repo_id=repo_id, budget=budget)
        with self._lock:
            self._runs[run.id] = run
        thread = threading.Thread(
            target=self._execute, args=(run, make_deps(budget), max_concurrency), daemon=True
        )
        thread.start()
        return run

    @staticmethod
    def _execute(run: Run, deps: GraphDeps, max_concurrency: int) -> None:
        run.emit({"type": "started", "run_id": run.id}, status="running")
        try:
            graph = build_graph(deps)
            for chunk in graph.stream(
                {"repo_id": run.repo_id}, {"max_concurrency": max_concurrency}, stream_mode="updates"
            ):
                for node, update in chunk.items():
                    if node == "doc_writer" and update:
                        run.docs = update.get("docs", {})
                    run.emit(_event(node, update))
        except Exception as exc:  # surfaced to the client, never swallowed
            run.error = f"{type(exc).__name__}: {exc}"
            run.emit({"type": "failed", "error": run.error}, status="failed")
            return
        run.emit({"type": "done", "usage": run.budget.snapshot()}, status="done")
