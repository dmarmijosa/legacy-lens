"""Synthesizer: one LLM call that turns the module analyses into a repository overview."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from legacy_lens.graph.budget import BudgetTracker
from legacy_lens.graph.state import AnalysisStatus, ModuleReport
from legacy_lens.rag.providers import NodeModel

SYSTEM_PROMPT = """You are a software architect writing the overview of a legacy codebase.
You receive per-module analyses and the module dependency edges.
Write Markdown (no top-level heading) with these sections:
### Purpose
### Architecture
### Main flows
### Risks and modernization priorities
Be concrete, refer to modules by name, stay under 500 words.
Do not invent modules or behaviour that the analyses do not mention."""

FAKE_OVERVIEW = "(fake model) Set LL_SYNTHESIZER_MODEL or LL_CHAT_PROVIDER for a real overview."


def _brief(reports: list[ModuleReport], edges: list[str]) -> str:
    lines: list[str] = []
    for r in reports:
        a = r.analysis
        lines.append(f"## {r.module.name} ({len(r.module.files)} files, analysis: {r.status})")
        lines.append(a.summary)
        for label, items in (
            ("Responsibilities", a.responsibilities),
            ("Key symbols", a.key_symbols),
            ("Dependencies", a.dependencies),
            ("Risks", a.risks),
        ):
            if items:
                lines.append(f"{label}: " + "; ".join(items))
        lines.append("")
    lines.append("## Dependency edges (A -> B means A uses symbols declared in B)")
    lines.extend(edges or ["(none detected)"])
    return "\n".join(lines)


def deterministic_overview(reports: list[ModuleReport], reason: str) -> str:
    ok = sum(r.status == "ok" for r in reports)
    return (
        f"_{reason}_\n\n"
        f"The repository was split into {len(reports)} module(s); {ok} were analyzed by the model. "
        "See the module table below for per-module summaries."
    )


def synthesize(
    reports: list[ModuleReport],
    edges: list[str],
    *,
    llm: NodeModel,
    budget: BudgetTracker,
) -> tuple[str, AnalysisStatus]:
    if not reports:
        return "No source files were found in the index for this repository.", "fallback"
    brief = _brief(reports, edges)
    prompt_chars = len(SYSTEM_PROMPT) + len(brief)
    reservation = budget.reserve(prompt_chars)
    if reservation is None:
        return deterministic_overview(
            reports, "Overview not generated: token budget exhausted."
        ), "skipped_budget"
    try:
        message = llm.model.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(brief)])
    except Exception:
        budget.release(reservation)
        raise
    reply = message if isinstance(message, AIMessage) else AIMessage(content=message.text)
    budget.record("synthesizer", llm.name, reservation, reply, prompt_chars)
    text = reply.text.strip()
    if not text:
        return deterministic_overview(reports, "The model returned an empty overview."), "fallback"
    return text, "ok"
