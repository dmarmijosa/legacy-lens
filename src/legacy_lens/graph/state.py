"""Graph state and the structured outputs the agents produce."""

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

AnalysisStatus = Literal["ok", "fallback", "skipped_budget"]


class Module(BaseModel):
    """A group of files documented together (one directory, capped in size)."""

    name: str  # e.g. "src/main/java/com/acme" or "src/main/java/com/acme (2)"
    slug: str  # file-name safe, unique within the run
    files: list[str]


class ModuleAnalysis(BaseModel):
    """What the analyzer LLM must return, as JSON."""

    summary: str = Field(min_length=1)
    responsibilities: list[str] = Field(default_factory=list)
    key_symbols: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)


class ModuleReport(BaseModel):
    module: Module
    analysis: ModuleAnalysis
    status: AnalysisStatus
    context_truncated: bool = False


class DocState(TypedDict, total=False):
    repo_id: str
    modules: list[Module]
    # Parallel analyzers each append one report; the reducer merges them.
    analyses: Annotated[list[ModuleReport], operator.add]
    overview: str
    overview_status: AnalysisStatus
    diagram: str
    docs: dict[str, str]
    notes: Annotated[list[str], operator.add]


class AnalyzerTask(TypedDict):
    """Payload of each ``Send`` to the analyzer node."""

    module: Module
