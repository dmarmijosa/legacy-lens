"""Data structures shared by the ingestion pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SourceFile:
    """A source file selected for analysis. ``path`` is relative to the repo root."""

    path: str
    language: str
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """A semantically meaningful slice of a source file (class, method, function…)."""

    path: str
    language: str
    kind: str
    symbol: str | None
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    content: str

    @property
    def location(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"
