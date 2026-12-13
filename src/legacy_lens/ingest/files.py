"""Walk a repository and select the source files worth analysing."""

from collections.abc import Iterator
from pathlib import Path

from legacy_lens.ingest.models import SourceFile

LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".java": "java",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".py": "python",
}

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "dist",
        "build",
        "target",
        "out",
        ".angular",
        ".next",
        "coverage",
        "__pycache__",
        ".venv",
        "venv",
        "vendor",
    }
)

IGNORED_SUFFIXES: tuple[str, ...] = (".min.js", ".d.ts", ".spec.ts.snap")


def detect_language(path: Path) -> str | None:
    if path.name.endswith(IGNORED_SUFFIXES):
        return None
    return LANGUAGE_BY_EXTENSION.get(path.suffix.lower())


def iter_source_files(root: Path, *, max_file_bytes: int) -> Iterator[SourceFile]:
    """Yield supported source files under ``root``, skipping vendored and build output."""
    root = root.resolve()
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in IGNORED_DIRS for part in rel.parts[:-1]):
            continue
        if not path.is_file() or path.is_symlink():
            continue
        language = detect_language(path)
        if language is None or path.stat().st_size > max_file_bytes:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        yield SourceFile(path=rel.as_posix(), language=language, text=text)
