"""Deterministic planner: group indexed files into modules by directory."""

import posixpath
import re
from collections import defaultdict

from legacy_lens.graph.state import Module
from legacy_lens.ingest.models import Chunk

ROOT = "(root)"


def _slug(name: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "root"
    slug, n = base, 2
    while slug in taken:
        slug, n = f"{base}-{n}", n + 1
    taken.add(slug)
    return slug


def plan_modules(chunks: list[Chunk], *, max_files: int, max_modules: int) -> tuple[list[Module], list[str]]:
    """Return modules (one per directory, split every ``max_files`` files) and planner notes.

    When there are more than ``max_modules`` modules, the ones with the most code are kept
    and the rest are listed in the notes, so the output never silently drops code.
    """
    size_by_file: dict[str, int] = defaultdict(int)
    for c in chunks:
        size_by_file[c.path] += len(c.content)

    by_dir: dict[str, list[str]] = defaultdict(list)
    for path in sorted(size_by_file):
        by_dir[posixpath.dirname(path) or ROOT].append(path)

    groups: list[tuple[str, list[str]]] = []
    for directory in sorted(by_dir):
        files = by_dir[directory]
        parts = [files[i : i + max_files] for i in range(0, len(files), max_files)]
        for n, part in enumerate(parts, start=1):
            groups.append((directory if len(parts) == 1 else f"{directory} ({n})", part))

    notes: list[str] = []
    if len(groups) > max_modules:
        ranked = sorted(groups, key=lambda g: sum(size_by_file[f] for f in g[1]), reverse=True)
        kept = {name for name, _ in ranked[:max_modules]}
        dropped = [name for name, _ in groups if name not in kept]
        groups = [g for g in groups if g[0] in kept]
        notes.append(
            f"Planner kept the {max_modules} largest modules (LL_MAX_MODULES); not documented: "
            + ", ".join(dropped)
        )

    taken: set[str] = set()
    return [Module(name=name, slug=_slug(name, taken), files=files) for name, files in groups], notes
