"""Deterministic module dependency diagram (Mermaid).

Edges come from symbol references, not from the LLM: module A depends on module B when
A's code mentions a top-level symbol (class, function, interface) declared in B. This
works the same for Java, TypeScript, JavaScript and Python and never hallucinates.
"""

import re
from collections import defaultdict

from legacy_lens.graph.state import Module
from legacy_lens.ingest.models import Chunk

_MIN_SYMBOL_LEN = 4


def dependency_edges(modules: list[Module], chunks_by_file: dict[str, list[Chunk]]) -> set[tuple[str, str]]:
    owner: dict[str, str] = {}
    ambiguous: set[str] = set()
    for m in modules:
        for f in m.files:
            for c in chunks_by_file.get(f, []):
                sym = c.symbol
                if not sym or "." in sym or len(sym) < _MIN_SYMBOL_LEN:
                    continue
                if owner.get(sym, m.slug) != m.slug:
                    ambiguous.add(sym)
                owner.setdefault(sym, m.slug)
    for sym in ambiguous:
        owner.pop(sym, None)
    if not owner:
        return set()

    pattern = re.compile(
        r"\b(" + "|".join(re.escape(s) for s in sorted(owner, key=len, reverse=True)) + r")\b"
    )
    edges: set[tuple[str, str]] = set()
    for m in modules:
        text = "\n".join(c.content for f in m.files for c in chunks_by_file.get(f, []))
        for sym in set(pattern.findall(text)):
            target = owner[sym]
            if target != m.slug:
                edges.add((m.slug, target))
    return edges


def _label(text: str) -> str:
    return re.sub(r'["<>`\\]', "", text)


def mermaid(modules: list[Module], edges: set[tuple[str, str]]) -> str:
    ids = {m.slug: f"m{i}" for i, m in enumerate(modules)}
    lines = ["graph LR"]
    lines += [f'  {ids[m.slug]}["{_label(m.name)}"]' for m in modules]
    lines += [f"  {ids[a]} --> {ids[b]}" for a, b in sorted(edges) if a in ids and b in ids]
    return "\n".join(lines)


def group_chunks(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    out: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        out[c.path].append(c)
    return dict(out)
