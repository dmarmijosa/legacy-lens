"""Split source files into chunks along syntactic boundaries using tree-sitter.

Top-level declarations become chunks; large classes are split into their members
so each chunk stays small enough to embed and to cite precisely.
"""

from functools import cache

import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from legacy_lens.ingest.models import Chunk, SourceFile

_LANGUAGES = {
    "java": tree_sitter_java.language,
    "javascript": tree_sitter_javascript.language,
    "typescript": tree_sitter_typescript.language_typescript,
    "tsx": tree_sitter_typescript.language_tsx,
    "python": tree_sitter_python.language,
}

# Node types that represent a declaration worth its own chunk.
_DECLARATIONS = frozenset(
    {
        # Java
        "class_declaration",
        "interface_declaration",
        "enum_declaration",
        "record_declaration",
        "method_declaration",
        "constructor_declaration",
        # TypeScript / JavaScript
        "function_declaration",
        "generator_function_declaration",
        "abstract_class_declaration",
        "method_definition",
        "lexical_declaration",
        "type_alias_declaration",
        # Python
        "function_definition",
        "class_definition",
        "decorated_definition",
    }
)

# Containers whose members are split out when the container is too large.
_CONTAINERS = frozenset(
    {
        "class_declaration",
        "abstract_class_declaration",
        "interface_declaration",
        "enum_declaration",
        "class_definition",
        "decorated_definition",
    }
)

_BODY_FIELDS = ("body",)


@cache
def _parser(language: str) -> Parser:
    return Parser(Language(_LANGUAGES[language]()))


def _unwrap(node: Node) -> Node:
    """``export class X`` / ``@decorator def f`` → the inner declaration."""
    if node.type == "export_statement":
        decl = node.child_by_field_name("declaration")
        if decl is not None:
            return decl
    return node


def _symbol(node: Node) -> str | None:
    inner = node
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition") or node
    name = inner.child_by_field_name("name")
    if name is not None and name.text is not None:
        return name.text.decode("utf-8", errors="replace")
    return None


def _body_members(node: Node) -> list[Node]:
    inner = node
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition") or node
    for field in _BODY_FIELDS:
        body = inner.child_by_field_name(field)
        if body is not None:
            return [_unwrap(c) for c in body.named_children]
    return []


class Chunker:
    def __init__(self, *, max_chunk_lines: int = 120) -> None:
        self.max_chunk_lines = max_chunk_lines

    def chunk(self, source: SourceFile) -> list[Chunk]:
        if source.language not in _LANGUAGES:
            return self._line_windows(source)
        data = source.text.encode("utf-8")
        tree = _parser(source.language).parse(data)
        lines = source.text.splitlines()

        chunks: list[Chunk] = []
        for node in tree.root_node.named_children:
            self._collect(_unwrap(node), source, lines, chunks, parent=None)
        return chunks or self._line_windows(source)

    def _collect(
        self,
        node: Node,
        source: SourceFile,
        lines: list[str],
        out: list[Chunk],
        parent: str | None,
    ) -> None:
        if node.type not in _DECLARATIONS:
            return
        start, end = node.start_point.row, node.end_point.row
        symbol = _symbol(node)
        qualified = f"{parent}.{symbol}" if parent and symbol else symbol or parent
        too_big = end - start + 1 > self.max_chunk_lines
        members = _body_members(node) if node.type in _CONTAINERS else []

        if too_big and members:
            # Keep the container header (signature, fields) as its own chunk,
            # then recurse into members.
            first_member = min((m.start_point.row for m in members), default=end)
            header_end = max(start, first_member - 1)
            out.append(self._make(source, lines, node.type, qualified, start, header_end))
            for member in members:
                self._collect(member, source, lines, out, parent=qualified)
            return

        if too_big:
            for lo in range(start, end + 1, self.max_chunk_lines):
                hi = min(lo + self.max_chunk_lines - 1, end)
                out.append(self._make(source, lines, node.type, qualified, lo, hi))
            return

        out.append(self._make(source, lines, node.type, qualified, start, end))

    @staticmethod
    def _make(
        source: SourceFile,
        lines: list[str],
        kind: str,
        symbol: str | None,
        start_row: int,
        end_row: int,
    ) -> Chunk:
        return Chunk(
            path=source.path,
            language=source.language,
            kind=kind,
            symbol=symbol,
            start_line=start_row + 1,
            end_line=end_row + 1,
            content="\n".join(lines[start_row : end_row + 1]),
        )

    def _line_windows(self, source: SourceFile) -> list[Chunk]:
        lines = source.text.splitlines()
        if not lines:
            return []
        step = self.max_chunk_lines
        return [
            self._make(source, lines, "window", None, lo, min(lo + step, len(lines)) - 1)
            for lo in range(0, len(lines), step)
        ]
