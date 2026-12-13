from legacy_lens.ingest.chunker import Chunker
from legacy_lens.ingest.models import SourceFile

JAVA = """package x;

public class Big {
    private int a;

    public int one() {
        return 1;
    }

    public int two() {
        return 2;
    }
}
"""


def test_small_java_class_is_one_chunk() -> None:
    chunks = Chunker(max_chunk_lines=50).chunk(SourceFile("Big.java", "java", JAVA))
    assert [(c.kind, c.symbol, c.start_line, c.end_line) for c in chunks] == [
        ("class_declaration", "Big", 3, 13)
    ]


def test_large_class_is_split_into_header_and_members() -> None:
    chunks = Chunker(max_chunk_lines=5).chunk(SourceFile("Big.java", "java", JAVA))
    symbols = [c.symbol for c in chunks]
    assert symbols[0] == "Big"
    assert "Big.one" in symbols and "Big.two" in symbols
    one = next(c for c in chunks if c.symbol == "Big.one")
    assert one.location == "Big.java:6-8"
    assert "return 1;" in one.content


def test_typescript_exports_and_functions() -> None:
    src = (
        "export class Svc {\n  run(): void {}\n}\n\n"
        "export function helper(x: number): number {\n  return x;\n}\n"
        "const internal = () => 1;\n"
    )
    chunks = Chunker().chunk(SourceFile("a.ts", "typescript", src))
    assert [c.symbol for c in chunks[:2]] == ["Svc", "helper"]
    assert chunks[2].kind == "lexical_declaration"


def test_python_functions_and_classes() -> None:
    src = "def f():\n    return 1\n\n\nclass C:\n    def m(self):\n        pass\n"
    chunks = Chunker().chunk(SourceFile("m.py", "python", src))
    assert [(c.kind, c.symbol) for c in chunks] == [
        ("function_definition", "f"),
        ("class_definition", "C"),
    ]


def test_file_without_declarations_falls_back_to_line_windows() -> None:
    src = "\n".join(f"console.log({i});" for i in range(10))
    chunks = Chunker(max_chunk_lines=4).chunk(SourceFile("s.js", "javascript", src))
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 4), (5, 8), (9, 10)]
    assert all(c.kind == "window" for c in chunks)
