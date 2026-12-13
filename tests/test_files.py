from pathlib import Path

from legacy_lens.ingest.files import iter_source_files


def test_selects_supported_sources_and_skips_vendored(sample_repo: Path) -> None:
    files = {f.path: f.language for f in iter_source_files(sample_repo, max_file_bytes=100_000)}
    assert files == {
        "scripts_report.py": "python",
        "src/main/java/com/acme/LoginService.java": "java",
        "web/src/app/invoice.service.ts": "typescript",
    }


def test_skips_files_over_size_limit(sample_repo: Path) -> None:
    assert list(iter_source_files(sample_repo, max_file_bytes=10)) == []
