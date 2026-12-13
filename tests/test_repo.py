import pytest

from legacy_lens.ingest.repo import RepoFetchError, validate_repo_url


@pytest.mark.parametrize(
    "url",
    ["https://github.com/spring-projects/spring-petclinic", "https://gitlab.com/a/b.git"],
)
def test_accepts_public_https_urls(url: str) -> None:
    assert validate_repo_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "git@github.com:a/b.git",
        "file:///etc/passwd",
        "--upload-pack=touch /tmp/x",
        "https://github.com/a/b; rm -rf /",
        "http://github.com/a/b",
    ],
)
def test_rejects_unsafe_urls(url: str) -> None:
    with pytest.raises(RepoFetchError):
        validate_repo_url(url)
