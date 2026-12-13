from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from legacy_lens.api.app import Services, create_app
from legacy_lens.config import Settings
from legacy_lens.ingest.chunker import Chunker
from legacy_lens.rag.store import InMemoryChunkStore


@pytest.fixture
def client() -> TestClient:
    settings = Settings(allow_local_paths=True, embedding_dim=64, top_k=3)
    services = Services(
        settings=settings,
        store=InMemoryChunkStore(),
        embeddings=DeterministicFakeEmbedding(size=64),
        chat=FakeListChatModel(responses=["Login is checked in LoginService.authenticate [1]."]),
        chunker=Chunker(),
    )
    with TestClient(create_app(services)) as c:
        yield c


def test_health(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"


def test_index_local_repo_then_ask(client: TestClient, sample_repo: Path) -> None:
    res = client.post("/repos", json={"local_path": str(sample_repo)})
    assert res.status_code == 201
    body = res.json()
    assert body["files"] == 3
    assert body["chunks"] >= 5

    ask = client.post(f"/repos/{body['repo_id']}/ask", json={"question": "Where is login validated?"})
    assert ask.status_code == 200
    data = ask.json()
    assert "[1]" in data["answer"]
    assert len(data["sources"]) == 3
    assert data["sources"][0]["ref"] == 1
    assert all(s["start_line"] <= s["end_line"] for s in data["sources"])


def test_unknown_repo_is_404(client: TestClient) -> None:
    assert client.post("/repos/nope/ask", json={"question": "anything?"}).status_code == 404


def test_requires_exactly_one_source(client: TestClient) -> None:
    assert client.post("/repos", json={}).status_code == 422


def test_rejects_unsafe_repo_url(client: TestClient) -> None:
    res = client.post("/repos", json={"repo_url": "file:///etc"})
    assert res.status_code == 400


def test_local_paths_disabled_by_default(sample_repo: Path) -> None:
    services = Services(
        settings=Settings(),
        store=InMemoryChunkStore(),
        embeddings=DeterministicFakeEmbedding(size=8),
        chat=FakeListChatModel(responses=["x"]),
        chunker=Chunker(),
    )
    with TestClient(create_app(services)) as c:
        assert c.post("/repos", json={"local_path": str(sample_repo)}).status_code == 403


def test_docs_run_streams_events_and_serves_docs(client: TestClient, sample_repo: Path) -> None:
    repo_id = client.post("/repos", json={"local_path": str(sample_repo)}).json()["repo_id"]
    res = client.post(f"/repos/{repo_id}/docs")
    assert res.status_code == 202
    run_id = res.json()["run_id"]

    with client.stream("GET", f"/runs/{run_id}/events") as stream:
        body = "".join(stream.iter_text())
    events = [line.removeprefix("event: ") for line in body.splitlines() if line.startswith("event: ")]
    assert events[0] == "started"
    assert events[1] == "planned"
    assert events.count("module_analyzed") == 3
    assert events[-2:] == ["docs_written", "done"]

    info = client.get(f"/runs/{run_id}").json()
    assert info["status"] == "done"
    assert info["usage"]["total_tokens"] > 0
    assert "index.html" in info["docs"]

    page = client.get(f"/runs/{run_id}/docs/index.html")
    assert page.status_code == 200
    assert "default-src 'none'" in page.headers["content-security-policy"]
    md = next(d for d in info["docs"] if d.startswith("modules/"))
    assert client.get(f"/runs/{run_id}/docs/{md}").status_code == 200
    assert client.get(f"/runs/{run_id}/docs/../../etc/passwd.md").status_code == 404


def test_docs_unknown_repo_and_run(client: TestClient) -> None:
    assert client.post("/repos/nope/docs").status_code == 404
    assert client.get("/runs/nope").status_code == 404
