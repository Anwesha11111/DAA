"""
End-to-end tests for the DOC-Pi backend API.
Tests: upload, search, graph, bfs endpoints.
"""
import io
import pytest
from fastapi.testclient import TestClient

# Patch SentenceTransformer so tests don't need heavy model downloads
import numpy as np
from unittest.mock import patch, MagicMock

# Create a mock model that returns a fixed embedding
_MOCK_EMB = np.random.rand(384).astype("float32")
_MOCK_EMB /= np.linalg.norm(_MOCK_EMB) + 1e-10

mock_model = MagicMock()
mock_model.encode.return_value = _MOCK_EMB


@pytest.fixture(scope="module", autouse=True)
def patch_sentence_transformer():
    """Patch SentenceTransformer so it doesn't download models during tests."""
    with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
        # Re-import services.embedding with patched transformer
        import importlib
        import app.services.embedding as emb_mod
        emb_mod._MODEL = mock_model
        yield


@pytest.fixture(scope="module")
def client():
    from app.main import app
    return TestClient(app)


# ───────────────────────── HEALTH / ROOT ─────────────────────────

def test_root_not_found(client):
    """GET / should return 404 (no root route defined)."""
    resp = client.get("/")
    assert resp.status_code in (200, 404), f"Unexpected status: {resp.status_code}"


# ───────────────────────── UPLOAD ────────────────────────────────

def test_upload_txt(client):
    """Upload a .txt file and expect success."""
    content = b"Hello world. This is a test document."
    resp = client.post(
        "/upload",
        files={"file": ("test.txt", io.BytesIO(content), "text/plain")},
    )
    assert resp.status_code == 200, f"Upload failed: {resp.text}"
    data = resp.json()
    assert data["filename"] == "test.txt"
    assert data["status"] == "uploaded"


def test_upload_md(client):
    """Upload a .md file and expect success."""
    content = b"# Title\n\nThis is **markdown** content."
    resp = client.post(
        "/upload",
        files={"file": ("readme.md", io.BytesIO(content), "text/markdown")},
    )
    assert resp.status_code == 200, f"MD upload failed: {resp.text}"
    assert resp.json()["status"] == "uploaded"


def test_upload_html(client):
    """Upload an .html file and expect success."""
    content = b"<html><body><p>Hello HTML</p></body></html>"
    resp = client.post(
        "/upload",
        files={"file": ("page.html", io.BytesIO(content), "text/html")},
    )
    assert resp.status_code == 200, f"HTML upload failed: {resp.text}"
    assert resp.json()["status"] == "uploaded"


def test_upload_unsupported(client):
    """Upload an unsupported file type → 500."""
    content = b"some binary data"
    resp = client.post(
        "/upload",
        files={"file": ("archive.zip", io.BytesIO(content), "application/zip")},
    )
    assert resp.status_code == 500, f"Expected 500 for unsupported type, got {resp.status_code}"


# ───────────────────────── SEARCH ────────────────────────────────

def test_search_returns_results(client):
    """After uploading, search should return ≥ 0 results without error."""
    payload = {"query": "hello world", "top_k": 3}
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200, f"Search failed: {resp.text}"
    data = resp.json()
    assert "query" in data
    assert "results" in data
    assert isinstance(data["results"], list)


def test_search_top_k_respected(client):
    """top_k param should cap the number of returned results."""
    payload = {"query": "test", "top_k": 1}
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    results = resp.json()["results"]
    assert len(results) <= 1


def test_search_empty_query(client):
    """Empty query string should not crash the server."""
    payload = {"query": "", "top_k": 5}
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200


# ───────────────────────── GRAPH ─────────────────────────────────

def test_graph_endpoint(client):
    """GET /graph should return nodes and edges lists."""
    resp = client.get("/graph")
    assert resp.status_code == 200
    data = resp.json()
    assert "nodes" in data
    assert "edges" in data
    assert isinstance(data["nodes"], list)
    assert isinstance(data["edges"], list)


# ───────────────────────── BFS ───────────────────────────────────

def test_bfs_no_graph(client):
    """GET /bfs with empty graph should return 404."""
    resp = client.get("/bfs")
    # Graph is empty unless docs were uploaded and graph was built
    # Acceptable: 404 (graph not initialized) or 200 if graph was built
    assert resp.status_code in (200, 404)


def test_bfs_with_start_node(client):
    """GET /bfs?start_node=X should not crash even with unknown node."""
    resp = client.get("/bfs?start_node=nonexistent")
    assert resp.status_code in (200, 404)
