"""Optional live integration tests against the local Ollama server.

Skipped during normal unit test runs unless executed explicitly with
`RUN_OLLAMA_INTEGRATION=1` or `pytest -m integration`.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.rag.embeddings import FastEmbedService
from backend.app.rag.vector_store import QdrantCodeStore
from backend.app.services.ollama_service import OllamaService
from backend.app.services.rag_service import RagService


@pytest.mark.integration
def test_live_ollama_health_and_all_five_endpoints() -> None:
    """Verify real FastAPI -> Ollama -> qwen2.5-coder-1.5b-ft:latest round-trips sequentially."""
    settings = Settings()
    app = create_app(settings=settings)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_body = health_resp.json()
        assert health_body["ollama_reachable"] is True
        assert health_body["model_available"] is True
        assert health_body["status"] == "ok"

        chat_resp = client.post(
            "/api/v1/chat",
            json={"message": "In one short paragraph, explain what a Python decorator is."},
        )
        assert chat_resp.status_code == 200
        chat_body = chat_resp.json()
        assert chat_body["success"] is True
        assert chat_body["model"].startswith("qwen2.5-coder")
        assert len(chat_body["response"]) > 10
        assert chat_body["metrics"]["latency_ms"] > 0

        gen_resp = client.post(
            "/api/v1/generate",
            json={
                "prompt": "Write a Python function is_even(n: int) -> bool",
                "language": "python",
                "requirements": ["Include type hints"],
            },
        )
        assert gen_resp.status_code == 200
        assert "is_even" in gen_resp.json()["response"]

        debug_resp = client.post(
            "/api/v1/debug",
            json={
                "code": "def add(a, b):\n    return a - b",
                "language": "python",
                "error_message": "Expected addition",
            },
        )
        assert debug_resp.status_code == 200
        assert "a + b" in (debug_resp.json().get("corrected_code") or debug_resp.json()["response"])

        explain_resp = client.post(
            "/api/v1/explain",
            json={
                "code": "def square(n: int) -> int:\n    return n * n",
                "language": "python",
                "detail_level": "low",
            },
        )
        assert explain_resp.status_code == 200
        assert len(explain_resp.json()["explanation"]) > 10

        tests_resp = client.post(
            "/api/v1/tests",
            json={
                "code": "def add(a: int, b: int) -> int:\n    return a + b",
                "language": "python",
                "framework": "pytest",
            },
        )
        assert tests_resp.status_code == 200
        assert "def test_" in tests_resp.json()["response"]


@pytest.mark.integration
def test_live_rag_ingest_search_and_ask_with_real_fastembed_and_ollama(tmp_path) -> None:
    """Verify real FastEmbed (all-MiniLM-L6-v2) + embedded Qdrant + Ollama RAG round-trip."""
    repo = tmp_path / "live_sample_repo"
    (repo / "auth").mkdir(parents=True)
    (repo / "auth" / "jwt_auth.py").write_text(
        "def verify_jwt_token(token: str, secret: str) -> dict:\n"
        "    \"\"\"Verify HS256 JWT token signature and expiration claims.\"\"\"\n"
        "    if not token:\n"
        "        raise ValueError('Missing JWT bearer token')\n"
        "    return {'sub': 'user_1', 'verified': True}\n",
        encoding="utf-8",
    )
    (repo / "db").mkdir()
    (repo / "db" / "users.sql").write_text(
        "CREATE TABLE users (\n  id INTEGER PRIMARY KEY,\n  email TEXT UNIQUE NOT NULL\n);\n",
        encoding="utf-8",
    )
    (repo / ".env").write_text("SECRET_JWT_KEY=must_never_be_ingested\n", encoding="utf-8")

    settings = Settings(
        qdrant_mode="local",
        qdrant_storage_path=str(tmp_path / "live_qdrant"),
        qdrant_collection_repo="live_rag_test_repo",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
    )
    ollama_svc = OllamaService(settings=settings)
    embedder = FastEmbedService(
        model_name=settings.embedding_model_name,
        batch_size=settings.embedding_batch_size,
    )
    store = QdrantCodeStore(
        collection_name=settings.qdrant_collection_repo,
        mode="local",
        storage_path=tmp_path / "live_qdrant",
    )
    rag_svc = RagService(
        settings=settings,
        embedder=embedder,
        store=store,
        ollama_service=ollama_svc,
    )
    app = create_app(settings=settings, ollama_service=ollama_svc, rag_service=rag_svc)

    with TestClient(app) as client:
        ingest_resp = client.post(
            "/api/v1/rag/ingest",
            json={"repo_path": str(repo), "repo_id": "live-sample"},
        )
        assert ingest_resp.status_code == 200
        ibody = ingest_resp.json()
        assert ibody["embedding_dim"] == 384
        assert ibody["files_indexed"] == 2
        assert ibody["skip_reasons"]["sensitive_file"] == 1

        search_resp = client.post(
            "/api/v1/rag/search",
            json={"query": "Where is JWT authentication implemented?", "top_k": 2},
        )
        assert search_resp.status_code == 200
        assert search_resp.json()["results"][0]["file_path"] == "auth/jwt_auth.py"

        ask_resp = client.post(
            "/api/v1/rag/ask",
            json={"question": "Where is JWT authentication implemented?", "repo_id": "live-sample"},
        )
        assert ask_resp.status_code == 200
        abody = ask_resp.json()
        assert abody["grounded"] is True
        assert abody["sources"][0]["file_path"] == "auth/jwt_auth.py"
        assert "jwt_auth.py" in abody["answer"] or "verify_jwt_token" in abody["answer"]
