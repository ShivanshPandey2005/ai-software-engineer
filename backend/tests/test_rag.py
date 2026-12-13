"""Comprehensive unit tests for Phase 6 Repository-Aware RAG pipeline."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.core.exceptions import AppError
from backend.app.main import create_app
from backend.app.rag.chunker import chunk_source_file
from backend.app.rag.embeddings import FastEmbedService
from backend.app.rag.ingestion import IngestedFile, discover_and_read_repository
from backend.app.rag.vector_store import QdrantCodeStore
from backend.app.services.ollama_service import OllamaService
from backend.app.services.rag_service import RagService
from backend.tests.conftest import standard_ollama_chat_payload


class DeterministicKeywordEmbedder:
    """Fast deterministic 16-dim embedder for isolated RAG unit tests (no ONNX load)."""

    model_name = "test-deterministic-embedder"
    batch_size = 16
    _keywords = (
        "jwt",
        "token",
        "auth",
        "verify",
        "database",
        "sqlite",
        "fastapi",
        "react",
        "sql",
        "rust",
        "golang",
        "cpp",
        "decorator",
        "binary",
        "health",
        "chunk",
    )

    def verify_dimension(self) -> int:
        return len(self._keywords)

    def _encode_one(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [float(lowered.count(kw)) for kw in self._keywords]
        # deterministic small baseline from sha256 so non-keyword queries keep non-zero norm
        digest = hashlib.sha256(lowered.encode("utf-8")).digest()
        for i in range(len(vec)):
            vec[i] += (digest[i] / 255.0) * 0.01
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if any(not t.strip() for t in texts):
            raise AppError(status_code=422, code="empty_embedding_input", message="Empty input")
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


def _make_rag_test_client(
    tmp_path: Path,
    handler,
    *,
    embedder=None,
) -> TestClient:
    storage_dir = tmp_path / "qdrant"
    settings = Settings(
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="qwen2.5-coder-1.5b-ft:latest",
        qdrant_mode="local",
        qdrant_storage_path=str(storage_dir),
        qdrant_collection_repo="test_code_repositories",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
    )
    mock_http = httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        transport=httpx.MockTransport(handler),
        timeout=httpx.Timeout(10.0),
    )
    ollama_svc = OllamaService(settings=settings, client=mock_http)
    store = QdrantCodeStore(
        collection_name=settings.qdrant_collection_repo,
        mode="local",
        storage_path=storage_dir,
    )
    rag_svc = RagService(
        settings=settings,
        embedder=embedder or DeterministicKeywordEmbedder(),
        store=store,
        ollama_service=ollama_svc,
    )
    app = create_app(settings=settings, ollama_service=ollama_svc, rag_service=rag_svc)
    return TestClient(app)


def test_repository_ingestion_blocks_secrets_binary_ignored_and_exec(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "config.py").write_text("SECRET = 1\n", encoding="utf-8")
    (repo / "node_modules").mkdir()
    (repo / "node_modules" / "pkg.js").write_text("export const x = 1;\n", encoding="utf-8")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "mod.pyc").write_bytes(b"\x00\x01\x02")
    (repo / "ignored_dir").mkdir()
    (repo / "ignored_dir" / "skip.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".gitignore").write_text("ignored_dir/\n*.log\n", encoding="utf-8")

    # Secrets and env files that must NEVER be ingested
    (repo / ".env").write_text("JWT_SECRET=supersecret\n", encoding="utf-8")
    (repo / ".env.production").write_text("API_KEY=12345\n", encoding="utf-8")
    (repo / "id_rsa").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nabc\n", encoding="utf-8")
    (repo / "tls_cert.txt").write_text("-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n", encoding="utf-8")
    (repo / "credentials.json").write_text('{"api_key": "secret"}\n', encoding="utf-8")
    (repo / "binary.dat").write_bytes(b"\x00\xff\xfe\x01bin")
    (repo / "bad_utf8.py").write_bytes(b"def f():\n    return '\xff\xfe'\n")
    (repo / "big.py").write_text("x = 1\n" * 500, encoding="utf-8")

    # Valid code that raises if ever executed/imported
    (repo / "auth").mkdir()
    (repo / "auth" / "jwt_handler.py").write_text(
        "import os\nraise RuntimeError('MUST NOT EXECUTE')\n\n"
        "def verify_jwt(token: str) -> dict:\n    return {'sub': token}\n",
        encoding="utf-8",
    )
    (repo / "web").mkdir()
    (repo / "web" / "Button.tsx").write_text(
        "export const Button = () => <button>Save</button>;\n", encoding="utf-8"
    )

    result = discover_and_read_repository(repo, max_file_bytes=200)
    paths = {f.file_path for f in result.files}
    assert paths == {"auth/jwt_handler.py", "web/Button.tsx"}
    assert result.skip_reasons["sensitive_file"] >= 4
    assert result.skip_reasons["secret_material"] == 1
    assert result.skip_reasons["utf8_decode_error"] == 1
    assert result.skip_reasons["file_too_large"] == 1


def test_language_aware_chunking_preserves_lines_symbols_and_honest_strategy() -> None:
    py_file = IngestedFile(
        file_path="auth/service.py",
        language="python",
        size_bytes=200,
        content=(
            "import hmac\n\n"
            "class TokenManager:\n"
            "    def verify_jwt(self, token: str) -> bool:\n"
            "        return bool(token)\n\n"
            "def helper(x: int) -> int:\n"
            "    return x + 1\n"
        ),
    )
    py_chunks = chunk_source_file(py_file, chunk_size=140, chunk_overlap=20)
    assert all(c.chunk_strategy == "python_ast" for c in py_chunks)
    symbols = {c.symbol for c in py_chunks}
    assert {"<module>", "TokenManager", "helper"}.issubset(symbols)
    helper_chunk = next(c for c in py_chunks if c.symbol == "helper")
    assert (helper_chunk.start_line, helper_chunk.end_line) == (7, 8)

    # Large class exceeding chunk_size splits along method AST boundaries with qualified symbols
    big_py = IngestedFile(
        file_path="auth/large.py",
        language="python",
        size_bytes=300,
        content=(
            "class LargeManager:\n"
            "    \"\"\"Long docstring describing token verification service.\"\"\"\n"
            "    def verify_jwt(self, token: str) -> bool:\n"
            "        return len(token) > 10\n"
            "    def issue_jwt(self, user_id: str) -> str:\n"
            "        return f'tok:{user_id}'\n"
        ),
    )
    big_chunks = chunk_source_file(big_py, chunk_size=100, chunk_overlap=15)
    assert "LargeManager.verify_jwt" in {c.symbol for c in big_chunks}
    assert "LargeManager.issue_jwt" in {c.symbol for c in big_chunks}

    multi_lang_samples = [
        ("app.js", "javascript", "function handleAuth() {\n  return true;\n}\n"),
        ("types.ts", "typescript", "export interface User {\n  id: string;\n}\n"),
        ("App.tsx", "tsx", "export const App = () => <main />;\n"),
        ("Card.jsx", "jsx", "export function Card() { return <div />; }\n"),
        ("Main.java", "java", "public class Main {\n  public static void main() {}\n}\n"),
        ("vec.cpp", "cpp", "class VectorMath {\npublic:\n  int dot();\n};\n"),
        ("lib.c", "c", "struct Node {\n  int val;\n};\n"),
        ("srv.go", "go", "func StartServer() error {\n  return nil\n}\n"),
        ("lib.rs", "rust", "pub fn hash_token(s: &str) -> bool {\n  !s.is_empty()\n}\n"),
        ("schema.sql", "sql", "CREATE TABLE users (\n  id INT PRIMARY KEY\n);\n"),
        ("index.html", "html", "<main>\n  <h1>Docs</h1>\n</main>\n"),
        ("style.css", "css", ".btn {\n  color: red;\n}\n"),
        ("pkg.json", "json", '{\n  "name": "app"\n}\n'),
        ("README.md", "markdown", "# Overview\n\nLocal assistant.\n"),
        ("cfg.yaml", "yaml", "model:\n  name: qwen\n"),
    ]
    for path, lang, body in multi_lang_samples:
        chunks = chunk_source_file(IngestedFile(path, lang, body, len(body)))
        assert len(chunks) >= 1
        assert chunks[0].chunk_strategy == "regex_boundary"
        assert chunks[0].start_line == 1

    fallback = chunk_source_file(IngestedFile("notes.txt", "text", "line 1\nline 2\nline 3", 20))
    assert fallback[0].chunk_strategy == "line_window"


def test_fastembed_service_runtime_dim_and_error_handling() -> None:
    class FakeVector:
        def __init__(self, vals: list[float]) -> None:
            self._vals = vals

        def tolist(self) -> list[float]:
            return self._vals

    class FakeTextEmbedding:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def embed(self, texts: list[str], batch_size: int = 16):
            assert batch_size == 8
            return [FakeVector([0.1] * 256) for _ in texts]

    fake_module = SimpleNamespace(TextEmbedding=FakeTextEmbedding)
    with patch.dict(sys.modules, {"fastembed": fake_module}):
        svc = FastEmbedService(model_name="sentence-transformers/all-MiniLM-L6-v2", batch_size=8)
        assert svc.verify_dimension() == 256
        vecs = svc.embed_texts(["hello world"])
        assert len(vecs) == 1 and len(vecs[0]) == 256
        assert svc.embed_texts([]) == []

        with pytest.raises(AppError) as empty_exc:
            svc.embed_texts(["   "])
        assert empty_exc.value.status_code == 422

    captured_threads: list[int | None] = []

    class ThreadAwareTextEmbedding:
        def __init__(self, model_name: str, threads: int | None = None) -> None:
            captured_threads.append(threads)
            self.model_name = model_name

        def embed(self, texts: list[str], batch_size: int = 16):
            return [FakeVector([0.2] * 128) for _ in texts]

    with patch.dict(sys.modules, {"fastembed": SimpleNamespace(TextEmbedding=ThreadAwareTextEmbedding)}):
        threaded_svc = FastEmbedService(model_name="sentence-transformers/all-MiniLM-L6-v2", threads=1)
        assert threaded_svc.verify_dimension() == 128
        assert captured_threads == [1]


def test_qdrant_embedded_persistence_and_dimension_mismatch(tmp_path: Path) -> None:
    store_path = tmp_path / "persistent_qdrant"
    chunks = chunk_source_file(
        IngestedFile("auth/jwt.py", "python", "def verify_jwt():\n    return True\n", 36)
    )
    store1 = QdrantCodeStore(collection_name="code_repositories", mode="local", storage_path=store_path)
    store1.upsert_chunks(repo_id="myrepo", chunks=chunks, embeddings=[[1.0, 0.0, 0.0]], vector_dim=3)
    store1.close()

    # Re-open from same path to confirm true embedded disk persistence
    store2 = QdrantCodeStore(collection_name="code_repositories", mode="local", storage_path=store_path)
    try:
        status = store2.get_status()
        assert status.collection_exists is True
        assert status.vector_dimension == 3
        assert status.points_count == 1
        assert status.indexed_repos == ["myrepo"]

        hits = store2.search(query_vector=[1.0, 0.0, 0.0], top_k=5, repo_id="myrepo")
        assert len(hits) == 1 and hits[0].file_path == "auth/jwt.py"

        with pytest.raises(AppError) as mismatch:
            store2.ensure_collection(384)
        assert mismatch.value.status_code == 409
    finally:
        store2.close()


def test_rag_api_ingest_search_ask_and_error_paths(tmp_path: Path) -> None:
    repo = tmp_path / "demo_repo"
    (repo / "auth").mkdir(parents=True)
    (repo / "auth" / "jwt.py").write_text(
        "def verify_jwt_token(token: str) -> dict:\n"
        "    \"\"\"Verify JWT signature and return claims.\"\"\"\n"
        "    return {'valid': bool(token)}\n\n"
        "def verify_jwt_duplicate_target():\n"
        "    return 1\n",
        encoding="utf-8",
    )
    (repo / "dup_a.py").write_text("SHARED = 'identical block for dedupe test'\n", encoding="utf-8")
    (repo / "dup_b.py").write_text("SHARED = 'identical block for dedupe test'\n", encoding="utf-8")
    (repo / "db").mkdir()
    (repo / "db" / "sqlite_store.py").write_text(
        "def open_sqlite_connection(path: str):\n    return path\n",
        encoding="utf-8",
    )
    (repo / ".env").write_text("JWT_SECRET=do_not_index\n", encoding="utf-8")

    captured_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            captured_prompts.append(body["messages"][-1]["content"])
            return httpx.Response(
                200,
                json=standard_ollama_chat_payload(
                    "JWT authentication is implemented in `auth/jwt.py:1-3` via `verify_jwt_token`."
                ),
            )
        return httpx.Response(404)

    with _make_rag_test_client(tmp_path, handler) as client:
        ingest_resp = client.post(
            "/api/v1/rag/ingest",
            json={"repo_path": str(repo), "repo_id": "demo-repo"},
        )
        assert ingest_resp.status_code == 200
        ibody = ingest_resp.json()
        assert ibody["success"] is True
        assert ibody["embedding_dim"] == 16
        assert ibody["files_indexed"] == 4
        assert ibody["duplicate_chunks_skipped"] == 1
        assert ibody["skip_reasons"]["sensitive_file"] == 1

        status_resp = client.get("/api/v1/rag/status")
        assert status_resp.status_code == 200
        assert "demo-repo" in status_resp.json()["indexed_repos"]

        search_resp = client.post(
            "/api/v1/rag/search",
            json={"query": "Where is JWT authentication token verification implemented?", "top_k": 3},
        )
        assert search_resp.status_code == 200
        sbody = search_resp.json()
        assert sbody["total_results"] >= 1
        assert sbody["results"][0]["file_path"] == "auth/jwt.py"
        assert sbody["results"][0]["start_line"] == 1

        ask_resp = client.post(
            "/api/v1/rag/ask",
            json={"question": "Where is JWT authentication implemented?", "repo_id": "demo-repo"},
        )
        assert ask_resp.status_code == 200
        abody = ask_resp.json()
        assert abody["grounded"] is True
        assert "auth/jwt.py:1-3" in abody["answer"]
        assert abody["sources"][0]["file_path"] == "auth/jwt.py"
        assert "auth/jwt.py:1-3" in captured_prompts[0]

        # Empty search for non-existent repo returns grounded=False without calling Ollama
        empty_ask = client.post(
            "/api/v1/rag/ask",
            json={"question": "Where is auth?", "repo_id": "missing-repo"},
        )
        assert empty_ask.status_code == 200
        assert empty_ask.json()["grounded"] is False
        assert empty_ask.json()["sources"] == []

        bad_path = client.post("/api/v1/rag/ingest", json={"repo_path": str(tmp_path / "nope")})
        assert bad_path.status_code == 400
        bad_query = client.post("/api/v1/rag/search", json={"query": "   "})
        assert bad_query.status_code == 422

        del_resp = client.delete("/api/v1/rag/repos/demo-repo")
        assert del_resp.status_code == 200
        assert client.get("/api/v1/rag/status").json()["points_count"] == 0


def test_ingestion_skips_lockfiles_and_generated_bundles(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def greet() -> str:\n    return 'hi'\n", encoding="utf-8")
    (repo / "package-lock.json").write_text('{"name": "demo", "lockfileVersion": 3}\n', encoding="utf-8")
    (repo / "yarn.lock").write_text("# yarn lockfile v1\n", encoding="utf-8")
    (repo / "bundle.min.js").write_text("console.log(1);", encoding="utf-8")

    result = discover_and_read_repository(repo)
    assert [f.file_path for f in result.files] == ["app.py"]
    assert result.skip_reasons.get("ignored_generated_or_lockfile") == 3


def test_async_ingest_job_lifecycle_completes_and_validates_errors(tmp_path: Path) -> None:
    import time

    repo = tmp_path / "async_repo"
    repo.mkdir()
    (repo / "auth.py").write_text("def verify_jwt(token: str) -> bool:\n    return bool(token)\n", encoding="utf-8")

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": []})

    with _make_rag_test_client(tmp_path, handler) as client:
        bad_start = client.post("/api/v1/rag/ingest/jobs", json={"repo_path": str(tmp_path / "missing")})
        assert bad_start.status_code == 400

        missing_job = client.get("/api/v1/rag/ingest/jobs/nonexistent")
        assert missing_job.status_code == 404

        start_resp = client.post(
            "/api/v1/rag/ingest/jobs",
            json={"repo_path": str(repo), "repo_id": "async-repo"},
        )
        assert start_resp.status_code == 202
        job = start_resp.json()
        assert job["repo_id"] == "async-repo"

        final_job = job
        for _ in range(30):
            poll_resp = client.get(f"/api/v1/rag/ingest/jobs/{job['job_id']}")
            assert poll_resp.status_code == 200
            final_job = poll_resp.json()
            if final_job["status"] in ("completed", "failed"):
                break
            time.sleep(0.02)

        assert final_job["status"] == "completed"
        assert final_job["result"]["repo_id"] == "async-repo"
        assert final_job["result"]["chunks_created"] >= 1
