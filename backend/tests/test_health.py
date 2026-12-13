"""Unit tests for GET /health and OpenAPI /docs routes."""

from __future__ import annotations

import httpx

from backend.tests.conftest import make_test_client


def test_health_ok_when_ollama_and_model_available() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5-coder-1.5b-ft:latest"}, {"name": "qwen2.5-coder:3b"}]},
        )

    with make_test_client(handler) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["api_status"] == "ok"
    assert body["ollama_reachable"] is True
    assert body["configured_model"] == "qwen2.5-coder-1.5b-ft:latest"
    assert body["model_available"] is True
    assert body["installed_models"] == ["qwen2.5-coder-1.5b-ft:latest", "qwen2.5-coder:3b"]


def test_health_normalizes_tagless_model_name() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5-coder-1.5b-ft:latest"}]},
        )

    with make_test_client(handler, ollama_model="qwen2.5-coder-1.5b-ft") as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["model_available"] is True


def test_health_degraded_when_model_missing() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"models": [{"name": "some-other-model:latest"}]},
        )

    with make_test_client(handler) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["ollama_reachable"] is True
    assert body["model_available"] is False


def test_health_degraded_when_ollama_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    with make_test_client(handler) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["api_status"] == "ok"
    assert body["ollama_reachable"] is False
    assert body["model_available"] is False


def test_health_degraded_when_ollama_returns_malformed_json() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="{not-json")

    with make_test_client(handler) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["model_available"] is False


def test_openapi_docs_accessible() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": []})

    with make_test_client(handler) as client:
        docs_resp = client.get("/docs")
        schema_resp = client.get("/openapi.json")
    assert docs_resp.status_code == 200
    assert schema_resp.status_code == 200
    paths = schema_resp.json()["paths"]
    for expected in (
        "/health",
        "/api/v1/chat",
        "/api/v1/generate",
        "/api/v1/debug",
        "/api/v1/explain",
        "/api/v1/tests",
    ):
        assert expected in paths


def test_health_openai_compatible_mode_reports_models_and_hides_secret() -> None:
    captured_auth: list[str | None] = []
    captured_urls: list[str] = []
    secret = "gsk_super_secret_value_12345"

    def handler(request: httpx.Request) -> httpx.Response:
        captured_auth.append(request.headers.get("authorization"))
        captured_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "llama-3.3-70b-versatile"},
                    {"id": "whisper-large-v3"},
                    {"id": "canopylabs/orpheus-v1-english"},
                    {"id": "openai/gpt-oss-safeguard-20b"},
                    {"id": "qwen/qwen3-32b"},
                ]
            },
        )

    with make_test_client(
        handler,
        llm_provider="auto",
        llm_api_base_url="https://api.groq.com/openai/v1",
        llm_api_key=secret,
        llm_model="llama-3.3-70b-versatile",
    ) as client:
        resp = client.get("/health")

    assert resp.status_code == 200
    assert captured_urls == ["https://api.groq.com/openai/v1/models"]
    assert captured_auth == [f"Bearer {secret}"]
    assert secret not in resp.text

    body = resp.json()
    assert body["status"] == "ok"
    assert body["provider"] == "openai_compatible"
    assert body["ollama_reachable"] is True
    assert body["model_available"] is True
    assert body["configured_model"] == "llama-3.3-70b-versatile"
    assert body["ollama_base_url"] == "https://api.groq.com/openai/v1"
    assert "whisper-large-v3" not in body["installed_models"]
    assert body["installed_models"] == ["llama-3.3-70b-versatile", "qwen/qwen3-32b"]


def test_cors_allows_delete_method_for_vercel_origin() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": []})

    with make_test_client(handler) as client:
        resp = client.options(
            "/api/v1/rag/repos/demo-repo",
            headers={
                "Origin": "https://ai-software-engineer-nu.vercel.app",
                "Access-Control-Request-Method": "DELETE",
            },
        )

    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "https://ai-software-engineer-nu.vercel.app"
    assert "DELETE" in resp.headers.get("access-control-allow-methods", "")
