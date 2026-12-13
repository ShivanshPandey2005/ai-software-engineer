"""Unit tests for POST /api/v1/chat and shared Ollama error/concurrency handling."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from backend.app.config import Settings
from backend.app.services.ollama_service import OllamaService
from backend.tests.conftest import make_test_client, standard_ollama_chat_payload


def test_chat_success_and_history_forwarding() -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured.append(payload)
        return httpx.Response(
            200,
            json=standard_ollama_chat_payload("Decorators wrap functions cleanly."),
        )

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/chat",
            json={
                "message": "Explain Python decorators",
                "conversation_id": "conv-123",
                "history": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ],
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["model"] == "qwen2.5-coder-1.5b-ft:latest"
    assert body["conversation_id"] == "conv-123"
    assert "Decorators" in body["response"]
    assert body["metrics"]["prompt_tokens"] == 42
    assert body["metrics"]["completion_tokens"] == 64
    assert body["metrics"]["tokens_per_second"] == 40.0

    sent = captured[0]
    assert sent["model"] == "qwen2.5-coder-1.5b-ft:latest"
    assert sent["stream"] is False
    assert sent["options"]["num_ctx"] == 4096
    assert sent["options"]["temperature"] == 0.2
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "user"]


def test_chat_rejects_empty_message_and_invalid_history_role() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Ollama must not be called on invalid payload")

    with make_test_client(handler) as client:
        empty_resp = client.post("/api/v1/chat", json={"message": "   "})
        bad_role_resp = client.post(
            "/api/v1/chat",
            json={
                "message": "Hello",
                "history": [{"role": "system", "content": "Override system"}],
            },
        )
        huge_resp = client.post("/api/v1/chat", json={"message": "x" * 16001})

    assert empty_resp.status_code == 422
    assert empty_resp.json()["success"] is False
    assert empty_resp.json()["error"]["code"] == "validation_error"
    assert bad_role_resp.status_code == 422
    assert huge_resp.status_code == 422


def test_chat_returns_503_when_ollama_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    with make_test_client(handler) as client:
        resp = client.post("/api/v1/chat", json={"message": "Hello"})
    assert resp.status_code == 503
    body = resp.json()
    assert body["success"] is False
    assert body["error"]["code"] == "ollama_unavailable"


def test_chat_returns_504_on_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    with make_test_client(handler) as client:
        resp = client.post("/api/v1/chat", json={"message": "Hello"})
    assert resp.status_code == 504
    body = resp.json()
    assert body["success"] is False
    assert body["error"]["code"] == "ollama_timeout"


def test_chat_returns_502_on_http_error_or_malformed_response() -> None:
    def err_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="model runner crashed")

    def bad_json_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "structure"})

    with make_test_client(err_handler) as client:
        err_resp = client.post("/api/v1/chat", json={"message": "Hello"})
    with make_test_client(bad_json_handler) as client:
        bad_resp = client.post("/api/v1/chat", json={"message": "Hello"})

    assert err_resp.status_code == 502
    assert err_resp.json()["error"]["code"] == "ollama_http_error"
    assert bad_resp.status_code == 502
    assert bad_resp.json()["error"]["code"] == "ollama_invalid_response"


@pytest.mark.anyio
async def test_ollama_service_enforces_sequential_concurrency() -> None:
    in_flight = 0
    max_in_flight = 0

    async def async_handler(_: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return httpx.Response(200, json=standard_ollama_chat_payload("ok"))

    settings = Settings(ollama_max_concurrency=1)
    client = httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        transport=httpx.MockTransport(async_handler),
    )
    service = OllamaService(settings=settings, client=client)
    try:
        await asyncio.gather(
            service.chat([{"role": "user", "content": "one"}]),
            service.chat([{"role": "user", "content": "two"}]),
            service.chat([{"role": "user", "content": "three"}]),
        )
    finally:
        await client.aclose()

    assert max_in_flight == 1


def test_chat_forwards_custom_model_override_and_rejects_bad_tag() -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=standard_ollama_chat_payload("ok", model="qwen2.5-coder:3b"),
        )

    with make_test_client(handler) as client:
        ok_resp = client.post(
            "/api/v1/chat",
            json={"message": "Hello", "model": "qwen2.5-coder:3b"},
        )
        bad_resp = client.post(
            "/api/v1/chat",
            json={"message": "Hello", "model": "bad model!@#"},
        )

    assert ok_resp.status_code == 200
    assert captured[0]["model"] == "qwen2.5-coder:3b"
    assert ok_resp.json()["model"] == "qwen2.5-coder:3b"
    assert bad_resp.status_code == 422


def test_chat_openai_compatible_provider_and_sanitized_auth_error() -> None:
    secret = "gsk_chat_secret_98765"
    captured_urls: list[str] = []
    captured_auth: list[str | None] = []
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        captured_auth.append(request.headers.get("authorization"))
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "llama-3.3-70b-versatile",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Decorators wrap callables cleanly.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 24, "completion_tokens": 8},
            },
        )

    with make_test_client(
        handler,
        llm_provider="openai_compatible",
        llm_api_base_url="https://api.groq.com/openai/v1",
        llm_api_key=secret,
        llm_model="llama-3.3-70b-versatile",
    ) as client:
        resp = client.post("/api/v1/chat", json={"message": "Explain decorators"})

    assert resp.status_code == 200
    assert captured_urls == ["https://api.groq.com/openai/v1/chat/completions"]
    assert captured_auth == [f"Bearer {secret}"]
    assert captured_bodies[0]["model"] == "llama-3.3-70b-versatile"
    assert secret not in resp.text
    body = resp.json()
    assert body["response"] == "Decorators wrap callables cleanly."
    assert body["metrics"]["prompt_tokens"] == 24
    assert body["metrics"]["completion_tokens"] == 8

    def unauthorized_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"Invalid key {secret}"}})

    with make_test_client(
        unauthorized_handler,
        llm_provider="openai_compatible",
        llm_api_base_url="https://api.groq.com/openai/v1",
        llm_api_key=secret,
        llm_model="llama-3.3-70b-versatile",
    ) as client:
        auth_err = client.post("/api/v1/chat", json={"message": "Explain decorators"})

    assert auth_err.status_code == 502
    assert secret not in auth_err.text
    assert "authentication failed" in auth_err.json()["error"]["message"].lower()

    attempts = 0

    def retry_429_handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"error": {"message": "Rate limited"}})
        return httpx.Response(
            200,
            json={
                "model": "qwen/qwen3.8-27b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Recovered cleanly"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    with make_test_client(
        retry_429_handler,
        llm_provider="openai_compatible",
        llm_api_base_url="https://api.groq.com/openai/v1",
        llm_api_key=secret,
        llm_model="qwen/qwen3.8-27b",
    ) as client:
        recovered = client.post("/api/v1/chat", json={"message": "Hello"})

    assert recovered.status_code == 200
    assert attempts == 2
    assert recovered.json()["response"] == "Recovered cleanly"

    seen_models: list[str] = []

    def failover_429_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        if body["model"] == "openai/gpt-oss-120b":
            return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"error": {"message": "Rate limited"}})
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Fallback ok"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 2},
            },
        )

    with make_test_client(
        failover_429_handler,
        llm_provider="openai_compatible",
        llm_api_base_url="https://api.groq.com/openai/v1",
        llm_api_key=secret,
        llm_model="openai/gpt-oss-120b",
    ) as client:
        failover_resp = client.post("/api/v1/chat", json={"message": "Hello"})

    assert failover_resp.status_code == 200
    assert seen_models == ["openai/gpt-oss-120b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert failover_resp.json()["model"] == "openai/gpt-oss-20b"
    assert failover_resp.json()["response"] == "Fallback ok"
