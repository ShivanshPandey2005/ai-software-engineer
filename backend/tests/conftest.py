"""Shared pytest fixtures and MockTransport client builder for backend tests."""

from __future__ import annotations

import os
from collections.abc import Callable, Coroutine
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.services.ollama_service import OllamaService

MockHandler = Callable[[httpx.Request], httpx.Response | Coroutine[Any, Any, httpx.Response]]


def pytest_configure(config: pytest.Config) -> None:
    """Register integration marker cleanly so pytest emits no unknown-mark warnings."""
    config.addinivalue_line(
        "markers",
        "integration: optional live tests calling the local Ollama server (requires RUN_OLLAMA_INTEGRATION=1 or -m integration)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip live Ollama integration tests unless explicitly enabled."""
    mark_expr = (config.getoption("-m") or "").strip()
    run_live = (
        os.environ.get("RUN_OLLAMA_INTEGRATION", "").strip() == "1"
        or ("integration" in mark_expr and "not integration" not in mark_expr)
    )
    if run_live:
        return
    skip_marker = pytest.mark.skip(
        reason="Optional live Ollama integration test; pass RUN_OLLAMA_INTEGRATION=1 or '-m integration' to run."
    )
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_marker)


def make_test_client(handler: MockHandler, **settings_overrides: Any) -> TestClient:
    """Build a FastAPI TestClient wired with an httpx.MockTransport Ollama client."""
    params: dict[str, Any] = {
        "ollama_base_url": "http://127.0.0.1:11434",
        "ollama_model": "qwen2.5-coder-1.5b-ft:latest",
        "ollama_timeout_seconds": 10.0,
        "ollama_health_timeout_seconds": 2.0,
    }
    params.update(settings_overrides)
    settings = Settings(**params)
    mock_http = httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        transport=httpx.MockTransport(handler),
        timeout=httpx.Timeout(settings.ollama_timeout_seconds),
    )
    service = OllamaService(settings=settings, client=mock_http)
    app = create_app(settings=settings, ollama_service=service)
    return TestClient(app)


def standard_ollama_chat_payload(
    content: str,
    *,
    model: str = "qwen2.5-coder-1.5b-ft:latest",
    prompt_eval_count: int = 42,
    eval_count: int = 64,
    eval_duration: int = 1_600_000_000,
) -> dict[str, Any]:
    """Build a realistic Ollama `/api/chat` JSON payload."""
    return {
        "model": model,
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": prompt_eval_count,
        "eval_count": eval_count,
        "eval_duration": eval_duration,
    }
