"""Unit tests for POST /api/v1/tests."""

from __future__ import annotations

import httpx

from backend.tests.conftest import make_test_client, standard_ollama_chat_payload


def test_generate_unit_tests_success() -> None:
    reply = (
        "### Test Code\n"
        "```python\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n"
        "    assert add(0, -1) == -1\n"
        "```\n\n"
        "### Covered Cases\n"
        "- Normal positive integers\n"
        "- Zero and negative boundary inputs"
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=standard_ollama_chat_payload(reply))

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/tests",
            json={
                "code": "def add(a, b): return a+b",
                "language": "python",
                "framework": "pytest",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["framework"] == "pytest"
    assert "def test_add" in body["test_code"]
    assert len(body["covered_cases"]) == 2


def test_generate_unit_tests_rejects_invalid_framework_and_ollama_down() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    with make_test_client(handler) as client:
        bad_fw = client.post(
            "/api/v1/tests",
            json={"code": "def f(): pass", "language": "python", "framework": "invalid_fw"},
        )
        down_resp = client.post(
            "/api/v1/tests",
            json={"code": "def f(): pass", "language": "python", "framework": "pytest"},
        )

    assert bad_fw.status_code == 422
    assert down_resp.status_code == 503
