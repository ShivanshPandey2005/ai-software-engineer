"""Unit tests for POST /api/v1/debug."""

from __future__ import annotations

import httpx

from backend.tests.conftest import make_test_client, standard_ollama_chat_payload


def test_debug_identifies_bug_and_extracts_sections() -> None:
    reply = (
        "### Identified Issue\n"
        "`add` performs subtraction instead of addition.\n\n"
        "### Explanation\n"
        "The `-` operator returns the difference between `a` and `b`.\n\n"
        "### Corrected Code\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n\n"
        "### Edge Cases\n"
        "- Negative integers\n"
        "- Floating-point precision"
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=standard_ollama_chat_payload(reply))

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/debug",
            json={
                "code": "def add(a, b): return a-b",
                "language": "python",
                "error_message": "Expected addition but subtraction is performed",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["bug_detected"] is True
    assert "subtraction" in body["identified_issue"]
    assert "return a + b" in body["corrected_code"]
    assert body["edge_cases"] == ["Negative integers", "Floating-point precision"]


def test_debug_handles_clean_code_without_fabricating_bug() -> None:
    reply = (
        "### Identified Issue\n"
        "No bug found in the submitted function.\n\n"
        "### Explanation\n"
        "The function correctly returns the sum of two numbers.\n\n"
        "### Corrected Code\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n\n"
        "### Edge Cases\n"
        "- Very large integers"
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=standard_ollama_chat_payload(reply))

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/debug",
            json={"code": "def add(a, b): return a + b", "language": "python"},
        )
    assert resp.status_code == 200
    assert resp.json()["bug_detected"] is False


def test_debug_prefers_corrected_code_section_over_explanation_snippet() -> None:
    reply = (
        "### Identified Issue\n"
        "Subtraction instead of addition.\n\n"
        "### Explanation\n"
        "Current code:\n"
        "```python\n"
        "def add(a, b): return a-b\n"
        "```\n\n"
        "### Corrected Code\n"
        "```python\n"
        "def add(a, b): return a + b\n"
        "```"
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=standard_ollama_chat_payload(reply))

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/debug",
            json={"code": "def add(a, b): return a-b", "language": "python"},
        )
    assert resp.status_code == 200
    assert resp.json()["corrected_code"] == "def add(a, b): return a + b"


def test_debug_validation_rejects_empty_code_and_bad_language() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Should not invoke Ollama")

    with make_test_client(handler) as client:
        r1 = client.post("/api/v1/debug", json={"code": "", "language": "python"})
        r2 = client.post("/api/v1/debug", json={"code": "x = 1", "language": "unknown_lang"})
    assert r1.status_code == 422
    assert r2.status_code == 422
