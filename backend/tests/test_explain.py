"""Unit tests for POST /api/v1/explain."""

from __future__ import annotations

import httpx

from backend.tests.conftest import make_test_client, standard_ollama_chat_payload


def test_explain_success_extracts_explanation_and_complexity() -> None:
    reply = (
        "### Explanation\n"
        "Computes and returns the square of `n`.\n\n"
        "### Complexity\n"
        "Time: O(1), Space: O(1)."
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=standard_ollama_chat_payload(reply))

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/explain",
            json={
                "code": "def square(n): return n*n",
                "language": "python",
                "detail_level": "medium",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["detail_level"] == "medium"
    assert "square" in body["explanation"]
    assert "O(1)" in body["complexity"]


def test_explain_rejects_invalid_detail_level_and_empty_code() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Should not invoke Ollama")

    with make_test_client(handler) as client:
        bad_detail = client.post(
            "/api/v1/explain",
            json={"code": "x = 1", "language": "python", "detail_level": "extreme"},
        )
        empty_code = client.post(
            "/api/v1/explain",
            json={"code": "   ", "language": "python"},
        )
    assert bad_detail.status_code == 422
    assert empty_code.status_code == 422
