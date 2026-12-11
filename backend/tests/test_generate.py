"""Unit tests for POST /api/v1/generate."""

from __future__ import annotations

import json

import httpx

from backend.tests.conftest import make_test_client, standard_ollama_chat_payload


def test_generate_success_extracts_code_and_normalizes_language() -> None:
    captured: list[dict] = []
    model_reply = (
        "```python\n"
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    return -1\n"
        "```\n"
        "Runs in O(log n) time."
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=standard_ollama_chat_payload(model_reply))

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/generate",
            json={
                "prompt": "Create a Python binary search function",
                "language": "py",
                "requirements": ["Include type hints", "Add docstring"],
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["language"] == "python"
    assert body["code"].startswith("def binary_search")
    assert "Include type hints" in captured[0]["messages"][1]["content"]


def test_generate_allows_explicit_generic_language() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=standard_ollama_chat_payload("```text\npseudo()\n```"))

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/generate",
            json={"prompt": "Outline an algorithm", "language": "generic"},
        )
    assert resp.status_code == 200
    assert resp.json()["language"] == "generic"


def test_generate_rejects_empty_prompt_and_invalid_language() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Should not invoke Ollama on validation errors")

    with make_test_client(handler) as client:
        empty_resp = client.post(
            "/api/v1/generate",
            json={"prompt": "   ", "language": "python"},
        )
        bad_lang_resp = client.post(
            "/api/v1/generate",
            json={"prompt": "Sort numbers", "language": "brainfuck"},
        )
        empty_req_resp = client.post(
            "/api/v1/generate",
            json={"prompt": "Sort numbers", "language": "python", "requirements": [""]},
        )

    assert empty_resp.status_code == 422
    assert bad_lang_resp.status_code == 422
    assert empty_req_resp.status_code == 422


def test_generate_auto_repairs_static_error_and_marks_verified() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            reply = "```python\ndef roll_die() -> int:\n    return random.randint(1, 6)\n```"
        else:
            payload = json.loads(request.content.decode("utf-8"))
            assert "F821" in payload["messages"][-1]["content"] or "random" in payload["messages"][-1]["content"]
            reply = "```python\nimport random\n\ndef roll_die() -> int:\n    return random.randint(1, 6)\n```"
        return httpx.Response(200, json=standard_ollama_chat_payload(reply))

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/generate",
            json={"prompt": "Write roll_die", "language": "python"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert calls == 2
    assert body["verified"] is True
    assert "import random" in body["code"]
    assert body["verification_warnings"] == []


def test_generate_reports_warnings_when_repair_still_fails() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=standard_ollama_chat_payload("```python\ndef broken(:\n    pass\n```"),
        )

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/generate",
            json={"prompt": "Write broken code", "language": "python"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified"] is False
    assert len(body["verification_warnings"]) >= 1


def test_generate_prefers_target_language_code_block() -> None:
    reply = (
        "First install dependencies:\n"
        "```bash\npip install pytest\n```\n\n"
        "Implementation:\n"
        "```python\ndef greet() -> str:\n    return 'hi'\n```"
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=standard_ollama_chat_payload(reply))

    with make_test_client(handler) as client:
        resp = client.post(
            "/api/v1/generate",
            json={"prompt": "Write greet function", "language": "python"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["code"].startswith("def greet()")
    assert body["verified"] is True
