"""Validated Pydantic v2 request schemas for all AI coding endpoints."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ALLOWED_LANGUAGES: frozenset[str] = frozenset(
    {
        "python",
        "javascript",
        "typescript",
        "tsx",
        "jsx",
        "java",
        "cpp",
        "c",
        "go",
        "rust",
        "sql",
        "html",
        "css",
        "yaml",
        "json",
        "markdown",
        "bash",
        "toml",
        "text",
        "fastapi",
        "nodejs",
        "react",
        "generic",
    }
)

LANGUAGE_ALIASES: dict[str, str] = {
    "py": "python",
    "js": "javascript",
    "ts": "typescript",
    "c++": "cpp",
    "cxx": "cpp",
    "golang": "go",
    "node": "nodejs",
    "node.js": "nodejs",
    "sh": "bash",
    "shell": "bash",
    "zsh": "bash",
    "postgresql": "sql",
    "postgres": "sql",
    "sqlite": "sql",
    "yml": "yaml",
    "md": "markdown",
}

ALLOWED_TEST_FRAMEWORKS: frozenset[str] = frozenset(
    {
        "pytest",
        "unittest",
        "jest",
        "vitest",
        "mocha",
        "gtest",
        "catch2",
        "go_test",
        "junit",
        "generic",
    }
)

DetailLevel = Literal["low", "medium", "high"]
MAX_TEXT_CHARS = 16000
MAX_HISTORY_CHARS = 12000
_CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_MODEL_TAG_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")


def _validate_optional_model(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if not _MODEL_TAG_RE.fullmatch(cleaned):
        raise ValueError("Invalid Ollama model tag format.")
    return cleaned


class _OptionalModelMixin(BaseModel):
    """Shared optional Ollama model selector field."""

    model: str | None = Field(default=None, max_length=128)

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str | None) -> str | None:
        return _validate_optional_model(value)


def _validate_non_empty_text(value: str, field_name: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty or whitespace-only.")
    if len(cleaned) > max_chars:
        raise ValueError(f"{field_name} exceeds maximum allowed length of {max_chars} characters.")
    return cleaned


def _normalize_language(value: str) -> str:
    cleaned = value.strip().lower()
    canonical = LANGUAGE_ALIASES.get(cleaned, cleaned)
    if canonical not in ALLOWED_LANGUAGES:
        allowed = ", ".join(sorted(ALLOWED_LANGUAGES))
        raise ValueError(f"Unsupported language '{value}'. Supported values: {allowed}.")
    return canonical


class ChatHistoryMessage(BaseModel):
    """Single bounded turn in optional client-supplied conversation history."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        return _validate_non_empty_text(value, "history.content", max_chars=8000)


class ChatRequest(_OptionalModelMixin):
    """Request body for POST /api/v1/chat."""

    message: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    conversation_id: str | None = Field(default=None, max_length=64)
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=12)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        return _validate_non_empty_text(value, "message")

    @field_validator("conversation_id")
    @classmethod
    def _validate_conversation_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not _CONVERSATION_ID_RE.fullmatch(cleaned):
            raise ValueError("conversation_id may only contain alphanumeric characters, '-', '_', '.', and ':'.")
        return cleaned

    @field_validator("history")
    @classmethod
    def _validate_history_budget(cls, history: list[ChatHistoryMessage]) -> list[ChatHistoryMessage]:
        total_chars = sum(len(item.content) for item in history)
        if total_chars > MAX_HISTORY_CHARS:
            raise ValueError(
                f"Combined conversation history exceeds maximum allowed {MAX_HISTORY_CHARS} characters."
            )
        return history


class GenerateRequest(_OptionalModelMixin):
    """Request body for POST /api/v1/generate."""

    prompt: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    language: str = Field(default="python", min_length=1, max_length=32)
    requirements: list[str] = Field(default_factory=list, max_length=15)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)

    @field_validator("prompt")
    @classmethod
    def _validate_prompt(cls, value: str) -> str:
        return _validate_non_empty_text(value, "prompt")

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str) -> str:
        return _normalize_language(value)

    @field_validator("requirements")
    @classmethod
    def _validate_requirements(cls, items: list[str]) -> list[str]:
        cleaned_items: list[str] = []
        for idx, item in enumerate(items):
            cleaned_items.append(_validate_non_empty_text(item, f"requirements[{idx}]", max_chars=500))
        return cleaned_items


class DebugRequest(_OptionalModelMixin):
    """Request body for POST /api/v1/debug."""

    code: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    language: str = Field(default="python", min_length=1, max_length=32)
    error_message: str | None = Field(default=None, max_length=4000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)

    @field_validator("code")
    @classmethod
    def _validate_code(cls, value: str) -> str:
        return _validate_non_empty_text(value, "code")

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str) -> str:
        return _normalize_language(value)

    @field_validator("error_message")
    @classmethod
    def _validate_error_message(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class ExplainRequest(_OptionalModelMixin):
    """Request body for POST /api/v1/explain."""

    code: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    language: str = Field(default="python", min_length=1, max_length=32)
    detail_level: DetailLevel = "medium"
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)

    @field_validator("code")
    @classmethod
    def _validate_code(cls, value: str) -> str:
        return _validate_non_empty_text(value, "code")

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str) -> str:
        return _normalize_language(value)


class UnitTestsRequest(_OptionalModelMixin):
    """Request body for POST /api/v1/tests."""

    code: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    language: str = Field(default="python", min_length=1, max_length=32)
    framework: str = Field(default="pytest", min_length=1, max_length=32)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)

    @field_validator("code")
    @classmethod
    def _validate_code(cls, value: str) -> str:
        return _validate_non_empty_text(value, "code")

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str) -> str:
        return _normalize_language(value)

    @field_validator("framework")
    @classmethod
    def _validate_framework(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in ALLOWED_TEST_FRAMEWORKS:
            allowed = ", ".join(sorted(ALLOWED_TEST_FRAMEWORKS))
            raise ValueError(f"Unsupported test framework '{value}'. Supported values: {allowed}.")
        return cleaned


class RagIngestRequest(BaseModel):
    """Request body for POST /api/v1/rag/ingest."""

    repo_path: str = Field(..., min_length=1, max_length=1000)
    repo_id: str | None = Field(default=None, max_length=64)
    chunk_size: int | None = Field(default=None, ge=200, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)
    replace_existing: bool = True

    @field_validator("repo_path")
    @classmethod
    def _validate_repo_path(cls, value: str) -> str:
        return _validate_non_empty_text(value, "repo_path", max_chars=1000)

    @field_validator("repo_id")
    @classmethod
    def _validate_repo_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not _CONVERSATION_ID_RE.fullmatch(cleaned):
            raise ValueError("repo_id may only contain alphanumeric characters, '-', '_', '.', and ':'.")
        return cleaned

    @model_validator(mode="after")
    def _validate_chunk_params(self) -> RagIngestRequest:
        if (
            self.chunk_size is not None
            and self.chunk_overlap is not None
            and self.chunk_overlap >= self.chunk_size
        ):
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")
        return self


class RagSearchRequest(BaseModel):
    """Request body for POST /api/v1/rag/search."""

    query: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    top_k: int | None = Field(default=None, ge=1, le=20)
    repo_id: str | None = Field(default=None, max_length=64)
    language: str | None = Field(default=None, min_length=1, max_length=32)

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        return _validate_non_empty_text(value, "query")

    @field_validator("language")
    @classmethod
    def _validate_optional_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_language(value)


class RagAskRequest(_OptionalModelMixin):
    """Request body for POST /api/v1/rag/ask."""

    question: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    top_k: int | None = Field(default=None, ge=1, le=20)
    repo_id: str | None = Field(default=None, max_length=64)
    language: str | None = Field(default=None, min_length=1, max_length=32)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        return _validate_non_empty_text(value, "question")

    @field_validator("language")
    @classmethod
    def _validate_optional_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_language(value)
