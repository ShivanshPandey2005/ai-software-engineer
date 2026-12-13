"""Structured Pydantic v2 response schemas and error envelopes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class InferenceMetrics(BaseModel):
    """Observed latency and token counts for an Ollama inference call."""

    latency_ms: float = Field(..., ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    tokens_per_second: float | None = Field(default=None, ge=0.0)


class HealthResponse(BaseModel):
    """Health and LLM model availability payload for GET /health."""

    status: Literal["ok", "degraded"]
    api_status: Literal["ok"] = "ok"
    provider: Literal["ollama", "openai_compatible"] = "ollama"
    ollama_reachable: bool
    configured_model: str
    model_available: bool
    installed_models: list[str] = Field(default_factory=list)
    ollama_base_url: str
    detail: str | None = None


class ChatResponse(BaseModel):
    """Response payload for POST /api/v1/chat."""

    success: bool = True
    response: str
    model: str
    conversation_id: str
    metrics: InferenceMetrics


class GenerateResponse(BaseModel):
    """Response payload for POST /api/v1/generate."""

    success: bool = True
    model: str
    language: str
    code: str | None = None
    verified: bool | None = None
    verification_checker: str | None = None
    verification_warnings: list[str] = Field(default_factory=list)
    response: str
    metrics: InferenceMetrics


class DebugResponse(BaseModel):
    """Response payload for POST /api/v1/debug."""

    success: bool = True
    model: str
    language: str
    bug_detected: bool | None = None
    identified_issue: str
    explanation: str
    corrected_code: str | None = None
    edge_cases: list[str] = Field(default_factory=list)
    response: str
    metrics: InferenceMetrics


class ExplainResponse(BaseModel):
    """Response payload for POST /api/v1/explain."""

    success: bool = True
    model: str
    language: str
    detail_level: str
    explanation: str
    complexity: str | None = None
    response: str
    metrics: InferenceMetrics


class TestsResponse(BaseModel):
    """Response payload for POST /api/v1/tests."""

    success: bool = True
    model: str
    language: str
    framework: str
    test_code: str | None = None
    covered_cases: list[str] = Field(default_factory=list)
    response: str
    metrics: InferenceMetrics


class ErrorDetail(BaseModel):
    """Machine-readable error detail object."""

    code: str
    message: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    """Consistent error envelope returned across all HTTP exceptions."""

    success: bool = False
    error: ErrorDetail


class RagSourceCitation(BaseModel):
    """Retrieved code snippet and exact repository file/line citation."""

    score: float
    repo_id: str
    file_path: str
    language: str
    symbol: str | None = None
    chunk_strategy: str
    start_line: int = Field(..., ge=1)
    end_line: int = Field(..., ge=1)
    content: str


class RagIngestResponse(BaseModel):
    """Response payload for POST /api/v1/rag/ingest."""

    success: bool = True
    repo_id: str
    repo_path: str
    collection_name: str
    embedding_model: str
    embedding_dim: int
    files_scanned: int = Field(..., ge=0)
    files_indexed: int = Field(..., ge=0)
    files_skipped: int = Field(..., ge=0)
    skip_reasons: dict[str, int] = Field(default_factory=dict)
    chunks_created: int = Field(..., ge=0)
    duplicate_chunks_skipped: int = Field(..., ge=0)
    duration_ms: float = Field(..., ge=0.0)


class RagSearchResponse(BaseModel):
    """Response payload for POST /api/v1/rag/search."""

    success: bool = True
    query: str
    collection_name: str
    embedding_model: str
    embedding_dim: int
    total_results: int = Field(..., ge=0)
    results: list[RagSourceCitation] = Field(default_factory=list)
    latency_ms: float = Field(..., ge=0.0)


class RagAskResponse(BaseModel):
    """Response payload for POST /api/v1/rag/ask."""

    success: bool = True
    question: str
    answer: str
    grounded: bool
    model: str | None = None
    sources: list[RagSourceCitation] = Field(default_factory=list)
    retrieval_latency_ms: float = Field(..., ge=0.0)
    metrics: InferenceMetrics | None = None


class RagStatusResponse(BaseModel):
    """Response payload for GET /api/v1/rag/status."""

    success: bool = True
    qdrant_mode: str
    storage_location: str
    collection_name: str
    collection_exists: bool
    embedding_model: str
    vector_dimension: int | None = None
    points_count: int = Field(..., ge=0)
    indexed_repos: list[str] = Field(default_factory=list)


class RagDeleteResponse(BaseModel):
    """Response payload for DELETE /api/v1/rag/repos/{repo_id}."""

    success: bool = True
    repo_id: str
    collection_name: str


class RagIngestJobResponse(BaseModel):
    """Background ingestion job state and final result for long-running indexing."""

    success: bool = True
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    repo_id: str
    repo_path: str
    files_scanned: int = Field(default=0, ge=0)
    total_chunks: int = Field(default=0, ge=0)
    chunks_processed: int = Field(default=0, ge=0)
    result: RagIngestResponse | None = None
    error: str | None = None
