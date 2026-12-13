"""Repository-Aware RAG API endpoints (ingest, semantic search, grounded ask, status)."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.dependencies import RagServiceDep
from backend.app.schemas.requests import (
    RagAskRequest,
    RagIngestRequest,
    RagSearchRequest,
)
from backend.app.schemas.responses import (
    ErrorResponse,
    RagAskResponse,
    RagDeleteResponse,
    RagIngestJobResponse,
    RagIngestResponse,
    RagSearchResponse,
    RagStatusResponse,
)

router = APIRouter(prefix="/rag", tags=["Repository RAG"])


@router.get(
    "/status",
    response_model=RagStatusResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Inspect Qdrant vector store status and indexed repositories",
)
async def rag_status_endpoint(rag_service: RagServiceDep) -> RagStatusResponse:
    """Return embedded Qdrant storage state, vector dimension, and indexed repositories."""
    return await rag_service.get_status()


@router.post(
    "/ingest",
    response_model=RagIngestResponse,
    responses={400: {"model": ErrorResponse}, 409: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Ingest, chunk, embed locally, and store a repository in Qdrant",
)
async def rag_ingest_endpoint(
    payload: RagIngestRequest,
    rag_service: RagServiceDep,
) -> RagIngestResponse:
    """Index source files from a local repository into persistent embedded Qdrant."""
    return await rag_service.ingest_repository(payload)


@router.post(
    "/ingest/jobs",
    status_code=202,
    response_model=RagIngestJobResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    summary="Start asynchronous repository indexing job",
)
async def rag_start_ingest_job_endpoint(
    payload: RagIngestRequest,
    rag_service: RagServiceDep,
) -> RagIngestJobResponse:
    """Enqueue background repository indexing to avoid HTTP gateway timeouts."""
    return await rag_service.start_ingest_job(payload)


@router.get(
    "/ingest/jobs/{job_id}",
    response_model=RagIngestJobResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Poll asynchronous repository indexing progress",
)
async def rag_get_ingest_job_endpoint(
    job_id: str,
    rag_service: RagServiceDep,
) -> RagIngestJobResponse:
    """Inspect live progress or final result of an asynchronous ingestion job."""
    return await rag_service.get_ingest_job(job_id)


@router.post(
    "/search",
    response_model=RagSearchResponse,
    responses={409: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Semantic similarity search across indexed repository code chunks",
)
async def rag_search_endpoint(
    payload: RagSearchRequest,
    rag_service: RagServiceDep,
) -> RagSearchResponse:
    """Retrieve matching repository code chunks with file paths and line ranges."""
    return await rag_service.search_code(payload)


@router.post(
    "/ask",
    response_model=RagAskResponse,
    responses={502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
    summary="Ask repository-grounded coding questions using Qdrant + Ollama",
)
async def rag_ask_endpoint(
    payload: RagAskRequest,
    rag_service: RagServiceDep,
) -> RagAskResponse:
    """Retrieve repository context and answer with source file/line citations via Ollama."""
    return await rag_service.ask_repository(payload)


@router.delete(
    "/repos/{repo_id}",
    response_model=RagDeleteResponse,
    summary="Delete indexed chunks for a repository ID",
)
async def rag_delete_repo_endpoint(
    repo_id: str,
    rag_service: RagServiceDep,
) -> RagDeleteResponse:
    """Remove indexed vectors belonging to a repository identifier."""
    return await rag_service.delete_repository(repo_id)
