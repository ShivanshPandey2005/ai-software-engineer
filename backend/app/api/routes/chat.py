"""Chat endpoint communicating asynchronously with the fine-tuned Ollama model."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.dependencies import CodingServiceDep
from backend.app.schemas.requests import ChatRequest
from backend.app.schemas.responses import ChatResponse, ErrorResponse

router = APIRouter(tags=["Chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
    summary="Stateless engineering chat completion",
)
async def chat_endpoint(
    payload: ChatRequest,
    coding_service: CodingServiceDep,
) -> ChatResponse:
    """Send a user prompt and optional validated history to Ollama without persistent storage."""
    return await coding_service.chat(payload)
