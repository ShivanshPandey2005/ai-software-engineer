"""Code generation endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.dependencies import CodingServiceDep
from backend.app.schemas.requests import GenerateRequest
from backend.app.schemas.responses import ErrorResponse, GenerateResponse

router = APIRouter(tags=["Code Generation"])


@router.post(
    "/generate",
    response_model=GenerateResponse,
    responses={502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
    summary="Generate code in a target language with explicit requirements",
)
async def generate_code_endpoint(
    payload: GenerateRequest,
    coding_service: CodingServiceDep,
) -> GenerateResponse:
    """Generate code from requirements using the local fine-tuned Ollama model."""
    return await coding_service.generate(payload)
