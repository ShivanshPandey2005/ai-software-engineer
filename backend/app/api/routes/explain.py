"""Code explanation endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.dependencies import CodingServiceDep
from backend.app.schemas.requests import ExplainRequest
from backend.app.schemas.responses import ErrorResponse, ExplainResponse

router = APIRouter(tags=["Explanation"])


@router.post(
    "/explain",
    response_model=ExplainResponse,
    responses={502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
    summary="Explain code behavior and algorithmic complexity",
)
async def explain_code_endpoint(
    payload: ExplainRequest,
    coding_service: CodingServiceDep,
) -> ExplainResponse:
    """Generate an explanation at the requested detail level."""
    return await coding_service.explain(payload)
