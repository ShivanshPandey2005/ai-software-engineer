"""Debugging analysis and patch suggestion endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.dependencies import CodingServiceDep
from backend.app.schemas.requests import DebugRequest
from backend.app.schemas.responses import DebugResponse, ErrorResponse

router = APIRouter(tags=["Debugging"])


@router.post(
    "/debug",
    response_model=DebugResponse,
    responses={502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
    summary="Diagnose potential bugs, explain root causes, and suggest fixes",
)
async def debug_code_endpoint(
    payload: DebugRequest,
    coding_service: CodingServiceDep,
) -> DebugResponse:
    """Analyze code for real issues without assuming every snippet has a bug."""
    return await coding_service.debug(payload)
