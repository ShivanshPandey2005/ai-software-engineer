"""Unit test generation endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.dependencies import CodingServiceDep
from backend.app.schemas.requests import UnitTestsRequest
from backend.app.schemas.responses import ErrorResponse, TestsResponse

router = APIRouter(tags=["Unit Testing"])


@router.post(
    "/tests",
    response_model=TestsResponse,
    responses={502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
    summary="Generate normal, boundary, and edge unit tests",
)
async def generate_tests_endpoint(
    payload: UnitTestsRequest,
    coding_service: CodingServiceDep,
) -> TestsResponse:
    """Generate structured unit tests using the specified testing framework."""
    return await coding_service.generate_tests(payload)
