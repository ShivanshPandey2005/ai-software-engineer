"""Health route inspecting live Ollama connectivity and model registration."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.dependencies import AppSettingsDep, OllamaServiceDep
from backend.app.schemas.responses import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Check API and Ollama model health")
async def health_check(
    settings: AppSettingsDep,
    ollama_service: OllamaServiceDep,
) -> HealthResponse:
    """Return live API status, Ollama reachability, configured model, and availability."""
    probe = await ollama_service.check_health()
    overall = "ok" if (probe.ollama_reachable and probe.model_available) else "degraded"
    return HealthResponse(
        status=overall,
        api_status="ok",
        provider=probe.provider,
        ollama_reachable=probe.ollama_reachable,
        configured_model=probe.configured_model,
        model_available=probe.model_available,
        installed_models=probe.installed_models,
        ollama_base_url=settings.active_base_url,
        detail=probe.detail,
    )
