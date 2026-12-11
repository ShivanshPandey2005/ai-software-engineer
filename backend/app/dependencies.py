"""FastAPI dependency providers pulling shared instances from app.state."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from backend.app.config import Settings
from backend.app.services.coding_service import CodingService
from backend.app.services.ollama_service import OllamaService
from backend.app.services.rag_service import RagService


def get_app_settings(request: Request) -> Settings:
    """Return active application settings stored on app.state."""
    return request.app.state.settings


def get_ollama_service(request: Request) -> OllamaService:
    """Return shared OllamaService instance managed by app lifespan."""
    return request.app.state.ollama_service


def get_coding_service(request: Request) -> CodingService:
    """Return shared CodingService instance managed by app lifespan."""
    return request.app.state.coding_service


def get_rag_service(request: Request) -> RagService:
    """Return shared RagService instance managed by app lifespan."""
    return request.app.state.rag_service


AppSettingsDep = Annotated[Settings, Depends(get_app_settings)]
OllamaServiceDep = Annotated[OllamaService, Depends(get_ollama_service)]
CodingServiceDep = Annotated[CodingService, Depends(get_coding_service)]
RagServiceDep = Annotated[RagService, Depends(get_rag_service)]
