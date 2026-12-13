"""FastAPI application factory, lifecycle management, and global error handlers."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api import api_v1_router, health
from backend.app.config import Settings, get_settings
from backend.app.core.exceptions import AppError
from backend.app.core.logging import configure_logging
from backend.app.rag.embeddings import FastEmbedService
from backend.app.rag.vector_store import QdrantCodeStore
from backend.app.schemas.responses import ErrorDetail, ErrorResponse
from backend.app.services.coding_service import CodingService
from backend.app.services.ollama_service import OllamaService
from backend.app.services.rag_service import RagService

logger = logging.getLogger("backend.main")


def create_app(
    settings: Settings | None = None,
    ollama_service: OllamaService | None = None,
    rag_service: RagService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        managed_ollama = ollama_service or OllamaService(resolved_settings)
        await managed_ollama.startup()
        if rag_service is not None:
            managed_rag = rag_service
        else:
            embedder = FastEmbedService(
                model_name=resolved_settings.embedding_model_name,
                batch_size=resolved_settings.embedding_batch_size,
            )
            store = QdrantCodeStore(
                collection_name=resolved_settings.qdrant_collection_repo,
                mode=resolved_settings.qdrant_mode,
                storage_path=resolved_settings.resolved_qdrant_storage_path(),
                remote_url=resolved_settings.qdrant_url,
            )
            managed_rag = RagService(
                settings=resolved_settings,
                embedder=embedder,
                store=store,
                ollama_service=managed_ollama,
            )

        application.state.settings = resolved_settings
        application.state.ollama_service = managed_ollama
        application.state.coding_service = CodingService(managed_ollama, resolved_settings)
        application.state.rag_service = managed_rag
        logger.info(
            "FastAPI started (provider=%s, model=%s, base_url=%s, qdrant_mode=%s, embedder=%s)",
            resolved_settings.active_provider,
            resolved_settings.active_model,
            resolved_settings.active_base_url,
            resolved_settings.qdrant_mode,
            resolved_settings.embedding_model_name,
        )
        try:
            yield
        finally:
            managed_rag.close()
            await managed_ollama.close()
            logger.info("FastAPI shutdown complete.")

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description="Local FastAPI backend serving the fine-tuned Qwen2.5-Coder-1.5B model via Ollama.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @application.exception_handler(AppError)
    async def _handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        body = ErrorResponse(
            error=ErrorDetail(code=exc.code, message=exc.message, details=exc.details)
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @application.exception_handler(RequestValidationError)
    async def _handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        body = ErrorResponse(
            error=ErrorDetail(
                code="validation_error",
                message="Request payload failed validation.",
                details=jsonable_encoder(exc.errors()),
            )
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @application.exception_handler(Exception)
    async def _handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled application error: %s", exc)
        body = ErrorResponse(
            error=ErrorDetail(
                code="internal_server_error",
                message="An unexpected internal server error occurred.",
            )
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    application.include_router(health.router)
    application.include_router(api_v1_router)
    return application


app = create_app()
