"""API package exposing versioned FastAPI routers."""

from fastapi import APIRouter

from backend.app.api.routes import chat, debug, explain, generate, health, rag, tests

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(chat.router)
api_v1_router.include_router(generate.router)
api_v1_router.include_router(debug.router)
api_v1_router.include_router(explain.router)
api_v1_router.include_router(tests.router)
api_v1_router.include_router(rag.router)

__all__ = ["api_v1_router", "health"]
