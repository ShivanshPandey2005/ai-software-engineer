"""Environment-driven configuration for the FastAPI Ollama backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env` files."""

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Custom AI Software Engineer API"
    app_version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"

    fastapi_host: str = Field(default="127.0.0.1")
    fastapi_port: int = Field(default=8000, ge=1, le=65535)

    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="qwen2.5-coder:3b")
    ollama_timeout_seconds: float = Field(default=120.0, gt=0.0, le=600.0)
    ollama_health_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    ollama_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    ollama_num_ctx: int = Field(default=4096, ge=256, le=32768)
    ollama_num_predict: int = Field(default=2048, ge=32, le=4096)
    ollama_max_concurrency: int = Field(default=1, ge=1, le=8)

    # Optional OpenAI-compatible cloud provider (Groq, Gemini OpenAI endpoint, OpenRouter, etc.).
    # When llm_provider=="auto" (default), cloud mode activates only if llm_api_key is configured;
    # otherwise local Ollama remains the active provider.
    llm_provider: Literal["auto", "ollama", "openai_compatible"] = Field(default="auto")
    llm_api_base_url: str = Field(default="https://api.groq.com/openai/v1")
    llm_api_key: str | None = Field(default=None, repr=False)
    llm_model: str | None = Field(default=None)

    enable_static_code_verification: bool = Field(default=True)
    code_repair_max_attempts: int = Field(default=2, ge=0, le=3)

    max_request_chars: int = Field(default=16000, ge=256, le=64000)
    max_history_messages: int = Field(default=12, ge=0, le=50)
    max_history_total_chars: int = Field(default=12000, ge=500, le=32000)

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:3000",
            "http://localhost:3000",
            "https://ai-software-engineer-nu.vercel.app",
        ]
    )

    qdrant_mode: Literal["local", "remote"] = Field(default="local")
    qdrant_storage_path: str = Field(default="qdrant_storage")
    qdrant_url: str = Field(default="http://127.0.0.1:6333")
    qdrant_collection_repo: str = Field(default="code_repositories")

    embedding_model_name: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    embedding_batch_size: int = Field(default=16, ge=1, le=64)

    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_chunk_size: int = Field(default=1000, ge=200, le=4000)
    rag_chunk_overlap: int = Field(default=150, ge=0, le=1000)
    rag_max_file_bytes: int = Field(default=512_000, ge=1024, le=5_000_000)
    rag_max_repo_files: int = Field(default=2000, ge=1, le=20000)
    rag_max_context_chars: int = Field(default=6000, ge=500, le=16000)

    def resolved_qdrant_storage_path(self) -> Path:
        """Resolve embedded Qdrant storage directory relative to PROJECT_ROOT."""
        candidate = Path(self.qdrant_storage_path)
        return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()

    @field_validator("qdrant_url")
    @classmethod
    def _validate_qdrant_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("QDRANT_URL must start with http:// or https://")
        return cleaned

    @field_validator("embedding_model_name", "qdrant_collection_repo", "qdrant_storage_path")
    @classmethod
    def _validate_non_empty_rag_setting(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("RAG setting must not be empty")
        return cleaned

    @model_validator(mode="after")
    def _validate_chunk_overlap(self) -> Settings:
        if self.rag_chunk_overlap >= self.rag_chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be strictly smaller than RAG_CHUNK_SIZE")
        return self

    @property
    def active_provider(self) -> Literal["ollama", "openai_compatible"]:
        """Resolve effective LLM provider: cloud API when configured, otherwise local Ollama."""
        if self.llm_provider == "ollama":
            return "ollama"
        if self.llm_provider == "openai_compatible":
            return "openai_compatible"
        return "openai_compatible" if self.llm_api_key else "ollama"

    @property
    def active_base_url(self) -> str:
        """Base URL of the active LLM provider (without trailing slash)."""
        return (
            self.llm_api_base_url
            if self.active_provider == "openai_compatible"
            else self.ollama_base_url
        )

    @property
    def active_model(self) -> str:
        """Default model name for the active LLM provider."""
        if self.active_provider == "openai_compatible" and self.llm_model:
            return self.llm_model
        return self.ollama_model

    @field_validator("ollama_base_url", "llm_api_base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("LLM base URL must start with http:// or https://")
        return cleaned

    @field_validator("llm_api_key", "llm_model")
    @classmethod
    def _strip_optional_llm_field(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("ollama_model")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("OLLAMA_MODEL must not be empty")
        return cleaned


@lru_cache
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
