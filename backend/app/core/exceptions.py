"""Domain exceptions and HTTP status mappings."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base application exception producing consistent JSON error payloads."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


class OllamaUnavailableError(AppError):
    """Raised when the local Ollama server cannot be reached."""

    def __init__(self, message: str = "Local Ollama server is unavailable.", details: Any = None) -> None:
        super().__init__(status_code=503, code="ollama_unavailable", message=message, details=details)


class OllamaTimeoutError(AppError):
    """Raised when Ollama inference exceeds the configured timeout."""

    def __init__(self, message: str = "Ollama request timed out.", details: Any = None) -> None:
        super().__init__(status_code=504, code="ollama_timeout", message=message, details=details)


class OllamaUpstreamError(AppError):
    """Raised when Ollama returns a non-2xx HTTP status code."""

    def __init__(self, message: str = "Ollama returned an HTTP error.", details: Any = None) -> None:
        super().__init__(status_code=502, code="ollama_http_error", message=message, details=details)


class OllamaInvalidResponseError(AppError):
    """Raised when Ollama returns malformed or unexpected JSON."""

    def __init__(
        self,
        message: str = "Ollama returned an invalid or malformed response.",
        details: Any = None,
    ) -> None:
        super().__init__(status_code=502, code="ollama_invalid_response", message=message, details=details)
