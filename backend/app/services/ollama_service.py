"""Reusable asynchronous HTTPX client wrapper for Ollama and OpenAI-compatible LLM APIs."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from backend.app.config import Settings
from backend.app.core.exceptions import (
    OllamaInvalidResponseError,
    OllamaTimeoutError,
    OllamaUnavailableError,
    OllamaUpstreamError,
)
from backend.app.schemas.responses import InferenceMetrics

logger = logging.getLogger("backend.ollama")


@dataclass(frozen=True)
class OllamaHealthResult:
    """Result returned by probing the configured Ollama or OpenAI-compatible model endpoint."""

    ollama_reachable: bool
    configured_model: str
    model_available: bool
    installed_models: list[str] = field(default_factory=list)
    detail: str | None = None
    provider: Literal["ollama", "openai_compatible"] = "ollama"


@dataclass(frozen=True)
class OllamaChatResult:
    """Normalized output and timing telemetry from an LLM completion call."""

    content: str
    model: str
    metrics: InferenceMetrics


def _normalize_model_tag(name: str) -> str:
    cleaned = name.strip()
    return cleaned if ":" in cleaned else f"{cleaned}:latest"


def _is_non_chat_cloud_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return any(
        marker in lowered
        for marker in ("whisper", "playai-tts", "tts-", "llama-guard", "orpheus", "prompt-guard", "safeguard")
    )


class OllamaService:
    """Manages one shared AsyncClient and sequential concurrency guard for LLM calls."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client: httpx.AsyncClient | None = client
        self._semaphore = asyncio.Semaphore(settings.ollama_max_concurrency)
        self._cached_cloud_models: list[str] = []

    async def startup(self) -> None:
        """Create the reusable HTTPX AsyncClient when not externally injected."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._settings.active_base_url,
                timeout=httpx.Timeout(self._settings.ollama_timeout_seconds),
            )

    async def close(self) -> None:
        """Close the managed HTTPX AsyncClient cleanly on shutdown."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._settings.active_base_url,
                timeout=httpx.Timeout(self._settings.ollama_timeout_seconds),
            )
        return self._client

    def _auth_headers(self) -> dict[str, str]:
        if self._settings.llm_api_key:
            return {"Authorization": f"Bearer {self._settings.llm_api_key}"}
        return {}

    async def check_health(self) -> OllamaHealthResult:
        """Check live connectivity and whether the configured model is available."""
        if self._settings.active_provider == "openai_compatible":
            return await self._check_health_openai_compatible()
        return await self._check_health_ollama()

    async def _check_health_ollama(self) -> OllamaHealthResult:
        client = self._get_client()
        target_model = self._settings.ollama_model
        normalized_target = _normalize_model_tag(target_model)

        try:
            response = await client.get(
                "/api/tags",
                timeout=httpx.Timeout(self._settings.ollama_health_timeout_seconds),
            )
        except httpx.TimeoutException as exc:
            logger.warning("Ollama health check timed out: %s", exc)
            return OllamaHealthResult(
                ollama_reachable=False,
                configured_model=target_model,
                model_available=False,
                detail="Timed out connecting to Ollama.",
                provider="ollama",
            )
        except httpx.HTTPError as exc:
            logger.warning("Ollama health check failed: %s", exc)
            return OllamaHealthResult(
                ollama_reachable=False,
                configured_model=target_model,
                model_available=False,
                detail="Cannot connect to Ollama server.",
                provider="ollama",
            )

        if response.status_code != 200:
            return OllamaHealthResult(
                ollama_reachable=False,
                configured_model=target_model,
                model_available=False,
                detail=f"Ollama /api/tags returned HTTP {response.status_code}.",
                provider="ollama",
            )

        try:
            payload = response.json()
        except ValueError:
            return OllamaHealthResult(
                ollama_reachable=True,
                configured_model=target_model,
                model_available=False,
                detail="Ollama /api/tags returned malformed JSON.",
                provider="ollama",
            )

        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return OllamaHealthResult(
                ollama_reachable=True,
                configured_model=target_model,
                model_available=False,
                detail="Ollama /api/tags payload is missing a valid 'models' list.",
                provider="ollama",
            )

        installed_names = {
            _normalize_model_tag(item["name"])
            for item in models
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        }
        available = normalized_target in installed_names
        detail = None if available else f"Model '{target_model}' not found in Ollama registry."
        return OllamaHealthResult(
            ollama_reachable=True,
            configured_model=target_model,
            model_available=available,
            installed_models=sorted(installed_names),
            detail=detail,
            provider="ollama",
        )

    async def _check_health_openai_compatible(self) -> OllamaHealthResult:
        target_model = self._settings.active_model
        if not self._settings.llm_api_key:
            return OllamaHealthResult(
                ollama_reachable=False,
                configured_model=target_model,
                model_available=False,
                detail="Cloud LLM API key is not configured.",
                provider="openai_compatible",
            )

        client = self._get_client()
        models_url = f"{self._settings.active_base_url}/models"
        try:
            response = await client.get(
                models_url,
                headers=self._auth_headers(),
                timeout=httpx.Timeout(self._settings.ollama_health_timeout_seconds),
            )
        except httpx.TimeoutException as exc:
            logger.warning("Cloud LLM health check timed out: %s", exc)
            return OllamaHealthResult(
                ollama_reachable=False,
                configured_model=target_model,
                model_available=False,
                detail="Timed out connecting to cloud LLM API.",
                provider="openai_compatible",
            )
        except httpx.HTTPError as exc:
            logger.warning("Cloud LLM health check failed: %s", exc)
            return OllamaHealthResult(
                ollama_reachable=False,
                configured_model=target_model,
                model_available=False,
                detail="Cannot connect to cloud LLM API.",
                provider="openai_compatible",
            )

        if response.status_code in (401, 403):
            return OllamaHealthResult(
                ollama_reachable=True,
                configured_model=target_model,
                model_available=False,
                detail="Cloud LLM API authentication failed (check LLM_API_KEY).",
                provider="openai_compatible",
            )

        if response.status_code != 200:
            return OllamaHealthResult(
                ollama_reachable=False,
                configured_model=target_model,
                model_available=False,
                detail=f"Cloud LLM /models returned HTTP {response.status_code}.",
                provider="openai_compatible",
            )

        try:
            payload = response.json()
        except ValueError:
            return OllamaHealthResult(
                ollama_reachable=True,
                configured_model=target_model,
                model_available=False,
                detail="Cloud LLM /models returned malformed JSON.",
                provider="openai_compatible",
            )

        raw_list = None
        if isinstance(payload, dict):
            raw_list = payload.get("data") if isinstance(payload.get("data"), list) else payload.get("models")
        if not isinstance(raw_list, list):
            return OllamaHealthResult(
                ollama_reachable=True,
                configured_model=target_model,
                model_available=False,
                detail="Cloud LLM /models payload is missing a valid model list.",
                provider="openai_compatible",
            )

        raw_ids: set[str] = set()
        normalized_ids: set[str] = set()
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            raw_id = item.get("id") or item.get("name")
            if isinstance(raw_id, str) and raw_id.strip():
                cleaned = raw_id.strip()
                raw_ids.add(cleaned)
                normalized_ids.add(cleaned.removeprefix("models/"))

        target_normalized = target_model.removeprefix("models/")
        available = (target_model in raw_ids) or (target_normalized in normalized_ids)

        chat_models = sorted(
            mid
            for mid in normalized_ids
            if mid == target_normalized or not _is_non_chat_cloud_model(mid)
        )
        if not chat_models:
            chat_models = sorted(normalized_ids)
        if available and target_model in chat_models:
            chat_models.remove(target_model)
            chat_models.insert(0, target_model)
        self._cached_cloud_models = list(chat_models)

        detail = None if available else f"Model '{target_model}' not found on configured cloud LLM endpoint."
        return OllamaHealthResult(
            ollama_reachable=True,
            configured_model=target_model,
            model_available=available,
            installed_models=chat_models,
            detail=detail,
            provider="openai_compatible",
        )

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        model: str | None = None,
    ) -> OllamaChatResult:
        """Send a non-streaming chat completion request to Ollama or cloud OpenAI-compatible API."""
        if self._settings.active_provider == "openai_compatible":
            return await self._chat_openai_compatible(messages, temperature=temperature, model=model)
        return await self._chat_ollama(messages, temperature=temperature, model=model)

    async def _chat_ollama(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        model: str | None = None,
    ) -> OllamaChatResult:
        client = self._get_client()
        chosen_temp = self._settings.ollama_temperature if temperature is None else temperature
        chosen_model = model or self._settings.ollama_model
        request_body: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": chosen_temp,
                "num_ctx": self._settings.ollama_num_ctx,
                "num_predict": self._settings.ollama_num_predict,
                "repeat_penalty": 1.08,
            },
        }

        async with self._semaphore:
            started = time.perf_counter()
            try:
                response = await client.post("/api/chat", json=request_body)
            except httpx.TimeoutException as exc:
                logger.error("Ollama chat request timed out after %ss", self._settings.ollama_timeout_seconds)
                raise OllamaTimeoutError(
                    message=f"Ollama timed out after {self._settings.ollama_timeout_seconds}s.",
                    details={"model": chosen_model},
                ) from exc
            except (httpx.ConnectError, httpx.NetworkError) as exc:
                logger.error("Ollama unavailable at %s: %s", self._settings.ollama_base_url, exc)
                raise OllamaUnavailableError(
                    message="Local Ollama server is unavailable.",
                    details={"ollama_base_url": self._settings.ollama_base_url},
                ) from exc
            except httpx.HTTPError as exc:
                logger.error("Unexpected HTTPX transport error talking to Ollama: %s", exc)
                raise OllamaUnavailableError(
                    message="Transport error communicating with local Ollama server.",
                    details={"error_type": type(exc).__name__},
                ) from exc
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        if response.status_code >= 400:
            upstream_detail = response.text[:500]
            logger.error("Ollama HTTP %s: %s", response.status_code, upstream_detail)
            raise OllamaUpstreamError(
                message=f"Ollama returned HTTP {response.status_code}.",
                details={"status_code": response.status_code, "body": upstream_detail},
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaInvalidResponseError(
                message="Ollama returned non-JSON response body.",
            ) from exc

        if not isinstance(payload, dict):
            raise OllamaInvalidResponseError(
                message="Ollama JSON response must be an object.",
            )

        message_obj = payload.get("message")
        if not isinstance(message_obj, dict) or not isinstance(message_obj.get("content"), str):
            raise OllamaInvalidResponseError(
                message="Ollama response is missing a valid 'message.content' string.",
            )

        content = message_obj["content"].strip()
        if not content:
            raise OllamaInvalidResponseError(
                message="Ollama returned an empty assistant response.",
            )

        prompt_tokens = payload.get("prompt_eval_count")
        completion_tokens = payload.get("eval_count")
        eval_duration_ns = payload.get("eval_duration")

        safe_prompt_tokens = prompt_tokens if isinstance(prompt_tokens, int) and prompt_tokens >= 0 else 0
        safe_completion_tokens = (
            completion_tokens if isinstance(completion_tokens, int) and completion_tokens >= 0 else 0
        )
        tokens_per_second: float | None = None
        if (
            safe_completion_tokens > 0
            and isinstance(eval_duration_ns, int)
            and eval_duration_ns > 0
        ):
            tokens_per_second = round(safe_completion_tokens / (eval_duration_ns / 1_000_000_000.0), 2)

        reported_model = payload.get("model")
        model_name = (
            reported_model.strip()
            if isinstance(reported_model, str) and reported_model.strip()
            else self._settings.ollama_model
        )

        return OllamaChatResult(
            content=content,
            model=model_name,
            metrics=InferenceMetrics(
                latency_ms=latency_ms,
                prompt_tokens=safe_prompt_tokens,
                completion_tokens=safe_completion_tokens,
                tokens_per_second=tokens_per_second,
            ),
        )

    async def _chat_openai_compatible(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        model: str | None = None,
    ) -> OllamaChatResult:
        if not self._settings.llm_api_key:
            raise OllamaUnavailableError(
                message="Cloud LLM API key is not configured.",
                details={"provider": "openai_compatible"},
            )

        client = self._get_client()
        chosen_temp = self._settings.ollama_temperature if temperature is None else temperature
        chosen_model = model or self._settings.active_model
        active_model = chosen_model
        request_body: dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "temperature": chosen_temp,
            "max_tokens": min(self._settings.ollama_num_predict, 1536),
            "stream": False,
        }
        if "api.groq.com" in self._settings.active_base_url:
            request_body["frequency_penalty"] = 0.2
        completions_url = f"{self._settings.active_base_url}/chat/completions"

        # Candidate fallback models if primary model stays rate-limited across retries
        fallback_candidates: list[str] = []
        if "api.groq.com" in self._settings.active_base_url:
            for m in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", *self._cached_cloud_models):
                if m != chosen_model and "allam" not in m.lower() and m not in fallback_candidates:
                    fallback_candidates.append(m)
        fallback_iter = iter(fallback_candidates)

        async with self._semaphore:
            started = time.perf_counter()
            response: httpx.Response | None = None
            max_attempts = 2 + min(len(fallback_candidates), 2)
            for attempt in range(max_attempts):
                request_body["model"] = active_model
                try:
                    response = await client.post(
                        completions_url,
                        headers=self._auth_headers(),
                        json=request_body,
                    )
                except httpx.TimeoutException as exc:
                    logger.error("Cloud LLM chat request timed out after %ss", self._settings.ollama_timeout_seconds)
                    raise OllamaTimeoutError(
                        message=f"Cloud LLM timed out after {self._settings.ollama_timeout_seconds}s.",
                        details={"model": active_model},
                    ) from exc
                except (httpx.ConnectError, httpx.NetworkError) as exc:
                    logger.error("Cloud LLM unavailable at %s: %s", self._settings.active_base_url, exc)
                    raise OllamaUnavailableError(
                        message="Cloud LLM API is unavailable.",
                        details={"base_url": self._settings.active_base_url},
                    ) from exc
                except httpx.HTTPError as exc:
                    logger.error("Unexpected HTTPX transport error talking to cloud LLM API: %s", exc)
                    raise OllamaUnavailableError(
                        message="Transport error communicating with cloud LLM API.",
                        details={"error_type": type(exc).__name__},
                    ) from exc

                if response.status_code != 429 or attempt == max_attempts - 1:
                    break

                if attempt >= 1:
                    next_fallback = next(fallback_iter, None)
                    if next_fallback is not None:
                        logger.warning(
                            "Cloud LLM HTTP 429 persisted on %s; failing over to %s",
                            active_model,
                            next_fallback,
                        )
                        active_model = next_fallback
                        continue

                retry_after_raw = response.headers.get("retry-after", "")
                try:
                    wait_seconds = float(retry_after_raw)
                except ValueError:
                    wait_seconds = 1.5 * (attempt + 1)
                wait_seconds = max(0.01, min(wait_seconds, 4.0))
                logger.warning(
                    "Cloud LLM rate limit HTTP 429 on model %s; retrying in %.2fs (attempt %d/%d)",
                    active_model,
                    wait_seconds,
                    attempt + 1,
                    max_attempts,
                )
                await asyncio.sleep(wait_seconds)
            assert response is not None
            chosen_model = active_model
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        if response.status_code in (401, 403):
            logger.error("Cloud LLM auth HTTP %s for endpoint %s", response.status_code, self._settings.active_base_url)
            raise OllamaUpstreamError(
                message="Cloud LLM authentication failed (check LLM_API_KEY).",
                details={"status_code": response.status_code},
            )

        if response.status_code == 429:
            logger.warning("Cloud LLM rate limit HTTP 429 on model %s", chosen_model)
            raise OllamaUpstreamError(
                message="Cloud LLM rate limit reached. Please retry in a moment.",
                details={"status_code": 429},
            )

        if response.status_code >= 400:
            upstream_detail = response.text[:500]
            logger.error("Cloud LLM HTTP %s: %s", response.status_code, upstream_detail)
            raise OllamaUpstreamError(
                message=f"Cloud LLM returned HTTP {response.status_code}.",
                details={"status_code": response.status_code, "body": upstream_detail},
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaInvalidResponseError(
                message="Cloud LLM returned non-JSON response body.",
            ) from exc

        if not isinstance(payload, dict):
            raise OllamaInvalidResponseError(
                message="Cloud LLM JSON response must be an object.",
            )

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise OllamaInvalidResponseError(
                message="Cloud LLM response is missing a valid 'choices' entry.",
            )

        message_obj = choices[0].get("message")
        raw_content = message_obj.get("content") if isinstance(message_obj, dict) else None
        if isinstance(raw_content, list):
            parts = [
                part.get("text", "")
                for part in raw_content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            content = "\n".join(parts).strip()
        elif isinstance(raw_content, str):
            content = raw_content.strip()
        else:
            raise OllamaInvalidResponseError(
                message="Cloud LLM response is missing a valid assistant content string.",
            )

        if not content:
            raise OllamaInvalidResponseError(
                message="Cloud LLM returned an empty assistant response.",
            )

        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        safe_prompt_tokens = prompt_tokens if isinstance(prompt_tokens, int) and prompt_tokens >= 0 else 0
        safe_completion_tokens = (
            completion_tokens if isinstance(completion_tokens, int) and completion_tokens >= 0 else 0
        )
        tokens_per_second: float | None = None
        if safe_completion_tokens > 0 and latency_ms > 0:
            tokens_per_second = round(safe_completion_tokens / (latency_ms / 1000.0), 2)

        reported_model = payload.get("model")
        model_name = (
            reported_model.strip()
            if isinstance(reported_model, str) and reported_model.strip()
            else chosen_model
        )

        return OllamaChatResult(
            content=content,
            model=model_name,
            metrics=InferenceMetrics(
                latency_ms=latency_ms,
                prompt_tokens=safe_prompt_tokens,
                completion_tokens=safe_completion_tokens,
                tokens_per_second=tokens_per_second,
            ),
        )
