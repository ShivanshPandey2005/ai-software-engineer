"""Local ONNX embedding generation via FastEmbed with runtime dimension verification."""

from __future__ import annotations

import inspect
import logging
import os
import time
from typing import Protocol

from backend.app.core.exceptions import AppError

logger = logging.getLogger("backend.rag.embeddings")


class EmbeddingProvider(Protocol):
    """Protocol satisfied by FastEmbed service and lightweight unit-test doubles."""

    model_name: str
    batch_size: int

    def verify_dimension(self) -> int: ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class FastEmbedService:
    """Lazy-initialized local FastEmbed encoder tuned for 8 GB Apple Silicon RAM."""

    def __init__(self, model_name: str, batch_size: int = 16, threads: int = 1) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.threads = max(1, threads)
        self._model = None
        self._verified_dim: int | None = None

    def _get_model(self):
        if self._model is None:
            try:
                os.environ.setdefault("OMP_NUM_THREADS", str(self.threads))
                os.environ.setdefault("ORT_NUM_THREADS", str(self.threads))
                from fastembed import TextEmbedding

                started = time.perf_counter()
                logger.info("Loading FastEmbed model '%s' (threads=%s)...", self.model_name, self.threads)
                sig = inspect.signature(TextEmbedding)
                if "threads" in sig.parameters:
                    self._model = TextEmbedding(model_name=self.model_name, threads=self.threads)
                else:
                    self._model = TextEmbedding(model_name=self.model_name)
                logger.info("Loaded FastEmbed model '%s' in %.2fs", self.model_name, time.perf_counter() - started)
            except Exception as exc:
                raise AppError(
                    status_code=503,
                    code="embedding_model_unavailable",
                    message=f"Failed to load local FastEmbed model '{self.model_name}'.",
                    details={"error": str(exc)},
                ) from exc
        return self._model

    def verify_dimension(self) -> int:
        """Probe the embedding model at runtime to verify its actual output dimension."""
        if self._verified_dim is not None:
            return self._verified_dim
        vectors = self.embed_texts(["embedding dimension verification probe"])
        if not vectors or not vectors[0]:
            raise AppError(
                status_code=500,
                code="embedding_error",
                message="FastEmbed returned an empty vector during dimension verification.",
            )
        self._verified_dim = len(vectors[0])
        return self._verified_dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode non-empty strings in bounded local batches and validate vector shapes."""
        if not texts:
            return []

        cleaned: list[str] = []
        for idx, item in enumerate(texts):
            stripped = item.strip()
            if not stripped:
                raise AppError(
                    status_code=422,
                    code="empty_embedding_input",
                    message=f"Cannot embed empty text at batch index {idx}.",
                )
            cleaned.append(stripped)

        model = self._get_model()
        try:
            raw_vectors = list(model.embed(cleaned, batch_size=self.batch_size))
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                status_code=500,
                code="embedding_error",
                message="Failed to generate local embeddings with FastEmbed.",
                details={"model": self.model_name, "error": str(exc)},
            ) from exc

        if len(raw_vectors) != len(cleaned):
            raise AppError(
                status_code=500,
                code="embedding_error",
                message=f"Expected {len(cleaned)} embeddings, received {len(raw_vectors)}.",
            )

        out: list[list[float]] = []
        for vec in raw_vectors:
            as_list = [float(x) for x in (vec.tolist() if hasattr(vec, "tolist") else vec)]
            if not as_list:
                raise AppError(
                    status_code=500,
                    code="embedding_error",
                    message="Encountered empty embedding vector from FastEmbed.",
                )
            if self._verified_dim is None:
                self._verified_dim = len(as_list)
            elif len(as_list) != self._verified_dim:
                raise AppError(
                    status_code=500,
                    code="embedding_dimension_mismatch",
                    message=f"Inconsistent embedding vector size {len(as_list)} != {self._verified_dim}.",
                )
            out.append(as_list)
        return out

    def embed_query(self, query: str) -> list[float]:
        """Encode a single non-empty search query into a normalized float vector."""
        vectors = self.embed_texts([query])
        return vectors[0]
