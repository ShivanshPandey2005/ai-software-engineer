"""Persistent embedded (or optional remote) Qdrant vector store for repository chunks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from backend.app.core.exceptions import AppError
from backend.app.rag.chunker import CodeChunk

logger = logging.getLogger("backend.rag.vector_store")


@dataclass(frozen=True)
class StoredSearchHit:
    """Single retrieved chunk match returned by Qdrant similarity search."""

    score: float
    repo_id: str
    file_path: str
    language: str
    symbol: str | None
    chunk_strategy: str
    start_line: int
    end_line: int
    content: str


@dataclass(frozen=True)
class CollectionStatus:
    """Qdrant storage status and verified vector metadata."""

    mode: str
    storage_location: str
    collection_name: str
    collection_exists: bool
    vector_dimension: int | None
    points_count: int
    indexed_repos: list[str]


def make_chunk_point_id(repo_id: str, chunk: CodeChunk) -> str:
    """Generate a deterministic UUID string for idempotent point upserts."""
    seed = f"{repo_id}:{chunk.file_path}:{chunk.start_line}:{chunk.end_line}:{chunk.content_hash}"
    return str(uuid5(NAMESPACE_URL, seed))


class QdrantCodeStore:
    """Manages local persistent Qdrant storage cleanly without requiring Docker."""

    def __init__(
        self,
        *,
        collection_name: str,
        mode: Literal["local", "remote"] = "local",
        storage_path: Path | None = None,
        remote_url: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.mode = mode
        self.storage_path = storage_path
        self.remote_url = remote_url
        self._owns_client = client is None
        self._client: QdrantClient | None = client

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            try:
                if self.mode == "local":
                    assert self.storage_path is not None
                    self.storage_path.mkdir(parents=True, exist_ok=True)
                    logger.info("Initializing embedded persistent Qdrant at %s", self.storage_path)
                    self._client = QdrantClient(path=str(self.storage_path))
                else:
                    assert self.remote_url is not None
                    logger.info("Connecting to Qdrant server at %s", self.remote_url)
                    self._client = QdrantClient(url=self.remote_url)
            except Exception as exc:
                raise AppError(
                    status_code=503,
                    code="vector_store_unavailable",
                    message="Failed to initialize Qdrant vector storage.",
                    details={"mode": self.mode, "error": str(exc)},
                ) from exc
        return self._client

    def close(self) -> None:
        """Release Qdrant file lock / connections cleanly on app shutdown."""
        if self._owns_client and self._client is not None:
            try:
                self._client.close()
            except Exception:
                logger.warning("Error closing Qdrant client", exc_info=True)
            finally:
                self._client = None

    def ensure_collection(self, expected_dim: int) -> None:
        """Create repository collection if absent, or verify existing vector size matches."""
        client = self._get_client()
        if not client.collection_exists(self.collection_name):
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=expected_dim,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        info = client.get_collection(self.collection_name)
        vectors_cfg = info.config.params.vectors
        existing_dim = getattr(vectors_cfg, "size", None)
        if existing_dim is not None and existing_dim != expected_dim:
            raise AppError(
                status_code=409,
                code="qdrant_dimension_mismatch",
                message=(
                    f"Existing Qdrant collection '{self.collection_name}' has vector dimension "
                    f"{existing_dim}, which does not match embedding model dimension {expected_dim}."
                ),
            )

    def delete_repo(self, repo_id: str) -> None:
        """Delete all points associated with a given repository identifier."""
        client = self._get_client()
        if not client.collection_exists(self.collection_name):
            return
        client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="repo_id",
                            match=models.MatchValue(value=repo_id),
                        )
                    ]
                )
            ),
        )

    def upsert_chunks(
        self,
        *,
        repo_id: str,
        chunks: list[CodeChunk],
        embeddings: list[list[float]],
        vector_dim: int,
        replace_existing: bool = True,
        batch_size: int = 64,
    ) -> int:
        """Upsert chunk vectors and metadata payloads cleanly into Qdrant."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings lengths must match")

        self.ensure_collection(vector_dim)
        if replace_existing:
            self.delete_repo(repo_id)

        if not chunks:
            return 0

        client = self._get_client()
        points = [
            models.PointStruct(
                id=make_chunk_point_id(repo_id, chunk),
                vector=vector,
                payload={
                    "repo_id": repo_id,
                    "file_path": chunk.file_path,
                    "language": chunk.language,
                    "symbol": chunk.symbol,
                    "chunk_strategy": chunk.chunk_strategy,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "content": chunk.content,
                    "content_hash": chunk.content_hash,
                },
            )
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ]

        for start in range(0, len(points), batch_size):
            client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
            )
        return len(points)

    def search(
        self,
        *,
        query_vector: list[float],
        top_k: int = 5,
        repo_id: str | None = None,
        language: str | None = None,
        score_threshold: float | None = None,
    ) -> list[StoredSearchHit]:
        """Run semantic similarity search using Qdrant `query_points`."""
        client = self._get_client()
        if not client.collection_exists(self.collection_name):
            return []

        info = client.get_collection(self.collection_name)
        existing_dim = getattr(info.config.params.vectors, "size", None)
        if existing_dim is not None and existing_dim != len(query_vector):
            raise AppError(
                status_code=409,
                code="qdrant_dimension_mismatch",
                message=(
                    f"Query embedding dimension {len(query_vector)} does not match Qdrant "
                    f"collection '{self.collection_name}' dimension {existing_dim}."
                ),
            )

        conditions: list[Any] = []
        if repo_id:
            conditions.append(
                models.FieldCondition(key="repo_id", match=models.MatchValue(value=repo_id))
            )
        if language:
            conditions.append(
                models.FieldCondition(key="language", match=models.MatchValue(value=language))
            )
        query_filter = models.Filter(must=conditions) if conditions else None

        response = client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )

        hits: list[StoredSearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                StoredSearchHit(
                    score=round(float(point.score), 4),
                    repo_id=str(payload.get("repo_id", "")),
                    file_path=str(payload.get("file_path", "")),
                    language=str(payload.get("language", "")),
                    symbol=payload.get("symbol"),
                    chunk_strategy=str(payload.get("chunk_strategy", "")),
                    start_line=int(payload.get("start_line", 0)),
                    end_line=int(payload.get("end_line", 0)),
                    content=str(payload.get("content", "")),
                )
            )
        return hits

    def get_status(self) -> CollectionStatus:
        """Inspect Qdrant collection availability, dimension, point count, and repo IDs."""
        client = self._get_client()
        location = str(self.storage_path) if self.mode == "local" else str(self.remote_url)
        if not client.collection_exists(self.collection_name):
            return CollectionStatus(
                mode=self.mode,
                storage_location=location,
                collection_name=self.collection_name,
                collection_exists=False,
                vector_dimension=None,
                points_count=0,
                indexed_repos=[],
            )

        info = client.get_collection(self.collection_name)
        dim = getattr(info.config.params.vectors, "size", None)
        count = int(info.points_count or 0)

        repos: set[str] = set()
        if count > 0:
            next_offset = None
            while True:
                records, next_offset = client.scroll(
                    collection_name=self.collection_name,
                    limit=100,
                    offset=next_offset,
                    with_payload=["repo_id"],
                    with_vectors=False,
                )
                for rec in records:
                    repo = (rec.payload or {}).get("repo_id")
                    if isinstance(repo, str) and repo:
                        repos.add(repo)
                if next_offset is None or len(repos) >= 100:
                    break

        return CollectionStatus(
            mode=self.mode,
            storage_location=location,
            collection_name=self.collection_name,
            collection_exists=True,
            vector_dimension=int(dim) if dim is not None else None,
            points_count=count,
            indexed_repos=sorted(repos),
        )
