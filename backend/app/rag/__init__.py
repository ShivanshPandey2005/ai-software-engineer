"""Repository-aware RAG components (ingestion, chunking, embeddings, Qdrant store)."""

from backend.app.rag.chunker import CodeChunk, chunk_source_file
from backend.app.rag.embeddings import EmbeddingProvider, FastEmbedService
from backend.app.rag.ingestion import (
    IngestedFile,
    IngestionResult,
    discover_and_read_repository,
)
from backend.app.rag.vector_store import (
    CollectionStatus,
    QdrantCodeStore,
    StoredSearchHit,
)

__all__ = [
    "CodeChunk",
    "CollectionStatus",
    "EmbeddingProvider",
    "FastEmbedService",
    "IngestedFile",
    "IngestionResult",
    "QdrantCodeStore",
    "StoredSearchHit",
    "chunk_source_file",
    "discover_and_read_repository",
]
