"""Repository-aware RAG service combining ingestion, chunking, FastEmbed, Qdrant, and Ollama."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from pathlib import Path

from backend.app.config import Settings
from backend.app.core.exceptions import AppError
from backend.app.rag.chunker import CodeChunk, chunk_source_file
from backend.app.rag.embeddings import EmbeddingProvider
from backend.app.rag.ingestion import discover_and_read_repository
from backend.app.rag.vector_store import QdrantCodeStore, StoredSearchHit
from backend.app.schemas.requests import (
    RagAskRequest,
    RagIngestRequest,
    RagSearchRequest,
)
from backend.app.schemas.responses import (
    RagAskResponse,
    RagDeleteResponse,
    RagIngestResponse,
    RagSearchResponse,
    RagSourceCitation,
    RagStatusResponse,
)
from backend.app.services.coding_service import BASE_SYSTEM_PROMPT
from backend.app.services.ollama_service import OllamaService

logger = logging.getLogger("backend.rag.service")


def _slugify_repo_id(path: Path) -> str:
    raw = re.sub(r"[^A-Za-z0-9_.:-]+", "-", path.name.strip()).strip("-")
    return (raw or "repository")[:64]


def _format_embedding_input(chunk: CodeChunk) -> str:
    symbol_label = chunk.symbol or "module"
    return f"File: {chunk.file_path} | Language: {chunk.language} | Symbol: {symbol_label}\n{chunk.content}"


def _hit_to_citation(hit: StoredSearchHit) -> RagSourceCitation:
    return RagSourceCitation(
        score=hit.score,
        repo_id=hit.repo_id,
        file_path=hit.file_path,
        language=hit.language,
        symbol=hit.symbol,
        chunk_strategy=hit.chunk_strategy,
        start_line=hit.start_line,
        end_line=hit.end_line,
        content=hit.content,
    )


class RagService:
    """Coordinates repository ingestion, semantic retrieval, and grounded LLM QA."""

    def __init__(
        self,
        *,
        settings: Settings,
        embedder: EmbeddingProvider,
        store: QdrantCodeStore,
        ollama_service: OllamaService,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._store = store
        self._ollama = ollama_service
        self._write_lock = asyncio.Lock()

    def close(self) -> None:
        """Close vector store resources cleanly during shutdown."""
        self._store.close()

    def _run_ingestion_sync(
        self,
        *,
        repo_root: Path,
        repo_id: str,
        chunk_size: int,
        chunk_overlap: int,
        replace_existing: bool,
    ) -> RagIngestResponse:
        started = time.perf_counter()
        ingestion = discover_and_read_repository(
            repo_root,
            max_file_bytes=self._settings.rag_max_file_bytes,
            max_files=self._settings.rag_max_repo_files,
        )

        seen_hashes: set[str] = set()
        unique_chunks: list[CodeChunk] = []
        duplicate_chunks = 0

        for ingested_file in ingestion.files:
            file_chunks = chunk_source_file(
                ingested_file,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for chunk in file_chunks:
                if chunk.content_hash in seen_hashes:
                    duplicate_chunks += 1
                    continue
                seen_hashes.add(chunk.content_hash)
                unique_chunks.append(chunk)

        logger.info(
            "RAG ingest scan finished for repo=%s: files=%d chunks=%d duplicates=%d",
            repo_id,
            len(ingestion.files),
            len(unique_chunks),
            duplicate_chunks,
        )

        verified_dim = self._embedder.verify_dimension()
        if unique_chunks:
            embed_started = time.perf_counter()
            texts = [_format_embedding_input(chunk) for chunk in unique_chunks]
            vectors = self._embedder.embed_texts(texts)
            logger.info(
                "RAG embedded %d chunks for repo=%s in %.2fs",
                len(unique_chunks),
                repo_id,
                time.perf_counter() - embed_started,
            )
        else:
            vectors = []

        stored_count = self._store.upsert_chunks(
            repo_id=repo_id,
            chunks=unique_chunks,
            embeddings=vectors,
            vector_dim=verified_dim,
            replace_existing=replace_existing,
        )
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.info("RAG ingest complete for repo=%s: stored=%d elapsed_ms=%.2f", repo_id, stored_count, duration_ms)

        return RagIngestResponse(
            repo_id=repo_id,
            repo_path=ingestion.repo_root,
            collection_name=self._store.collection_name,
            embedding_model=self._embedder.model_name,
            embedding_dim=verified_dim,
            files_scanned=ingestion.files_scanned,
            files_indexed=len(ingestion.files),
            files_skipped=ingestion.files_skipped,
            skip_reasons=ingestion.skip_reasons,
            chunks_created=stored_count,
            duplicate_chunks_skipped=duplicate_chunks,
            duration_ms=duration_ms,
        )

    async def ingest_repository(self, request: RagIngestRequest) -> RagIngestResponse:
        """Validate path, ingest files, chunk code, embed locally, and upsert to Qdrant."""
        raw_path = Path(request.repo_path).expanduser()
        if not raw_path.exists() or not raw_path.is_dir():
            raise AppError(
                status_code=400,
                code="invalid_repo_path",
                message=f"Repository directory does not exist: '{request.repo_path}'.",
            )
        resolved = raw_path.resolve()
        repo_id = request.repo_id or _slugify_repo_id(resolved)
        chunk_size = request.chunk_size or self._settings.rag_chunk_size
        chunk_overlap = (
            self._settings.rag_chunk_overlap
            if request.chunk_overlap is None
            else request.chunk_overlap
        )
        if chunk_overlap >= chunk_size:
            raise AppError(
                status_code=422,
                code="invalid_chunk_config",
                message="chunk_overlap must be strictly smaller than chunk_size.",
            )

        async with self._write_lock:
            return await asyncio.to_thread(
                self._run_ingestion_sync,
                repo_root=resolved,
                repo_id=repo_id,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                replace_existing=request.replace_existing,
            )

    def _search_sync(
        self,
        *,
        query: str,
        top_k: int,
        repo_id: str | None,
        language: str | None,
    ) -> RagSearchResponse:
        started = time.perf_counter()
        verified_dim = self._embedder.verify_dimension()
        query_vec = self._embedder.embed_query(query)
        hits = self._store.search(
            query_vector=query_vec,
            top_k=top_k,
            repo_id=repo_id,
            language=language,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        citations = [_hit_to_citation(hit) for hit in hits]
        return RagSearchResponse(
            query=query,
            collection_name=self._store.collection_name,
            embedding_model=self._embedder.model_name,
            embedding_dim=verified_dim,
            total_results=len(citations),
            results=citations,
            latency_ms=latency_ms,
        )

    async def search_code(self, request: RagSearchRequest) -> RagSearchResponse:
        """Perform local semantic code retrieval without invoking Ollama."""
        if len(request.query) > self._settings.max_request_chars:
            raise AppError(
                status_code=422,
                code="payload_too_large",
                message=f"'query' exceeds limit of {self._settings.max_request_chars} characters.",
            )
        top_k = request.top_k or self._settings.rag_top_k
        return await asyncio.to_thread(
            self._search_sync,
            query=request.query,
            top_k=top_k,
            repo_id=request.repo_id,
            language=request.language,
        )

    def _build_grounded_context(self, sources: list[RagSourceCitation]) -> str:
        sections: list[str] = []
        used_chars = 0
        budget = self._settings.rag_max_context_chars
        for idx, src in enumerate(sources, start=1):
            sym_info = f" ({src.symbol})" if src.symbol else ""
            header = f"[{idx}] {src.file_path}:{src.start_line}-{src.end_line}{sym_info}"
            block = f"{header}\n```{src.language}\n{src.content}\n```"
            if sections and used_chars + len(block) > budget:
                break
            sections.append(block)
            used_chars += len(block) + 2
        return "\n\n".join(sections)

    async def ask_repository(self, request: RagAskRequest) -> RagAskResponse:
        """Retrieve relevant chunks and generate a grounded answer citing file paths and line numbers."""
        if len(request.question) > self._settings.max_request_chars:
            raise AppError(
                status_code=422,
                code="payload_too_large",
                message=f"'question' exceeds limit of {self._settings.max_request_chars} characters.",
            )
        top_k = request.top_k or self._settings.rag_top_k
        search_res = await asyncio.to_thread(
            self._search_sync,
            query=request.question,
            top_k=top_k,
            repo_id=request.repo_id,
            language=request.language,
        )
        if not search_res.results:
            return RagAskResponse(
                question=request.question,
                answer=(
                    "No indexed repository chunks matched this query. "
                    "Ingest a repository first via POST /api/v1/rag/ingest or refine your filters."
                ),
                grounded=False,
                model=None,
                sources=[],
                retrieval_latency_ms=search_res.latency_ms,
                metrics=None,
            )

        context_text = self._build_grounded_context(search_res.results)
        user_prompt = (
            "Answer the question based ONLY on the retrieved repository snippets below.\n"
            "Always cite exact file paths and line ranges (for example `auth/jwt.py:12-30`).\n"
            "If the snippets do not contain enough evidence to answer, say so explicitly.\n\n"
            f"### Retrieved Repository Snippets\n{context_text}\n\n"
            f"### Question\n{request.question}"
        )
        messages = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        llm_result = await self._ollama.chat(
            messages,
            temperature=request.temperature,
            model=request.model,
        )
        return RagAskResponse(
            question=request.question,
            answer=llm_result.content,
            grounded=True,
            model=llm_result.model,
            sources=search_res.results,
            retrieval_latency_ms=search_res.latency_ms,
            metrics=llm_result.metrics,
        )

    async def get_status(self) -> RagStatusResponse:
        """Inspect embedded Qdrant index and embedding model metadata."""
        status = await asyncio.to_thread(self._store.get_status)
        return RagStatusResponse(
            qdrant_mode=status.mode,
            storage_location=status.storage_location,
            collection_name=status.collection_name,
            collection_exists=status.collection_exists,
            embedding_model=self._embedder.model_name,
            vector_dimension=status.vector_dimension,
            points_count=status.points_count,
            indexed_repos=status.indexed_repos,
        )

    async def delete_repository(self, repo_id: str) -> RagDeleteResponse:
        """Remove all indexed chunks belonging to `repo_id`."""
        async with self._write_lock:
            await asyncio.to_thread(self._store.delete_repo, repo_id)
        return RagDeleteResponse(repo_id=repo_id, collection_name=self._store.collection_name)
