# Phase 6 Report — Repository-Aware RAG System

**Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (`Qdrant/all-MiniLM-L6-v2-onnx`, `384`-dim runtime-verified locally via FastEmbed)  
**Vector Store:** Embedded Persistent Qdrant (`qdrant_storage/`, `code_repositories` collection, Cosine distance, `4.2 MB`)  
**Inference Model:** `qwen2.5-coder-1.5b-ft:latest` via Ollama (`http://127.0.0.1:11434`, `num_ctx=4096`, `OLLAMA_MAX_LOADED_MODELS=1`)  
**Status:** **PHASE 6 COMPLETE — UNIT TESTS, EMBEDDED QDRANT, REAL FASTEMBED & LIVE OLLAMA INTEGRATION VERIFIED**

---

## 1. Files Created & Updated

No existing model weights (`models/base/`, `models/adapters/`, `models/quantized/`), pipeline scripts, or `.venv-gguf` were modified. All env/config files were updated consistently to use `sentence-transformers/all-MiniLM-L6-v2` and embedded persistent Qdrant:

- **Environment & Configuration Sync:**
  - [.env](file:///Users/shivanshpandey/Downloads/custom_software/.env), [.env.example](file:///Users/shivanshpandey/Downloads/custom_software/.env.example), [backend/.env.example](file:///Users/shivanshpandey/Downloads/custom_software/backend/.env.example)
  - [config.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/config.py) (`qdrant_mode="local"`, `qdrant_storage_path="qdrant_storage"`, `qdrant_collection_repo="code_repositories"`, `embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"`, `embedding_batch_size=16`, `rag_chunk_size=1000`, `rag_chunk_overlap=150`, `rag_max_file_bytes=512000`, `rag_max_context_chars=6000`)
  - [backend/requirements.txt](file:///Users/shivanshpandey/Downloads/custom_software/backend/requirements.txt) & [backend/README.md](file:///Users/shivanshpandey/Downloads/custom_software/backend/README.md)
- **RAG Modules (`backend/app/rag/`):**
  - [rag/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/rag/__init__.py)
  - [ingestion.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/rag/ingestion.py) — Safe recursive discovery (zero code execution), symlink traversal guard, `.gitignore` rules, mandatory directory/binary/artifact ignores (`.git`, `node_modules`, `.venv`, `venv`, `__pycache__`, `dist`, `build`, `.next`, `coverage`, `models`, `qdrant_storage`, `.gguf`/`.safetensors`, binary control/NUL check, safe UTF-8 decoding), and strict secret blocks (`.env`, `.env.*`, key/cert extensions, `*credentials*`, `*secret*`, PEM/SSH/PGP private key & provider token headers)
  - [chunker.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/rag/chunker.py) — Line-preserving chunker (`~1000` char chunks, `~150` char overlap, SHA-256 deduplication):
    - **Python:** stdlib `ast.parse()` (`chunk_strategy="python_ast"`), preserving functions, decorators, classes, and `Class.method` symbols with exact `start_line`/`end_line`.
    - **JS, TS, TSX, JSX, Java, C++, C, Go, Rust, SQL, HTML, CSS, JSON, Markdown, YAML:** deterministic regex/indentation declaration boundaries (`chunk_strategy="regex_boundary"` — **not** claimed as AST parsing).
    - **Unsupported / Fallback Text:** line-window fallback (`chunk_strategy="line_window"`).
  - [embeddings.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/rag/embeddings.py) (`FastEmbedService`) — Local batch ONNX encoding (`batch_size=16`), runtime dimension probing (`verify_dimension()`), empty-input & exception handling.
  - [vector_store.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/rag/vector_store.py) (`QdrantCodeStore`) — Embedded persistent `QdrantClient(path=...)` using `qdrant-client 1.20.0` `query_points()` API, runtime vector-dimension mismatch checks (`409`), deterministic UUIDv5 point IDs, idempotent `replace_existing` repo deletes via `FilterSelector`.
- **Service, Schemas & Routes:**
  - [rag_service.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/services/rag_service.py) (`RagService`)
  - [requests.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/schemas/requests.py), [responses.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/schemas/responses.py), [schemas/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/schemas/__init__.py)
  - [rag.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/routes/rag.py) (`POST /api/v1/rag/ingest`, `POST /api/v1/rag/search`, `POST /api/v1/rag/ask`, `GET /api/v1/rag/status`, `DELETE /api/v1/rag/repos/{repo_id}`)
  - [api/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/__init__.py), [routes/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/routes/__init__.py), [dependencies.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/dependencies.py), [services/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/services/__init__.py), [main.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/main.py)
- **Tests:**
  - [test_rag.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/test_rag.py) (unit tests for security filtering, 16-language chunking, FastEmbed runtime dim probing, embedded Qdrant persistence, and RAG HTTP endpoints)
  - [test_ollama_integration.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/test_ollama_integration.py) (added live `test_live_rag_ingest_search_and_ask_with_real_fastembed_and_ollama`)

---

## 2. Automated Lint & Test Verification Results

| Command | Scope | Result |
| --- | --- | --- |
| `.venv/bin/python -m ruff check backend/` | Lint + typing rules across `backend/` | **All checks passed (`0` errors)** |
| `.venv/bin/python -m pytest backend/tests -v` | All mocked Phase 5 + Phase 6 unit tests (no Ollama/ONNX required) | **`28 passed, 2 skipped` in `0.41 s`** |
| `RUN_OLLAMA_INTEGRATION=1 .venv/bin/python -m pytest backend/tests/test_ollama_integration.py -m integration -v` | Live Phase 5 endpoints + live FastEmbed (`384`-dim) + embedded Qdrant + Ollama RAG round-trip | **`2 passed` in `30.07 s`** |
| `.venv/bin/python -m pytest tests/test_pipeline_scripts.py -k "not prepare_dataset_end_to_end" -q` | Fast pipeline config/CLI/validator check after `.env` update | **`7 passed, 1 deselected` in `2.13 s`** |

---

## 3. Live End-to-End Verification Against Local Repository

Executed live over Uvicorn (`http://127.0.0.1:8000`) + Ollama (`qwen2.5-coder-1.5b-ft:latest`) indexing this workspace (`repo_path="."`, `repo_id="custom_software"`):

1. **`POST /api/v1/rag/ingest`:**
   - **Verified Embedding Model & Dim:** `sentence-transformers/all-MiniLM-L6-v2` (`embedding_dim=384`).
   - **Discovery & Exclusions:** `files_scanned=94`, `files_indexed=64`, `files_skipped=30` (`sensitive_file=3`, `unsupported_extension=19`, `secret_material=1`, `gitignore=7`), **`chunks_created=887`**, `duplicate_chunks_skipped=7`, duration `23,569.64 ms`.
   - Zero `.env`, private key, binary, `models/`, or `.venv/` files were indexed (verified via adversarial query for `.env` keys returning zero `.env` paths).
2. **`GET /api/v1/rag/status`:**
   - `qdrant_mode="local"`, `storage_location=".../qdrant_storage"` (`4.2 MB` on disk), `collection_exists=true`, `vector_dimension=384`, `points_count=887`, `indexed_repos=["custom_software"]`.
3. **`POST /api/v1/rag/search` (`"Where is Ollama connectivity checked with check_health?"`):**
   - **Latency:** **`14.8 ms`**, returned `5` chunks cleanly led by `backend/app/api/routes/health.py:13-29` (`health_check`, `score=0.7026`) and `backend/app/services/ollama_service.py:84-105` (`OllamaService.check_health`, `score=0.6932`).
4. **`POST /api/v1/rag/ask` (`"Where is Ollama connectivity and model availability checked in this repository? Cite exact file paths and line numbers."`):**
   - **Retrieval Latency:** **`11.57 ms`**, **Ollama Generation:** `8,513.49 ms` (`361` prompt / `183` completion tokens, **`32.41 tok/s`**), `grounded=true`.
   - **Citations Returned:** Accurately cited retrieved file paths and exact line ranges (`backend/app/services/ollama_service.py:25-32`, `docs/CONVERSION_AND_OLLAMA_REPORT.md:149-151`, `docs/GGUF_OLLAMA_COMPATIBILITY_REPORT.md:19-20`).

---

## 4. Honest Observations & Limitations

1. **Markdown Docs Can Outrank Code on Broad Prose Queries:** When querying `/api/v1/rag/ask` without `language="python"` and with small `top_k=3`, repository Markdown audit reports (`docs/*.md`) matched broad prose phrases closely alongside `OllamaHealthResult`. Passing `"language": "python"` or `"top_k": 5` keeps retrieval tightly focused on implementation files (as verified in the `/rag/search` run hitting `health.py` and `ollama_service.py`).
2. **Parser Scope:** Only Python uses stdlib `ast.parse()`; the other `15` supported languages use regex/indentation boundary chunking (`regex_boundary`) rather than full language-specific AST parsers (`tree-sitter`).
3. **Literal Test Fixtures Triggering Secret Material Filter:** `secret_material: 1` skipped one repo source file whose literal test/regex signature matched PEM private key markers—expected conservative behavior when scanning a repo that itself defines secret detection fixtures.
4. **Embedded Qdrant Single-Process Lock:** `QdrantCodeStore(mode="local")` uses local file locks in `qdrant_storage/`, so only one Uvicorn worker (`--workers 1`, matching `8 GB` RAM policy) should mount `qdrant_storage/` at a time.
