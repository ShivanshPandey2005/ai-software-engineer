# FastAPI Backend — Custom AI Software Engineer (Phases 5–6)

Local Python 3.12 + FastAPI backend serving the fine-tuned `qwen2.5-coder-1.5b-ft:latest` GGUF (`Q4_K_M`) model via Ollama, augmented in Phase 6 with local Repository-Aware RAG using embedded persistent **Qdrant** and local ONNX **FastEmbed** (`sentence-transformers/all-MiniLM-L6-v2`) on Apple Silicon (`8 GB` unified memory).

---

## Architecture

```text
Next.js Frontend (future)
        |
        v
FastAPI Backend (`backend/app/main.py`)
   ├── CodingService + OllamaService (`HTTPX AsyncClient` + Semaphore) ──▶ Ollama (`qwen2.5-coder-1.5b-ft:latest`)
   └── RagService (`backend/app/rag/`)
         ├── Safe Ingestion & Guards (excludes `.git`, `node_modules`, `.venv`, `.env*`, keys, binaries)
         ├── Chunker (`python_ast` via stdlib `ast`, `regex_boundary` heuristics, `line_window` fallback)
         ├── FastEmbed (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim runtime-verified, batch=16)
         └── Embedded Persistent Qdrant (`qdrant_storage/`, COSINE)
```

- **Stateless Chat:** `/api/v1/chat` supports optional client-provided bounded `history`, without database persistence yet.
- **Zero External APIs & Zero Docker Requirement for Qdrant:** Both Ollama inference and FastEmbed ONNX embeddings run locally, and Qdrant defaults to embedded disk persistence in `qdrant_storage/` (`QDRANT_MODE=local`).
- **8 GB Memory Safety:** Uses a single shared `httpx.AsyncClient` and an `asyncio.Semaphore` (`OLLAMA_MAX_CONCURRENCY=1`) so inference runs sequentially, capped at `OLLAMA_NUM_CTX=4096`.

---

## Environment Setup & Installation

All backend dependencies are already part of the main project `.venv` ([requirements.txt](../requirements.txt)). **Do not use `.venv-gguf`** and **do not install global packages**.

```bash
# From the repository root:
source .venv/bin/activate

# If verifying backend packages independently:
python -m pip install -r backend/requirements.txt
cp backend/.env.example backend/.env  # optional; root `.env` is also loaded
```

---

## Configuration (Environment Variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `FASTAPI_HOST` | `127.0.0.1` | Bind host for Uvicorn |
| `FASTAPI_PORT` | `8000` | Bind port for Uvicorn |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama HTTP API base URL |
| `OLLAMA_MODEL` | `qwen2.5-coder-1.5b-ft:latest` | Target Ollama model tag |
| `OLLAMA_TIMEOUT_SECONDS` | `120.0` | Inference timeout |
| `OLLAMA_HEALTH_TIMEOUT_SECONDS` | `5.0` | `/api/tags` probe timeout |
| `OLLAMA_TEMPERATURE` | `0.2` | Default sampling temperature for coding tasks |
| `OLLAMA_NUM_CTX` | `4096` | Context window sent to Ollama |
| `OLLAMA_NUM_PREDICT` | `2048` | Max generated completion tokens |
| `OLLAMA_MAX_CONCURRENCY` | `1` | Max simultaneous inference requests |
| `LLM_PROVIDER` | `auto` | `auto` uses OpenAI-compatible cloud API when `LLM_API_KEY` is set, else local Ollama |
| `LLM_API_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible cloud base URL (Groq / Gemini / OpenRouter) |
| `LLM_API_KEY` | *(unset)* | Optional bearer key for 24/7 cloud hosting (leave unset locally to use Ollama) |
| `LLM_MODEL` | *(unset -> `OLLAMA_MODEL`)* | Cloud model identifier (e.g. `llama-3.3-70b-versatile` or `gemini-2.5-flash`) |
| `MAX_REQUEST_CHARS` | `16000` | Max input characters for `message` / `prompt` / `code` |
| `MAX_HISTORY_MESSAGES` | `12` | Max optional chat history entries |
| `MAX_HISTORY_TOTAL_CHARS` | `12000` | Max combined chat history length |
| `QDRANT_MODE` | `local` | `local` for embedded disk Qdrant or `remote` for HTTP Qdrant |
| `QDRANT_STORAGE_PATH` | `qdrant_storage` | Persistent directory for embedded Qdrant |
| `QDRANT_COLLECTION_REPO` | `code_repositories` | Qdrant collection storing code chunk vectors |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Local FastEmbed model (`dim=384`, runtime-verified) |
| `EMBEDDING_BATCH_SIZE` | `16` | Conservative embedding batch size for `8 GB` RAM |
| `RAG_TOP_K` | `5` | Default top-k chunks retrieved per query |
| `RAG_CHUNK_SIZE` | `1000` | Target chunk size in characters |
| `RAG_CHUNK_OVERLAP` | `150` | Overlapping characters between split line windows |
| `RAG_MAX_FILE_BYTES` | `512000` | Maximum source file size ingested |
| `RAG_MAX_CONTEXT_CHARS` | `6000` | Maximum retrieved snippet characters passed to Ollama |

---

## Running Locally

### 1. Start Ollama (8 GB Unified Memory Flags)
*(Ensure no `mlx_lm` training or evaluation jobs are running simultaneously.)*

```bash
OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
```

Verify the fine-tuned model is registered:

```bash
ollama list
```

### 2. Start FastAPI Server (from Repository Root)

```bash
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI Swagger docs are available at `http://127.0.0.1:8000/docs`.

---

## API Endpoints & `curl` Examples

### `GET /health`
```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
```

### `POST /api/v1/chat`
```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain Python decorators", "conversation_id": "demo-1"}' | python3 -m json.tool
```

### `POST /api/v1/generate`
```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Create a Python binary search function",
    "language": "python",
    "requirements": ["Include type hints", "Add docstring"]
  }' | python3 -m json.tool
```

### `POST /api/v1/debug`
```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/debug \
  -H "Content-Type: application/json" \
  -d '{
    "code": "def add(a, b): return a-b",
    "language": "python",
    "error_message": "Expected addition but subtraction is performed"
  }' | python3 -m json.tool
```

### `POST /api/v1/explain`
```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/explain \
  -H "Content-Type: application/json" \
  -d '{
    "code": "def square(n): return n*n",
    "language": "python",
    "detail_level": "medium"
  }' | python3 -m json.tool
```

### `POST /api/v1/tests`
```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/tests \
  -H "Content-Type: application/json" \
  -d '{
    "code": "def add(a, b): return a+b",
    "language": "python",
    "framework": "pytest"
  }' | python3 -m json.tool
```

### Repository-Aware RAG Endpoints (`Phase 6`)

```bash
# 1. Ingest local repository
curl -s -X POST http://127.0.0.1:8000/api/v1/rag/ingest \
  -H "Content-Type: application/json" \
  -d '{"repo_path": ".", "repo_id": "custom_software"}' | python3 -m json.tool

# 2. Semantic search (local Qdrant + FastEmbed, no LLM call)
curl -s -X POST http://127.0.0.1:8000/api/v1/rag/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Where is Ollama health check implemented?", "top_k": 5}' | python3 -m json.tool

# 3. Grounded question answering (retrieves snippets + cites file_path:start_line-end_line via Ollama)
curl -s -X POST http://127.0.0.1:8000/api/v1/rag/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Where is Ollama connectivity checked?", "repo_id": "custom_software", "top_k": 5}' | python3 -m json.tool

# 4. Inspect Qdrant collection status
curl -s http://127.0.0.1:8000/api/v1/rag/status | python3 -m json.tool
```

---

## Testing

### Unit Tests (No Running Ollama Required)
All Ollama HTTP calls are mocked using `httpx.MockTransport`, and optional live tests skip automatically:

```bash
.venv/bin/python -m pytest backend/tests -v
```

### Optional Live Ollama Integration Test
Requires Ollama serving `qwen2.5-coder-1.5b-ft:latest` at `OLLAMA_BASE_URL`:

```bash
RUN_OLLAMA_INTEGRATION=1 .venv/bin/python -m pytest backend/tests/test_ollama_integration.py -m integration -v
```

---

## Troubleshooting

- **`503 ollama_unavailable` or `/health` shows `ollama_reachable: false`:** Start `ollama serve` using the 8 GB flags above and verify `curl http://127.0.0.1:11434/api/tags` returns JSON.
- **`/health` shows `model_available: false`:** Run `ollama list` and confirm `qwen2.5-coder-1.5b-ft:latest` exists (or re-register via `ollama create qwen2.5-coder-1.5b-ft -f ollama/Modelfile.ft`).
- **`504 ollama_timeout`:** Heavy background apps on `8 GB` RAM can slow first cold model load; close browsers/containers or raise `OLLAMA_TIMEOUT_SECONDS`.
- **`ModuleNotFoundError: No module named 'backend'`:** Run `uvicorn` and `pytest` from the repository root (`/Users/.../custom_software`) using `.venv/bin/python`.
