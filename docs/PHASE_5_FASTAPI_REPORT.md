# Phase 5 Report — FastAPI Backend Implementation

**Target Ollama Model:** `qwen2.5-coder-1.5b-ft:latest` (`http://127.0.0.1:11434`)  
**Runtime Environment:** Existing main `.venv` (`Python 3.12.15`, `FastAPI 0.165.2`, `Pydantic 2.14.4`, `pydantic-settings 2.16.4`, `HTTPX 0.29.0`, `Uvicorn 0.55.0`)  
**Target Hardware:** Apple A18 Pro (`arm64`, `8.0 GB` unified memory)  
**Status:** **PHASE 5 COMPLETE — ALL 8 ACCEPTANCE CRITERIA VERIFIED LIVE**

---

## 1. Files Created

No existing repository files were deleted, no MLX base/adapter/GGUF weights were altered, and `.venv-gguf` was left untouched (`backend/requirements.txt` mirrors packages already satisfied in `.venv`). Existing `.gitkeep` markers and `backend/app/rag/` were preserved.

- **Core App & Config:**
  - [backend/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/__init__.py)
  - [backend/app/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/__init__.py)
  - [config.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/config.py) — Pydantic Settings loading `.env` / `backend/.env` (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_MAX_CONCURRENCY=1`, `OLLAMA_NUM_CTX=4096`, `OLLAMA_TEMPERATURE=0.2`)
  - [dependencies.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/dependencies.py) — `Annotated` FastAPI dependencies reading shared instances from `app.state`
  - [main.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/main.py) — `create_app()` factory, `lifespan` single-client setup/teardown, localhost CORS, unified JSON error handlers (`AppError`, `RequestValidationError` via `jsonable_encoder`, `500`)
- **Core Exceptions & Logging:**
  - [core/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/core/__init__.py)
  - [exceptions.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/core/exceptions.py) (`AppError`, `503 OllamaUnavailableError`, `504 OllamaTimeoutError`, `502 OllamaUpstreamError`, `502 OllamaInvalidResponseError`)
  - [logging.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/core/logging.py)
- **Schemas (Pydantic v2):**
  - [schemas/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/schemas/__init__.py)
  - [requests.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/schemas/requests.py) (non-empty stripped text checks, max char caps, validated language allowlist + aliases + `"generic"`, validated `user`/`assistant` history roles, `detail_level`, test `framework`)
  - [responses.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/schemas/responses.py) (`HealthResponse`, `ChatResponse`, `GenerateResponse`, `DebugResponse`, `ExplainResponse`, `TestsResponse`, `InferenceMetrics`, `ErrorResponse`)
- **Services:**
  - [services/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/services/__init__.py)
  - [ollama_service.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/services/ollama_service.py) — single reusable `httpx.AsyncClient`, `asyncio.Semaphore` sequential concurrency limit, `/api/tags` model check with `:latest` normalization, non-streaming `/api/chat`, honest token/latency capture
  - [coding_service.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/services/coding_service.py) — task prompts & structured parsing (`### Corrected Code` section preference, non-bug-assuming debug prompt, test function fallback extraction)
- **API Routes:**
  - [api/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/__init__.py)
  - [routes/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/routes/__init__.py)
  - [health.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/routes/health.py) (`GET /health`)
  - [chat.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/routes/chat.py) (`POST /api/v1/chat`)
  - [generate.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/routes/generate.py) (`POST /api/v1/generate`)
  - [debug.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/routes/debug.py) (`POST /api/v1/debug`)
  - [explain.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/routes/explain.py) (`POST /api/v1/explain`)
  - [tests.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/app/api/routes/tests.py) (`POST /api/v1/tests`)
- **Tests, Packaging & Docs:**
  - [conftest.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/conftest.py), [backend/tests/\_\_init\_\_.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/__init__.py)
  - [test_health.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/test_health.py), [test_chat.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/test_chat.py), [test_generate.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/test_generate.py), [test_debug.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/test_debug.py), [test_explain.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/test_explain.py), [test_unit_tests.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/test_unit_tests.py)
  - [test_ollama_integration.py](file:///Users/shivanshpandey/Downloads/custom_software/backend/tests/test_ollama_integration.py) (optional `@pytest.mark.integration`)
  - [backend/requirements.txt](file:///Users/shivanshpandey/Downloads/custom_software/backend/requirements.txt), [backend/.env.example](file:///Users/shivanshpandey/Downloads/custom_software/backend/.env.example), [backend/README.md](file:///Users/shivanshpandey/Downloads/custom_software/backend/README.md)

---

## 2. Implemented Architecture

```text
Next.js Frontend (future)
        |
        v
FastAPI App (`backend.app.main:app`, Uvicorn on 127.0.0.1:8000)
        |
        v
CodingService (prompt builders + structured output extractors)
        |
        v
OllamaService (1 shared HTTPX AsyncClient + Semaphore(1) + error mapping)
        |
        v
Ollama HTTP API (`http://127.0.0.1:11434`, /api/tags & /api/chat)
        |
        v
qwen2.5-coder-1.5b-ft:latest (`Q4_K_M`, `num_ctx=4096`)
```

---

## 3. Automated Test & Lint Results

Executed using `.venv/bin/python`:

| Check / Command | Scope | Result | Notes |
| --- | --- | --- | --- |
| `.venv/bin/python -m ruff check backend/` | Lint + typing style across `backend/` | **PASSED (`0` errors)** | Verified after final edit |
| `.venv/bin/python -m pytest backend/tests -v` | Mocked `TestClient` + `MockTransport` unit suite (Ollama **stopped**) | **`23 passed, 1 skipped` in `0.29 s`** | Live `test_ollama_integration.py` skipped cleanly; covers `/health`, `/docs`, all 5 endpoints, `422`/`502`/`503`/`504`, `history` role validation, `"generic"` language, `concurrency=1` semaphore |
| `.venv/bin/python -m pytest tests/test_pipeline_scripts.py -v` | Existing dataset/LoRA/eval pipeline tests | **`8 passed` in `116.98 s`** | Zero regression in existing ML pipeline |
| `RUN_OLLAMA_INTEGRATION=1 .venv/bin/python -m pytest backend/tests/test_ollama_integration.py -m integration -v` | Optional live integration against local Ollama (`qwen2.5-coder-1.5b-ft:latest`) | **`1 passed` in `23.00 s`** | Verified after final edit with `OLLAMA_MAX_LOADED_MODELS=1` |

---

## 4. Live FastAPI + Ollama Verification Results

Executed live against `.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` (with Ollama stopped first, then with `OLLAMA_MAX_LOADED_MODELS=1 ollama serve`):

### 4.1 Health, Docs & Offline Degradation Checks
- **`GET /health` (Ollama stopped):** HTTP `200`, `status="degraded"`, `api_status="ok"`, `ollama_reachable=false`, `model_available=false`.
- **`POST /api/v1/chat` (Ollama stopped):** HTTP `503`, `success=false`, `error.code="ollama_unavailable"`.
- **`GET /health` (Ollama running):** HTTP `200`, `status="ok"`, `api_status="ok"`, `ollama_reachable=true`, `configured_model="qwen2.5-coder-1.5b-ft:latest"`, `model_available=true`.
- **`GET /docs`:** HTTP `200` (OpenAPI Swagger UI accessible).
- **`ollama ps` during serving:** Only `1` model loaded (`qwen2.5-coder-1.5b-ft:latest`, `1.2 GB`, `100% GPU`, `4096` context, `llamacpp`).

### 4.2 Live Endpoint Performance & Outputs (All Sequential, `num_ctx=4096`, `temperature=0.2`)
| Endpoint | HTTP | Latency (ms) | Prompt / Gen Tokens | Throughput (tok/s) | Verified Output Highlights |
| --- | ---: | ---: | --- | ---: | --- |
| `POST /api/v1/chat` | `200` | `11,611.57` | `40` / `330` | `33.34` | Returned `conversation_id="phase5-live"`, decorator explanation + working `log_execution_time` & `add_prefix` examples |
| `POST /api/v1/generate` | `200` | `7,575.42` | `82` / `229` | `31.33` | Extracted typed `binary_search(arr: list[int], target: int) -> int` with docstring into `code` |
| `POST /api/v1/debug` | `200` | `4,455.08` | `128` / `123` | `30.74` | `bug_detected=true`, correctly extracted `corrected_code="def add(a, b): return a + b"` from `### Corrected Code` |
| `POST /api/v1/explain` | `200` | `6,031.32` | `81` / `177` | `30.53` | Clear explanation plus `O(1)` time and `O(1)` space complexity extracted into `complexity` |
| `POST /api/v1/tests` | `200` | `6,584.21` | `82` / `207` | `32.67` | Generated `pytest` suite covering normal, `inf`/`-inf` boundary, and `TypeError` cases; `covered_cases` extracted `3` test functions |

---

## 5. Known Limitations

1. **Stateless Chat in Phase 5:** `/api/v1/chat` validates and forwards optional client-supplied `history` (`<= 12` turns / `12,000` chars) and echoes/generates `conversation_id`, without SQLite or vector persistence yet (deferred by design to future phases).
2. **Sequential Concurrency Default (`8 GB` Constraint):** `OLLAMA_MAX_CONCURRENCY=1` serializes Ollama inference calls to avoid OOM/swap contention on `8 GB` unified memory.
3. **Non-Streaming Responses:** `stream=false` only in Phase 5 (SSE streaming deferred to Phase 10 frontend integration).
4. **1.5B `Q4_K_M` Model Prose Quality:** While `POST /api/v1/debug` identified `a - b` vs `a + b` and produced the right `corrected_code`, the fine-tuned 1.5B model hallucinated a false Python explanation sentence claiming `-` has higher precedence than `+` and modifies `a` in place (an underlying Run 1 1.5B model limitation).
5. **Minor Test Warning:** FastAPI's `TestClient` emits `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead`.

---

## 6. Exact Commands to Run Backend & Tests

```bash
# 1. Start Ollama cleanly on 8 GB unified memory
OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve

# 2. Start FastAPI backend from repository root (in a second terminal)
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 3. Run unit tests (no Ollama server required)
.venv/bin/python -m pytest backend/tests -v

# 4. Run optional live integration tests (with Ollama running)
RUN_OLLAMA_INTEGRATION=1 .venv/bin/python -m pytest backend/tests/test_ollama_integration.py -m integration -v
```
