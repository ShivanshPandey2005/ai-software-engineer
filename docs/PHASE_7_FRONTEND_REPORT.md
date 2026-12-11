# Phase 7 Report — Complete AI Software Engineer Frontend

**Project:** Custom AI Software Engineer  
**Frontend Location:** `frontend/`  
**Backend Stack Connected:** FastAPI (`backend/app`), Ollama (`qwen2.5-coder-1.5b-ft:latest`), Embedded Qdrant + FastEmbed (`sentence-transformers/all-MiniLM-L6-v2`)  
**Status:** Implemented, linted, typechecked, production-built, and live-verified against the local FastAPI + Ollama + Qdrant stack.

---

## 1. Architecture & Technology Stack

The frontend is implemented in `frontend/` (with existing `frontend/.gitkeep` preserved) as a dark developer workbench built for local 8 GB Apple Silicon operation with zero external SaaS dependencies:

| Dependency | Version Spec (`frontend/package.json`) | Purpose |
| --- | --- | --- |
| `next` | `^16.5.0` | App Router UI (`16.5.0` Turbopack verified at build) |
| `react` / `react-dom` | `^19.3.1` | Client workbench state and rendering |
| `typescript` | `^5.9.0` | Strict static typing aligned with `eslint-config-next@^16.5.0` |
| `tailwindcss` / `@tailwindcss/postcss` | `^4.3.5` | CSS-first Tailwind v4 dark theme in `src/app/globals.css` |
| `lucide-react` | `^1.88.0` | Developer workspace iconography |
| `react-markdown` / `remark-gfm` | `^10.1.0` / `^4.0.1` | Markdown and GFM rendering for chat and explanations |
| `highlight.js` | `^11.11.1` | Lightweight `highlight.js/lib/core` syntax highlighting |
| `class-variance-authority`, `clsx`, `tailwind-merge`, `@radix-ui/react-slot` | `^0.7.1`, `^2.1.1`, `^3.7.3`, `^1.2.4` | `shadcn/ui`-style composable primitives |
| `eslint` / `eslint-config-next` | `^9.39.0` / `^16.5.0` | Next.js + React Hooks linting |

No files in `backend/`, `models/`, `data/`, `.venv/`, or `.venv-gguf/` were modified. Existing backend CORS settings (`http://127.0.0.1:3000` and `http://localhost:3000`) already allow direct browser requests to `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000`.

---

## 2. Implemented Files

### Configuration & Documentation
- `frontend/package.json` — Scripts (`dev`, `build`, `start`, `lint`, `typecheck`) and pinned dependencies.
- `frontend/tsconfig.json` — Strict TypeScript config with `@/*` path mapping.
- `frontend/next.config.ts` — Next.js configuration.
- `frontend/postcss.config.mjs` — `@tailwindcss/postcss` plugin config.
- `frontend/eslint.config.mjs` — `eslint-config-next/core-web-vitals` and `eslint-config-next/typescript`.
- `frontend/components.json` — `shadcn/ui` configuration (`new-york` style, `zinc` base color).
- `frontend/.env.example`, `frontend/.env.local` — `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000`.
- `frontend/.gitignore`, `frontend/README.md`.

### Application, Types & API Layer
- `frontend/src/app/globals.css` — Dark IDE palette (`#0b0e14` background, `#111622` cards, `#6366f1` accent) and `hljs` token classes.
- `frontend/src/app/layout.tsx` — Root HTML (`className="dark"`) and metadata.
- `frontend/src/app/page.tsx` — Entry page rendering `<WorkspaceShell />`.
- `frontend/src/types/api.ts` — TypeScript contracts matching `backend/app/schemas/requests.py` and `backend/app/schemas/responses.py`.
- `frontend/src/lib/api.ts` — Native `fetch` client (`apiClient`, `cache: "no-store"`) and `ApiClientError` parser for structured backend `ErrorEnvelope` responses across all endpoints.
- `frontend/src/lib/utils.ts` — `cn()`, `formatLatency()`, `SUPPORTED_LANGUAGES`, `TEST_FRAMEWORKS`.

### UI Primitives & Components
- `frontend/src/components/ui/`: `badge.tsx`, `button.tsx`, `card.tsx`, `input.tsx`, `select.tsx`, `textarea.tsx`.
- `frontend/src/components/workspace-shell.tsx` — Responsive sidebar navigation, mobile drawer toggle, periodic (`30s`) + manual system telemetry polling (`/health` and `/api/v1/rag/status`), and state coordination for sending code citations into Coding Studio.
- `frontend/src/components/status-bar.tsx` — Top status header showing Ollama availability (`configured_model`), RAG collection summary (`points_count` & `indexed_repos`), refresh trigger, and mobile nav button (`lg:hidden`).
- `frontend/src/components/chat-workspace.tsx` — Multi-turn chat via `POST /api/v1/chat`, browser `localStorage` persistence (`caise_chat_history_v1`, via `useSyncExternalStore`), quick prompts, temperature selector (`0.0`, `0.2`, `0.5`), Markdown rendering, and inference metrics.
- `frontend/src/components/coding-studio.tsx` — Controlled 4-mode workbench (`generate`, `debug`, `explain`, `tests`) hitting `/api/v1/generate`, `/api/v1/debug`, `/api/v1/explain`, and `/api/v1/tests`, with requirement tag management and cross-tab snippet forwarding.
- `frontend/src/components/rag-ask-panel.tsx` — Grounded Q&A (`POST /api/v1/rag/ask`) with repository, language, and `top_k` filters, grounding indicator badge, retrieval/inference telemetry, and expandable source citations.
- `frontend/src/components/rag-search-panel.tsx` — Semantic vector search (`POST /api/v1/rag/search`) with similarity score badges and snippet inspection.
- `frontend/src/components/repo-manager.tsx` — Local repository indexing (`POST /api/v1/rag/ingest`) with configurable `repo_path`, `repo_id`, `chunk_size`, `chunk_overlap`, and `replace_existing`, plus index deletion (`DELETE /api/v1/rag/repos/{repo_id}`).
- `frontend/src/components/citation-list.tsx` — Collapsible citation cards displaying `file_path:start_line-end_line`, `symbol`, `language`, `chunk_strategy`, similarity percentage, syntax-highlighted source code (`startLine` numbered), and **Explain / Debug / Tests** handoff buttons.
- `frontend/src/components/code-block.tsx`, `markdown-renderer.tsx`, `metrics-badges.tsx` — Shared syntax highlighting, GFM Markdown rendering, `MetricsBar`, and `ErrorBanner`.

---

## 3. Verification Results

All checks below were executed after the final frontend edit:

### Frontend Lint, Typecheck & Production Build
- `cd frontend && npm run lint` (`eslint .`) → **PASSED** (`exit code 0`, 0 errors, 0 warnings).
- `cd frontend && npm run typecheck` (`tsc --noEmit`) → **PASSED** (`exit code 0`).
- `cd frontend && npm run build` (`next build`, Next.js `16.5.0` Turbopack) → **PASSED** (`exit code 0`):
  - Compiled in `4.9s`
  - TypeScript verification in `3.3s`
  - Static page generation (`3/3`): `/` and `/_not-found`

### Live Full-Stack Smoke Verification
Verified with live `ollama serve` (`OLLAMA_MAX_LOADED_MODELS=1`), `uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`, and `next start -H 127.0.0.1 -p 3000` (all temporary test servers cleanly shut down afterward):
1. **Next.js SSR (`GET http://127.0.0.1:3000/`):** HTTP `200` (`45906` bytes rendered HTML containing UI shell & model labels).
2. **CORS Preflight (`OPTIONS http://127.0.0.1:8000/api/v1/chat`, `Origin: http://localhost:3000`):** HTTP `200`, `access-control-allow-origin: http://localhost:3000`.
3. **Health Telemetry (`GET /health`):** `ollama_reachable: true`, `model_available: true`, `configured_model: "qwen2.5-coder-1.5b-ft:latest"`.
4. **RAG Index Telemetry (`GET /api/v1/rag/status`):** `collection_exists: true`, `points_count: 887`, `indexed_repos: ["custom_software"]`, `embedding_model: "sentence-transformers/all-MiniLM-L6-v2"`, `vector_dimension: 384`.
5. **Live Chat Inference (`POST /api/v1/chat`, `temperature: 0.0`):** HTTP `200`, returned `"PHASE7_OK"` with `latency_ms: 2477.02`, `prompt_tokens: 40`, `completion_tokens: 5`, `tokens_per_second: 30.29`.

### Backend Regression Suite
- `.venv/bin/python -m pytest backend/tests -v` → **28 passed, 2 skipped, 1 warning in 0.58s** (the 2 skipped tests are opt-in live integration tests in `backend/tests/test_ollama_integration.py`).

---

## 4. Known Scope Boundaries & How to Run

### Known Scope Boundaries
- Responses use request/response JSON rather than SSE/WebSocket token streaming, matching the existing FastAPI routes.
- Chat history persists locally in browser `localStorage` (`caise_chat_history_v1`) rather than a server-side database.
- Browser-level automated click/screenshot E2E tests were not run; SSR HTML serving, CORS headers, build checks, and live FastAPI/Ollama/Qdrant JSON round-trips were verified directly.

### Local Startup Commands
1. **Ollama:**
   ```bash
   OLLAMA_MAX_LOADED_MODELS=1 ollama serve
   ```
2. **FastAPI Backend** (single worker for embedded Qdrant lock safety):
   ```bash
   .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
3. **Next.js Frontend:**
   ```bash
   cd frontend && npm run dev
   ```
   Open [http://localhost:3000](http://localhost:3000).
