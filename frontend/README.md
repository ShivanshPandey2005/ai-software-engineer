# Custom AI Software Engineer — Frontend

Modern dark developer workbench built with **Next.js 16**, **React**, **TypeScript**, **Tailwind CSS v4**, **shadcn/ui** primitives, and **Lucide React** icons. Connects to the local FastAPI backend (`backend/app`) backed by **Ollama** (`qwen2.5-coder-1.5b-ft:latest`) and **Qdrant + FastEmbed** repository RAG.

## Prerequisites

1. **Ollama** running locally with `qwen2.5-coder-1.5b-ft:latest` loaded:
   ```bash
   OLLAMA_MAX_LOADED_MODELS=1 ollama serve
   ```
2. **FastAPI Backend** running on `http://127.0.0.1:8000` (single worker recommended because embedded Qdrant uses a single-process storage lock):
   ```bash
   .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```

## Quick Start

```bash
cd frontend
cp -n .env.example .env.local
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

## Available Scripts

- `npm run dev` — Start Next.js development server
- `npm run build` — Build optimized production bundle
- `npm run start` — Serve production build (`next start`)
- `npm run lint` — Run ESLint (`eslint-config-next`)
- `npm run typecheck` — Run strict TypeScript typechecking (`tsc --noEmit`)

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `NEXT_PUBLIC_API_BASE_URL` | `http://127.0.0.1:8000` | Base URL for the FastAPI backend |
