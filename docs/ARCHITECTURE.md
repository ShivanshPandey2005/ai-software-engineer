# CUSTOM AI SOFTWARE ENGINEER — System Architecture

> **Status:** Foundation & ML Training/Evaluation Pipeline (Phases 1–8 scripts ready; Phases 9–11 serving/RAG/UI specified below and scaffolded in folder layout).

---

## 1. Executive Summary

**CUSTOM AI SOFTWARE ENGINEER** is a 100% local, privacy-preserving coding assistant built by fine-tuning **`Qwen/Qwen2.5-Coder-1.5B-Instruct`** with **LoRA / QLoRA parameter-efficient fine-tuning on Apple Silicon (`mlx-lm`)**, serving both the untouched base model and the fine-tuned model through **Ollama + FastAPI**, augmenting responses with **Qdrant + local ONNX embeddings (FastEmbed)** for repository and document RAG, and exposing all workflows in a **Next.js (TypeScript, Tailwind CSS, shadcn/ui)** web workspace.

### Core Engineering Principles
1. **Real Weight Updates, Not Prompt Wrapping:** LoRA adapter matrices ($A \in \mathbb{R}^{r \times d_{in}}$, $B \in \mathbb{R}^{d_{out} \times r}$) attached to attention projections are trained via backpropagation on Apple Metal using `mlx-lm`.
2. **Base Model Immutability:** The downloaded Hugging Face model and converted 4-bit MLX base directory in `models/base/` are never mutated in place. Fine-tuning writes only lightweight adapter checkpoints to `models/adapters/<run_id>/`.
3. **Zero Paid APIs & Zero CUDA:** No OpenAI, Gemini, Anthropic, CUDA, or `bitsandbytes` dependencies exist anywhere in the stack.
4. **Honest Observability:** Training loss curves, validation perplexity, token throughput, and evaluation scores are captured directly from actual command runs and never fabricated.
5. **Non-Destructive Pipeline Guards:** Scripts refuse to overwrite existing datasets, checkpoints, or model directories unless explicitly requested (`--force`).

---

## 2. Inspected Hardware Reality & Unified Memory Engineering

### 2.1 Observed Environment vs. Target Specification

Initial inspection of this workstation (`2026-12-06`) observed important differences from the initial hardware assumption:

| Property | Stated Assumption | Observed on This Machine | Engineering Action Taken |
| :--- | :--- | :--- | :--- |
| **Apple Silicon Chip** | MacBook M2 | **Apple A18 Pro** (`arm64`, 6 physical/logical cores) | Uses native `arm64` MLX Metal kernels (compatible across M1/M2/M3/M4/A-series). |
| **Unified Memory (RAM)** | 16 GB | **8 GB** (`8,589,934,592` bytes) | Added dual memory profiles (`MEMORY_PROFILE=8gb` default vs `16gb`) so training never OOMs on 8 GB while scaling up on 16 GB. |
| **Operating System** | macOS | **macOS 26.7.1** (`Darwin 25.6.0`, Apple clang 21.0.0) | Satisfies `mlx` minimum **macOS >= 14.0** requirement on Apple Silicon. |
| **Python Interpreter** | Python 3.11 | `/usr/bin/python3` is **3.9.6**; `python3.11` not installed; Homebrew **`/opt/homebrew/bin/python3.12` (3.12.15)** IS installed | Target Python `>=3.11,<3.13` (required by modern `mlx-lm`); recommend `.venv` via `python3.12` (or `brew install python@3.11`). System 3.9.6 is excluded. |
| **Disk Space** | — | **53.45 GiB available** (`228 GiB` total) | Chosen compact 1.5B model + 4-bit MLX + Q4_K_M GGUF + ONNX FastEmbed (~15–18 GB peak during conversion if intermediates are kept; ~12 GB steady-state). |
| **Container & JS Runtime** | Docker, Node.js | **Docker 29.8.2 (OrbStack)**, **Node v26.4.0**, **npm** | Ready for Qdrant container and Next.js frontend. |
| **Ollama** | Installed | **Not installed yet** | Documented installation check (`brew install ollama` / Ollama app) prior to Phase 9. |

### 2.2 Unified Memory Budget Analysis (8 GB vs. 16 GB)

On Apple Silicon, CPU and GPU share a single physical unified memory pool, and macOS reserves ~2.0–2.5 GB for the OS, window server, and background daemons. Exceeding ~5.5 GB active allocation on an 8 GB Mac triggers compressed swap and severe slowdowns.

| Component | 16-bit Full Fine-Tune | 4-bit MLX QLoRA (`8gb` Profile) | 4-bit MLX QLoRA (`16gb` Profile) |
| :--- | :--- | :--- | :--- |
| Frozen Base Weights (`Qwen2.5-Coder-1.5B`) | ~3.1 GB | **~0.95 GB** | **~0.95 GB** |
| LoRA Trainable Weights + AdamW States | ~12.4 GB (full) | **~0.08 GB** (`rank=8, 8 layers`) | **~0.16 GB** (`rank=16, 16 layers`) |
| Activations + KV/Graph Buffer (`grad_checkpoint=true`) | >8 GB | **~0.8–1.5 GB** (`batch=1, seq=512`) | **~2.5–4.0 GB** (`batch=2, seq=2048`) |
| **Estimated Peak MLX Memory** | **>20 GB (OOM)** | **~2.0–2.8 GB (Safe on 8 GB)** | **~4.0–5.5 GB (Fast on 16 GB)** |

**Why `max_seq_length=512` on 8 GB + `grad_accumulation_steps=4` + `grad_checkpoint=true`?**
- **Initial `max_seq_length=512`:** Halves attention/KV activation buffers compared to `1024` while fitting 100% of our starter dataset (`max=1,484` chars / ~350–430 tokens) without truncation. Can be raised via `.env` (`LORA_MAX_SEQ_LENGTH=1024`) only if longer multi-file prompts are added and memory telemetry stays safe.
- **4-bit quantization (`group_size=64`)** shrinks frozen weights by ~3.2x while retaining `bf16`/`fp16` precision in the trainable LoRA adapter branches.
- **`batch_size=1` + `grad_accumulation_steps=4`** gives an effective batch size of `4` for stable gradient updates while keeping activation memory at batch-1 levels.
- **`grad_checkpoint=true`** trades slight recomputation compute for sharp activation memory reduction across transformer blocks.
- **`mask_prompt=true`** ensures cross-entropy loss is computed exclusively on assistant completion tokens rather than wasting gradient capacity memorizing system/user prompt scaffolding.
- **Strict Phase Isolation:** On 8 GB unified memory, model conversion/training, MLX evaluation, and Ollama/Qdrant inference must never execute concurrently. `train_lora.py`, `evaluate_models.py`, and `convert_model.py` enforce a pre-flight `ps` conflict check against active `ollama`, `mlx_lm`, and `qdrant` processes.

---

## 3. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline Fine-Tuning & Packaging Pipeline (Phases 1-9)"]
        RAW["Raw Coding Datasets<br/>(data/raw/*.jsonl)"] --> PREP["prepare_dataset.py<br/>Schema + Dedupe + Anti-Leakage Split"]
        PREP --> PROC["Processed JSONL<br/>(train / valid / test)"]
        HF["HuggingFace Hub<br/>Qwen/Qwen2.5-Coder-1.5B-Instruct"] --> CONV["convert_model.py<br/>python -m mlx_lm convert (4-bit)"]
        CONV --> BASE["Preserved MLX Base Model<br/>models/base/ (Immutable)"]
        PROC --> TRAIN["train_lora.py<br/>python -m mlx_lm lora + Metrics Logger"]
        BASE --> TRAIN
        TRAIN --> ADAPTER["LoRA Adapters & Checkpoints<br/>models/adapters/"]
        TRAIN --> TLOG["Training Loss Logs<br/>logs/training/"]
        BASE --> EVAL["evaluate_models.py<br/>Deterministic Base vs FT Comparison"]
        ADAPTER --> EVAL
        PROC --> EVAL
        EVAL --> ELOG["Comparison Reports<br/>logs/eval/"]
        BASE --> FUSE["Phase 9: python -m mlx_lm fuse --dequantize<br/>+ llama.cpp GGUF (Q4_K_M)"]
        ADAPTER --> FUSE
        FUSE --> OLLAMA_MOD["Ollama Modelfiles<br/>(base tag & ft tag)"]
    end

    subgraph Runtime["Online Serving, RAG & Web Workspace (Phases 10-11)"]
        UI["Next.js + TypeScript + Tailwind + shadcn/ui<br/>(Code Modes, RAG Drawer, History, A/B Compare)"] --> API["FastAPI Backend<br/>SSE Streaming + Router + Auth/Guardrails"]
        API --> SQLITE["SQLite<br/>Chat History & Eval Sessions"]
        API --> RAG["RAG Pipeline<br/>AST Code Chunker + FastEmbed ONNX"]
        RAG --> QDRANT["Qdrant Vector DB<br/>(Docker/OrbStack)"]
        API --> OLLAMA["Ollama Local Server<br/>qwen2.5-coder-1.5b-base & -ft"]
        OLLAMA_MOD --> OLLAMA
    end
```

---

## 4. Directory Layout & Module Boundaries

```text
custom_software/
├── .env.example                      # Central runtime & training env configuration template
├── .gitignore                        # Excludes weights, checkpoints, processed data, logs, venv
├── README.md                         # Setup, environment check, pipeline runbook
├── requirements.txt                  # Pure Apple Silicon / CPU-ONNX Python dependencies
├── configs/
│   └── lora_qwen2.5_coder_1.5b.yaml  # Default MLX-LM LoRA hyperparameter manifest
├── docs/
│   └── ARCHITECTURE.md               # This document
├── scripts/
│   ├── __init__.py
│   ├── config.py                     # Shared env settings loader & non-destructive path helpers
│   ├── inspect_env.py                # Phase 1: Hardware, Python, disk & dependency inspector
│   ├── convert_model.py              # Phase 2: HF download + MLX 4-bit base conversion
│   ├── prepare_dataset.py            # Phases 3-5: Canonical JSONL builder, anti-leakage & splits
│   ├── train_lora.py                 # Phases 6-7: MLX-LM LoRA runner & structured metrics parser
│   └── evaluate_models.py            # Phase 8: Identical-prompt Base vs Adapter MLX evaluator
├── data/
│   ├── raw/                          # Curated source JSONL files (including starter coding examples)
│   ├── processed/                    # Validated train.jsonl, valid.jsonl, test.jsonl + manifest
│   └── eval/                         # Fixed evaluation suite JSONL
├── models/
│   ├── base/                         # Immutable base model (HF + MLX 4-bit)
│   ├── adapters/                     # Run-versioned LoRA weights & checkpoints
│   └── fused/                        # Merged Safetensors & GGUF exports
├── logs/
│   ├── training/                     # JSONL step/val loss curves, stdout logs, run metadata
│   └── eval/                         # JSON & Markdown base vs fine-tuned comparisons
├── ollama/                           # Phase 9 Modelfiles & export manifests
├── backend/                          # Phase 10-11 FastAPI + Qdrant RAG + SQLite history
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── rag/
│   │   └── services/
│   └── tests/
├── frontend/                         # Phase 10 Next.js + TS + Tailwind + shadcn/ui app
└── tests/                            # Unit tests for dataset/training/eval pipeline scripts
```

---

## 5. Dataset & Anti-Leakage Architecture (Phases 3–5)

### 5.1 Supported Software Engineering Task Taxonomy

Every record carries metadata internally during curation (`task_type`, `language`, `difficulty`, `source`), which is used for stratified splitting and then cleanly stripped into strict `mlx-lm` conversational JSONL (`{"messages": [...]}`) for `train.jsonl`, `valid.jsonl`, and `test.jsonl` (while preserving aligned metadata in a sidecar `manifest.json` / `eval_suite.jsonl`).

Target task coverage:
1. `code_generation` — Spec-to-implementation across Python, TypeScript, SQL, FastAPI, shell.
2. `code_explanation` — Architectural walkthroughs, complexity analysis, step-by-step trace.
3. `bug_detection` — Identifying race conditions, off-by-one errors, SQL injection, resource leaks.
4. `code_debugging` — Root-cause diagnosis + corrected minimal patch + verification step.
5. `unit_test_generation` — `pytest` / `vitest` suites covering edge cases, mocks, failure paths.
6. `programming_qa` — Systems design, async concurrency, memory safety, indexing trade-offs.
7. `repository_understanding` — Interpreting multi-file context snippets, call graphs, API contracts.

### 5.2 Anti-Leakage Pipeline Guarantees

Data leakage in coding models commonly happens when near-identical prompts or refactored implementations appear in both `train` and `test` splits. `scripts/prepare_dataset.py` enforces four deterministic gates:

1. **Structural Validation:** Verifies non-empty `messages`, valid alternating roles ending with `assistant`, minimum assistant length (`MIN_ASSISTANT_CHARS`), and character budget (`MAX_CONVERSATION_CHARS`) so examples are not truncated silently past `max_seq_length`.
2. **Exact Normalization Deduplication:** Computes SHA-256 over whitespace-normalized `(user_prompt + assistant_response)` AND over normalized `user_prompt` alone to prevent conflicting labels or duplicate instructions.
3. **Near-Duplicate Clustering Across Splits:** Computes character/token 5-gram shingle Jaccard similarity (`NEAR_DUP_JACCARD_THRESHOLD=0.85`). Records above threshold are collapsed before splitting (or assigned to the same group), ensuring no paraphrased prompt leaks from `train` into `valid` or `test`.
4. **Post-Split Leakage Audit Assertion:** Before writing `train.jsonl`, `valid.jsonl`, and `test.jsonl`, the script asserts `0` exact user-prompt overlaps and `0` exact assistant-response overlaps between `(train ∩ valid)`, `(train ∩ test)`, and `(valid ∩ test)`.

---

## 6. LoRA Fine-Tuning & Metric Capture (Phases 6–7)

### 6.1 Adapter Geometry
- **Base Model:** `models/base/qwen2.5-coder-1.5b-instruct-4bit` (28 Qwen2 decoder layers).
- **Target Projections:** `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj`.
- **Rank & Scaling:** `rank=8`, `scale=20.0`, `dropout=0.05`.
- **Layers Adapted:** Top `8` layers (`8gb` profile) or `16` layers (`16gb` profile).
- **Prompt Masking:** `mask_prompt: true` (gradients backpropagate solely from assistant target tokens).

### 6.2 Smoke-Test & Full-Run Artifact Preservation
- **Smoke-Test Isolation (`--smoke-test`):** Runs `1` iteration (`grad_accumulation_steps=1`, `max_seq_length=512`, `save_every=1`, `steps_per_eval=1`, `val_batches=2`) so `optimizer.update()` executes on iteration 1, saving weights strictly to `models/adapters/smoke_test_v2/` without altering `smoke_test_v1/` or production adapters.
- **Configuration Precedence (`train_lora.py`):** `CLI flag > (.env or explicit --config YAML) > default YAML > hardware profile` (explicit `--profile 16gb` overrides default YAML hardware fields unless `.env`, explicit `--config`, or CLI flags override them).
- **Metrics Capture:** Uses an isolated MLX `TrainingCallback` wrapper (`on_train_loss_report`, `on_val_loss_report`, `mx.get_peak_memory()`) paired with `parse_mlx_log_line()` supporting both `mlx-lm 0.32.2` Rich table rows and legacy `Iter ...` logs; unobserved metrics are stored as `null`.
- **Artifacts per Run:**
  - `models/adapters/<run_name>/adapters.safetensors` (final adapter weights)
  - `models/adapters/<run_name>/0000100_adapters.safetensors`, etc. (periodic checkpoints)
  - `models/adapters/<run_name>/adapter_config.json`
  - `logs/training/<run_name>/resolved_config.yaml` (exact hyperparameters used)
  - `logs/training/<run_name>/train.log` (raw stdout/stderr)
  - `logs/training/<run_name>/metrics.jsonl` (structured train/val loss, tok/s, peak Metal GB, timestamp)
  - `logs/training/<run_name>/summary.json` (initial/final train & val loss, best checkpoint iteration, peak Metal memory, duration)

---

## 7. Model Evaluation Architecture (Phase 8)

`scripts/evaluate_models.py` evaluates **Base MLX** (`adapter_path=None`) and **Fine-Tuned MLX** (`adapter_path=<adapters_dir>`) using the **exact same prompt suite** (`data/eval/eval_suite.jsonl` or `data/processed/test.jsonl`), identical ChatML template (`tokenizer.apply_chat_template`), and deterministic decoding (`temp=0.0`, `max_tokens=512`).

To avoid memory contention on 8 GB / 16 GB unified RAM, the evaluator loads one model at a time, runs the full prompt suite, records `mx.get_peak_memory()`, explicitly releases references + runs `mx.clear_cache()` + `gc.collect()`, and then loads the second model.

**Captured Metrics (Zero Fabrication):**
1. **Perplexity / Test Loss (optional `--run-test-loss`):** Runs `python -m mlx_lm lora --test` on `test.jsonl` for both base and adapter models.
2. **Code Syntax Validity Rate:** Extracts fenced code blocks (`python` / `json`) from model outputs and verifies syntax via Python `ast.parse()` / `json.loads()`.
3. **Reference Keyword / Concept Coverage:** Measures deterministic presence of expected API/bug/fix tokens when reference keywords are provided in the eval set.
4. **Inference Efficiency:** Wall-clock latency (ms), generation tokens/sec, output token length, and peak MLX metal memory (MB).
5. **Side-by-Side Comparison Outputs:** Writes `logs/eval/eval_<timestamp>.json` and `logs/eval/eval_<timestamp>.md` with full verbatim base vs. fine-tuned responses for human review.

---

## 8. Deployment, Serving & RAG Architecture (Phases 9–11)

### 8.1 Phase 9: Verified Qwen2.5-Coder-1.5B MLX $\rightarrow$ GGUF $\rightarrow$ Ollama Conversion Route

**Critical Constraint:** `mlx-lm`'s built-in `--export-gguf` flag currently supports only a narrow allowlist (Llama/Mistral/Mixtral) and **does not support `qwen2`**. Additionally, `Qwen/Qwen2.5-Coder-1.5B-Instruct` sets `"tie_word_embeddings": true` in `config.json`, which requires an updated `llama.cpp` converter to map/duplicate the tied `lm_head` / `output.weight` tensor cleanly.

**Verified 4-Stage Conversion Pipeline:**
1. **Fuse & Dequantize MLX Adapters $\rightarrow$ HuggingFace Safetensors (`FP16`/`BF16`, ~3.1 GB):**
   ```bash
   python -m mlx_lm fuse \
     --model models/base/qwen2.5-coder-1.5b-instruct-4bit \
     --adapter-path models/adapters/qwen2.5-coder-1.5b-lora-v1 \
     --save-path models/fused/qwen2.5-coder-1.5b-ft-hf \
     --dequantize
   ```
   *(Note the exact flag spelling is `--dequantize`, without a hyphen.)*
2. **Convert Fused Safetensors $\rightarrow$ `F16` GGUF (~3.1 GB) via `llama.cpp`:**
   ```bash
   python llama.cpp/convert_hf_to_gguf.py \
     models/fused/qwen2.5-coder-1.5b-ft-hf \
     --outfile models/fused/qwen2.5-coder-1.5b-ft-f16.gguf \
     --outtype f16
   ```
   *(Verify `config.json` `tie_word_embeddings` consistency and confirm `convert_hf_to_gguf.py` emits valid `output.weight` / tied embeddings.)*
3. **Quantize `F16` GGUF $\rightarrow$ `Q4_K_M` (~1.05 GB):**
   - *Option A (Direct via Ollama CLI):* `ollama create --quantize q4_K_M qwen2.5-coder-1.5b-ft -f ollama/Modelfile.ft` (pointing `FROM` to the `f16` `.gguf`).
   - *Option B (Explicit GGUF file via `llama-quantize` compiled with `cmake`):*
     ```bash
     ./llama.cpp/build/bin/llama-quantize \
       models/fused/qwen2.5-coder-1.5b-ft-f16.gguf \
       models/fused/qwen2.5-coder-1.5b-ft-Q4_K_M.gguf Q4_K_M
     ```
4. **Register Paired Ollama Tags with Exact ChatML `TEMPLATE`:**
   - `qwen2.5-coder-1.5b-base` (baseline GGUF/Ollama model)
   - `qwen2.5-coder-1.5b-ft` (fine-tuned GGUF with explicit `<|im_start|>`/`<|im_end|>` template)
   - Having both registered allows live Feature #10 A/B comparison inside FastAPI/Next.js. Remove intermediate `f16` GGUFs once `Q4_K_M` is verified if disk space is tight (preserving `models/base/` and `models/adapters/`).

### 8.2 Phase 10: FastAPI Backend + Next.js Frontend
- **FastAPI (`backend/`):**
  - `POST /api/chat/stream`: Streaming SSE endpoint talking to Ollama `/api/chat`, applying task-specific system prompts (`generate`, `explain`, `bug_detect`, `debug`, `unit_test`, `qa`, `repo_rag`), optional Qdrant retrieval context injection, and persisting messages to SQLite.
  - `POST /api/compare`: Queries both `OLLAMA_BASE_MODEL_TAG` and `OLLAMA_FINETUNED_MODEL_TAG` with identical prompts/settings and returns responses + timing deltas.
  - `GET/DELETE /api/sessions`: Persistent chat history CRUD backed by SQLite (`aiosqlite` / `sqlite3`).
- **Next.js (`frontend/`):**
  - App Router + TypeScript + Tailwind CSS + `shadcn/ui`.
  - Features: Mode selector tabs (all 7 coding modes + RAG toggle), syntax-highlighted Markdown code blocks with copy/diff view, Document & Repository Upload/Indexing panel, persistent Chat History sidebar, and Base vs. Fine-Tuned Side-by-Side Comparison Arena.

### 8.3 Phase 11: Qdrant + Local Embeddings RAG
- **Vector Store:** Qdrant running locally via Docker/OrbStack (`docker run -p 6333:6333 qdrant/qdrant`) with persistent volume `qdrant_storage/`.
- **Embeddings:** `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim, ONNX Runtime arm64) — runs in ~150 MB RAM without PyTorch or external API calls.
- **Chunking Strategy:**
  - *Code repositories:* Function/class-aware chunking (Python `ast` / regex boundary splitting for TS/JS/Go/etc.) with file path, symbol name, and line-range metadata stored in Qdrant payload.
  - *Technical documents:* Markdown/PDF heading-aware sliding chunks (`512` tokens, `64` token overlap) with filename and page/section citations.

---

## 9. Security, Privacy & Operational Guardrails

- **Local-First Execution:** Source code and proprietary documents never leave the local Mac.
- **Strict Path Safety:** Repo indexing respects `.gitignore`, rejects symlink traversal outside the workspace, and excludes `.env`, `.git/`, `node_modules/`, and binary weights.
- **Configuration Hygiene:** All model IDs, ports, URLs, paths, and training parameters live in `.env` / YAML configs via `pydantic` / `dotenv`.
- **Safe Destructive Action Policy:** All scripts check if target outputs already exist and abort cleanly unless `--force` is passed.

---

## 10. Known Limitations

1. **8 GB Unified Memory Ceiling:** macOS retains ~2–2.5 GB, leaving ~5.5 GB for MLX. Long-context training (`>512` tokens) or running Ollama/Docker/browsers simultaneously with MLX fine-tuning risks swap thrashing or Metal OOM.
2. **Starter Seed Dataset Scope:** `data/raw/seed_coding_dataset.jsonl` contains `41` curated examples (`27 train / 7 valid / 7 test`) designed to validate pipeline mechanics and smoke testing. Meaningful coding skill improvement requires scaling `data/raw/` to hundreds or thousands of verified examples.
3. **Phase 9 External Prerequisites:** `ollama` and `llama.cpp` are required for GGUF quantization and local model serving (neither is needed for Phases 1–8 MLX training/evaluation).
4. **Python Version Floor:** Modern `mlx-lm` requires Python `>=3.11`; macOS system `/usr/bin/python3` (`3.9.6`) is incompatible.
