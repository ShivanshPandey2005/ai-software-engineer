# CUSTOM AI SOFTWARE ENGINEER

A production-style, 100% local specialized coding assistant powered by **LoRA fine-tuning of `Qwen/Qwen2.5-Coder-1.5B-Instruct` on Apple Silicon (`mlx-lm`)**, deployed with **Ollama + FastAPI**, augmented by **Qdrant + local ONNX embeddings (FastEmbed)**, and accessed through a **Next.js + TypeScript + Tailwind CSS + shadcn/ui** interface.

> **Important:** This project performs **real LoRA adapter weight training** on Apple Silicon unified memory (no CUDA, no `bitsandbytes`, no OpenAI/Gemini API calls).

---

## System Environment Inspection Summary

Running the initial environment audit on this Mac observed:

| Item | Inspected Value | Notes |
| :--- | :--- | :--- |
| **Chip / Architecture** | `Apple A18 Pro` (`arm64`, 6 cores) | Apple Silicon Metal unified memory |
| **Unified RAM** | `8 GB` (`8,589,934,592` bytes) | Scripts support `MEMORY_PROFILE=8gb` (default) and `16gb` (for M2 16 GB Macs) |
| **macOS** | `26.7.1` (`Darwin 25.6.0`) | Apple clang `21.0.0` CLT installed |
| **Free Disk Space** | `54 GiB` available | Fits full pipeline (~12–15 GB total) |
| **Python** | `/usr/bin/python3` (`3.9.6`), `/opt/homebrew/bin/python3.12` (`3.12.15`) | `python3.11` is not currently installed; **use `python3.12` (or `brew install python@3.11`)** |
| **Node / Docker** | `node v26.4.0`, `docker 29.8.2` (OrbStack) | Ready for Next.js and Qdrant |
| **Ollama** | Not installed | Install via `brew install ollama` or ollama.com before Phase 9 |

---

## Project Structure

```text
custom_software/
├── .env.example                      # Environment variables template
├── .gitignore                        # Ignores venv, model binaries, checkpoints, logs
├── README.md                         # Project documentation & runbook
├── requirements.txt                  # Apple Silicon compatible Python packages
├── configs/
│   └── lora_qwen2.5_coder_1.5b.yaml  # MLX-LM LoRA hyperparameters
├── docs/
│   └── ARCHITECTURE.md               # Full 11-phase system architecture
├── scripts/
│   ├── __init__.py
│   ├── config.py                     # Shared env & non-destructive path helpers
│   ├── inspect_env.py                # Phase 1: Hardware & environment audit
│   ├── convert_model.py              # Phase 2: Download & convert base model to MLX
│   ├── prepare_dataset.py            # Phases 3-5: Build, dedupe, split & validate JSONL
│   ├── train_lora.py                 # Phases 6-7: Execute LoRA fine-tuning & log metrics
│   └── evaluate_models.py            # Phase 8: Compare Base vs Fine-Tuned MLX models
├── data/
│   ├── raw/                          # Curated raw coding examples (.jsonl)
│   ├── processed/                    # Validated train.jsonl, valid.jsonl, test.jsonl
│   └── eval/                         # Fixed evaluation prompts (eval_suite.jsonl)
├── models/
│   ├── base/                         # Untouched base model (HF + MLX 4-bit)
│   ├── adapters/                     # LoRA adapters & checkpoints per run
│   └── fused/                        # Merged model & GGUF exports (Phase 9)
├── logs/
│   ├── training/                     # Training stdout, JSONL loss curves, summaries
│   └── eval/                         # Base vs Fine-Tuned JSON & Markdown reports
├── ollama/                           # Phase 9 Modelfiles
├── backend/                          # Phases 10-11: FastAPI + Qdrant RAG + SQLite
├── frontend/                         # Phase 10: Next.js + TypeScript + Tailwind + shadcn/ui
└── tests/                            # Automated verification tests for pipeline scripts
```

---

## Quickstart (Phases 1–8)

### 1. Create a Python Virtual Environment (Apple Silicon)

Avoid macOS system Python 3.9.6 (modern `mlx-lm` requires Python ≥ 3.11). Use Homebrew Python 3.12 (already installed) or install Python 3.11:

```bash
# Option A: Use installed Homebrew Python 3.12
/opt/homebrew/bin/python3.12 -m venv .venv

# Option B: If you strictly want Python 3.11
# brew install python@3.11 && /opt/homebrew/bin/python3.11 -m venv .venv

source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Verify you are running native `arm64` Python (not Rosetta `x86_64`):

```bash
python -c "import platform; print(platform.machine(), platform.python_version())"
```

### 2. Phase 1 — Re-Verify Hardware & Dependencies

```bash
python scripts/inspect_env.py
```

### 3. Phase 2 — Download & Convert Base Model to MLX (4-bit)

This converts `Qwen/Qwen2.5-Coder-1.5B-Instruct` into `models/base/qwen2.5-coder-1.5b-instruct-4bit` while preserving the base weights untouched:

```bash
python scripts/convert_model.py
```

### 4. Phases 3–5 — Prepare & Validate Dataset (Zero Data Leakage)

Place custom coding examples (JSONL `messages` or `instruction`/`output`) in `data/raw/` (a multi-task starter dataset is included in `data/raw/seed_coding_dataset.jsonl`), then build, deduplicate, audit, and split into `train.jsonl`, `valid.jsonl`, `test.jsonl`, and `data/eval/eval_suite.jsonl`:

```bash
python scripts/prepare_dataset.py
```

### 5. Smoke Test First (Isolated 1-Iteration Verification)

Before full training, run an isolated smoke test (`iters=1`, `grad_accumulation_steps=1`, `max_seq_length=512`) that executes a real `optimizer.update()` step and writes adapters to `models/adapters/smoke_test_v2` without touching `smoke_test_v1`, production adapters, or base weights:

```bash
# Preview smoke-test config
python scripts/train_lora.py --smoke-test --dry-run

# Run 1-iteration smoke test (requires MLX base model & prepared dataset)
python scripts/train_lora.py --smoke-test
ls -lh models/adapters/smoke_test_v2

# Run 1-prompt evaluation comparing Base vs. Smoke-Test Adapter
python scripts/evaluate_models.py --smoke-test
```

### 6. Phases 6–7 — Full LoRA Fine-Tuning with MLX-LM

Preview the exact `python -m mlx_lm lora` command and memory profile without running training:

```bash
python scripts/train_lora.py --dry-run
```

When ready to execute real LoRA fine-tuning (saves checkpoints, `adapters.safetensors`, and parsed JSONL loss metrics without modifying base weights):

```bash
# Uses MEMORY_PROFILE from .env ("8gb" default, or pass --profile 16gb on a 16GB M2 Mac)
python scripts/train_lora.py
```

### 7. Phase 8 — Evaluate Base vs. Fine-Tuned Model

Runs identical prompts under deterministic decoding (`temp=0.0`) on both the original base model and the base + LoRA adapter sequentially (unloading Metal caches between models):

```bash
python scripts/evaluate_models.py \
  --adapter-path models/adapters/qwen2.5-coder-1.5b-lora-v1 \
  --run-test-loss
```

Reports are written to `logs/eval/eval_<timestamp>.md` and `logs/eval/eval_<timestamp>.json`.

---

## Memory Optimization & Phase Isolation (8 GB vs. 16 GB)

- **Strict Phase Separation (8 GB Rule):** Never run MLX training, MLX evaluation, Ollama inference, and Qdrant/Docker simultaneously on an 8 GB Mac. Scripts check for active `ollama`, `mlx_lm`, and `qdrant` processes and abort unless `--allow-concurrent` is passed.
- **`MEMORY_PROFILE=8gb` (safe default):** `batch_size=1`, `grad_accumulation_steps=4`, `max_seq_length=512`, `num_layers=8`, `rank=8`, `grad_checkpoint=true`.
- **`MEMORY_PROFILE=16gb` (for 16 GB M2 Mac):** `batch_size=2`, `grad_accumulation_steps=4`, `max_seq_length=2048`, `num_layers=16`, `rank=16`, `grad_checkpoint=true`.

---

## Roadmap & Verified Conversion Path (Remaining Phases)

- **Phase 9 (Verified Qwen2.5-Coder $\rightarrow$ Ollama GGUF):** `mlx_lm`'s built-in `--export-gguf` does not support `qwen2`. Instead:
  1. Fuse & dequantize: `python -m mlx_lm fuse --model models/base/qwen2.5-coder-1.5b-instruct-4bit --adapter-path models/adapters/qwen2.5-coder-1.5b-lora-v1 --save-path models/fused/qwen2.5-coder-1.5b-ft-hf --dequantize`
  2. Convert to `F16` GGUF via `llama.cpp/convert_hf_to_gguf.py` (verifying Qwen2.5 `tie_word_embeddings: true` / `output.weight` handling).
  3. Quantize to `Q4_K_M` via `ollama create --quantize q4_K_M` or `llama-quantize` and import with Qwen2.5 ChatML `Modelfile` (`qwen2.5-coder-1.5b-base` and `qwen2.5-coder-1.5b-ft`).
- **Phase 10:** FastAPI streaming backend + SQLite chat history + Next.js (`TypeScript`, `Tailwind CSS`, `shadcn/ui`) UI with A/B comparison view.
- **Phase 11:** Dockerized Qdrant + `fastembed` (`BAAI/bge-small-en-v1.5`) local embeddings for Repository Understanding and Document RAG.

## Known Limitations

- **8 GB Unified Memory:** Keep `max_seq_length=512` initially and close heavy apps/browsers during training and evaluation.
- **Seed Dataset Size:** The starter dataset (`41` records) validates pipeline mechanics; domain coding quality requires expanding `data/raw/` with more curated examples.
- **Phase 9 Tools:** `ollama` and `llama.cpp` must be installed separately before Phase 9 export.
