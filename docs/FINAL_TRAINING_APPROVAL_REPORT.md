# Final Training Approval Report

**Project:** Custom AI Software Engineer (`Qwen2.5-Coder-1.5B-Instruct`, Apple MLX 4-bit QLoRA)  
**Target Host:** Apple A18 Pro (`6` CPU cores, `arm64` native, `8.0 GB` unified memory, `Darwin 26.7.1`)  
**Status:** **ALL PRE-TRAINING CHECKS VERIFIED — TRAINING NOT STARTED (AWAITING FINAL APPROVAL)**

---

## 1. Exact Approved Training Configuration (`8gb` Profile)

Configured across [configs/lora_qwen2.5_coder_1.5b.yaml](file:///Users/shivanshpandey/Downloads/custom_software/configs/lora_qwen2.5_coder_1.5b.yaml), [.env](file:///Users/shivanshpandey/Downloads/custom_software/.env), [.env.example](file:///Users/shivanshpandey/Downloads/custom_software/.env.example), and [scripts/train_lora.py](file:///Users/shivanshpandey/Downloads/custom_software/scripts/train_lora.py):

| Parameter | Approved Value | Source / Verification |
| --- | --- | --- |
| `model` (read-only) | `/Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit` | Preserved untouched (`839M`, 4-bit `group_size=64`) |
| `data` | `/Users/shivanshpandey/Downloads/custom_software/data/processed` | `train=502`, `valid=115`, `test=122` |
| `adapter_path` | `/Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1` | Confirmed absent (`exists=False`) |
| `iters` | `504` | `~1.004` epochs over `502` rows (`126` optimizer updates) |
| `max_seq_length` | `512` | `100%` of training rows fit `<= 512` (`max=511`) |
| `batch_size` | `1` | `8gb` profile |
| `grad_accumulation_steps` | `4` | `504 % 4 == 0` (exact `126` optimizer updates) |
| `grad_checkpoint` | `true` | Activation checkpointing enabled |
| `num_layers` | `8` | Top `8` of `28` transformer blocks |
| `lora_parameters.rank` | `8` | `0.623M / 1543.714M` (`0.040%` trainable params) |
| `lora_parameters.scale` | `20.0` | Standard MLX-LM LoRA scaling |
| `lora_parameters.dropout` | `0.05` | Regularization |
| `lora_parameters.keys` | `self_attn.{q,k,v,o}_proj` | Attention projections |
| `learning_rate` | `1.0e-4` | Optimizer `adam` |
| `steps_per_eval` | `150` | `5` validation passes (`it = 1, 150, 300, 450, 504`) |
| `val_batches` | `-1` | Full `115`-row validation set each eval pass |
| `save_every` | `100` | Saves `0000100`–`0000500` + final `adapters.safetensors` |
| `steps_per_report` | `10` | Train metrics logged every `10` steps |
| `mask_prompt` | `true` | Cross-entropy loss computed on assistant tokens only |
| `seed` | `42` | Reproducible sampling & initialization |

---

## 2. Dataset, Tokenization & Preservation Verification

All dataset integrity, tokenization, checksum, and leakage assertions passed directly against disk files:

| Check | Result | Measured Details |
| --- | --- | --- |
| **Train row count** | **PASS (`502`)** | `/Users/shivanshpandey/Downloads/custom_software/data/processed/train.jsonl` |
| **Train max sequence length** | **PASS (`511 <= 512`)** | `0 / 502` exceed `512`; total `169,301` tokens (`100.0%` retained) |
| **Train assistant tokens** | **PASS (`min = 44 >= 1`)** | Every example trains non-zero assistant tokens (`mask_prompt=true`) |
| **Validation row count** | **PASS (`115`)** | [valid.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/valid.jsonl) (`sha256: 0004be63...` unchanged) |
| **Test row count** | **PASS (`122`)** | [test.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/test.jsonl) (`sha256: 06011c48...` unchanged; lines `1–7` preserved) |
| **Eval suite unchanged** | **PASS (`122`)** | [eval_suite.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/eval/eval_suite.jsonl) (`sha256: 47fa1e59...` unchanged) |
| **Raw source files unchanged** | **PASS (`8 / 8 OK`)** | All `data/raw/*.jsonl` checksums verified byte-identical |
| **Train/Valid/Test leakage** | **PASS (`0` overlap)** | `audit_zero_leakage`: `0` exact prompt, assistant, or `>=0.85` near-duplicate overlaps across all 3 pairs |
| **Excluded >512 rows archived** | **PASS (`402`)** | Archived in [train_excluded_gt512.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/train_excluded_gt512.jsonl) |
| **Output adapter dir clean** | **PASS (`exists=False`)** | `models/adapters/qwen2.5-coder-1.5b-lora-v1` does not exist yet |
| **Base & smoke checkpoints intact** | **PASS** | `models/base/qwen2.5-coder-1.5b-instruct-4bit`, `smoke_test_v1` (`4.8M`), `smoke_test_v2` (`4.8M`) untouched |

---

## 3. Host Environment, Memory, Disk & Process Check

Verified live via [inspect_env.py](file:///Users/shivanshpandey/Downloads/custom_software/scripts/inspect_env.py), `detect_conflicting_processes()`, `memory_pressure`, and `df -h`:

- **Runtime:** Python `3.12.15`, `mlx==0.32.5`, `mlx-lm==0.32.2`, `transformers==5.24.1`, `datasets==5.2.0`, `pytest==9.2.0`
- **Unified Memory:** `8.0 GB` total (`Apple A18 Pro`), **System-wide memory free percentage: `37%`** (`Pages free: 4,762`, `Swapins: 471,580`, `Swapouts: 1,091,955`). Close unnecessary desktop apps/Docker before launch to maximize free headroom.
- **Disk Space:** **`44.7 GB` free** out of `228.23 GB` (`/System/Volumes/Data`).
- **Conflicting Processes:** `[]` (no Ollama, MLX-LM, or Qdrant active).

---

## 4. Updated Resource Estimates (`iters=504`, `502` Train Rows)

Grounded in `smoke_test_20261206_011608` [summary.json](file:///Users/shivanshpandey/Downloads/custom_software/logs/training/smoke_test_20261206_011608/summary.json) (`98.09 tok/s`, `1.1331 GB` peak Metal memory, `2,497,233 bytes` = `2.38 MiB` per `.safetensors` checkpoint) and measured `train.jsonl` mean length (`337.3` tokens/row):

- **Estimated Peak Metal Memory:** **`~1.5 GB – 2.2 GB`**
- **Estimated Wall-Clock Runtime:** **`~29 – 42 minutes`** (`~24–35 min` across `504` training micro-batches + `~5–7 min` across `5` full validation passes)
- **Estimated Checkpoint & Log Disk Size:** **`~15 MB`** (`5` numbered checkpoints `0000100`–`0000500` + final `adapters.safetensors` × `2.38 MiB` + `adapter_config.json` + JSONL logs)

---

## 5. Launch Command (Do Not Run Until Approved)

```bash
.venv/bin/python scripts/train_lora.py
```

- Pre-launch verification status (`py_compile`, `--dry-run`, `--smoke-test --dry-run`, and `pytest -v tests/test_pipeline_scripts.py`) is reported directly in the final response after all edits.
