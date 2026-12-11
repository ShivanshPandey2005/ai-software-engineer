# Training Readiness Report — Full LoRA Fine-Tuning

**Project:** Custom AI Software Engineer (`Qwen2.5-Coder-1.5B-Instruct`, Apple MLX 4-bit QLoRA)  
**Target Profile:** `8gb` Apple Silicon unified memory (`Apple A18 Pro`, `8.0 GB` RAM, `Darwin 26.7.1 arm64`)  
**Status:** **READY WITH REVIEW NOTES — TRAINING NOT STARTED (AWAITING APPROVAL)**

---

## 1. Dataset & Leakage Readiness

### 1.1 Exact Processed File Paths & Split Counts
Verified from [dataset_manifest.json](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/dataset_manifest.json), [DATASET_QUALITY_REPORT.md](file:///Users/shivanshpandey/Downloads/custom_software/docs/DATASET_QUALITY_REPORT.md), and [dataset_quality_report.json](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/dataset_quality_report.json):

| Split / Artifact | Exact File Path | Row Count | SHA-256 |
| --- | --- | ---: | --- |
| **Train** | `/Users/shivanshpandey/Downloads/custom_software/data/processed/train.jsonl` | 904 | `9e1309f8bd4af8dd59ee5b5242086c7c0482a9d4dc59bcf7a7b499e77e400d85` |
| **Validation** | `/Users/shivanshpandey/Downloads/custom_software/data/processed/valid.jsonl` | 115 | `0004be630ca66e3b3ea30a23fdaf15033b62607dcf35bbd4cdf5d09858c2d66b` |
| **Test** | `/Users/shivanshpandey/Downloads/custom_software/data/processed/test.jsonl` | 122 | `06011c4830c5d9abb297e1e70c6b0621e1592486fcfc5255267e3cfe6a35829c` |
| **Eval Suite** | `/Users/shivanshpandey/Downloads/custom_software/data/eval/eval_suite.jsonl` | 122 | `47fa1e594f2f1a43659273f286a5c954b880402f1725e9a2dbf704bbcad0d668` |

- **Raw Corpus Integrity:** `1,141` valid raw records (`41` preserved seed records in `data/raw/seed_coding_dataset.jsonl` + `1,100` expanded records across `data/raw/expanded_*.jsonl`), `0` rejected records, `0` internal duplicate pairs/prompts/near-duplicates remaining across splits.
- **Held-Out Test Isolation:**
  - The `7` original seed test examples are preserved verbatim in lines `1–7` of `data/processed/test.jsonl` (`preserved_seed_test_check.prefix_exact_match = true`).
  - `7` matching seed records were excluded from `train`/`valid`/`new_test` (`excluded_by_preserved_test = 7`), confirming `0` overlap in `train.jsonl` and `0` in `valid.jsonl`.
  - Pairwise leakage audit (`train_vs_valid`, `train_vs_test`, `valid_vs_test`) passed with `0` exact prompt, `0` assistant, and `0` near-duplicate (`Jaccard >= 0.85`) overlaps.

---

## 2. Classification Review of All 315 Unverified Examples

All `315` records marked `verification_status="unverified_manual_review"` (`246` in `train.jsonl`, `27` in `valid.jsonl`, `42` in `test.jsonl`) were individually inspected and classified into 5 exact reason buckets (`0` empty/stub answers under 40 characters):

| Reason Bucket | Total | `train` | `valid` | `test` | Disposition & Findings |
| --- | ---: | ---: | ---: | ---: | --- |
| `architecture_prose_only` | 100 | 81 | 9 | 10 | **Retain.** Multi-file architecture and DevOps/CI Q&As (`repository_understanding`) with prose/bullet answers (Python, TS, Node, SQL, C++). |
| `sql_runtime_executed_with_prompt_ddl` | 55 | 44 | 4 | 7 | **Retain.** `gretelai/synthetic_text_to_sql` queries whose `CREATE TABLE` DDL lives in the prompt rather than the assistant answer. All 55 executed cleanly in `sqlite3 :memory:` against prompt `sql_context` during assembly (`sqlite3_harness_w_context:passed`). |
| `sql_standalone_or_postgres_dialect` | 28 | 25 | 2 | 1 | **Retain.** Valid SQL queries lacking inline DDL in the assistant answer (`17`) or using PostgreSQL-specific syntax (`11`, e.g., `INTERVAL`, `RETURNING`). |
| `typescript_react_no_local_tsc` | 94 | 70 | 9 | 15 | **Retain (with minor manual note).** TypeScript (`69`) and React TSX/JSX (`25`) examples unverified by compiler because `tsc` is not installed locally. Delimiter audit found `0` length issues and only `1` minor syntax typo in `data/raw/expanded_code_generation.jsonl:139` (missing `}` on `SampleComponent` in a JSX HOC snippet); remaining delimiter warnings were valid regex literals/string fixtures (`expanded_api_backend.jsonl:88`, `expanded_unit_testing.jsonl:15`, etc.). |
| `conceptual_prose_no_fenced_code` | 38 | 26 | 3 | 9 | **Retain.** Conceptual programming explanations, bug diagnoses, and repository prose without fenced code blocks. |
| **Total** | **315** | **246** | **27** | **42** | All 315 are intentionally retained (zero automatic discard of conceptual, SQL, TS/React, or repository examples). |

---

## 3. Tokenizer & Sequence Length Audit (`Qwen2.5-Coder-1.5B-Instruct`)

Measured using the actual tokenizer inside `/Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit` with chat template (`apply_chat_template`):

| Split | Rows | Min | Median | Mean | P90 | P95 | Max | Total Raw Tokens | Tokens Retained @ 512 | Rows > 512 Tokens | Rows w/ Prompt >= 512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train.jsonl` | 904 | 125 | 504 | 509.3 | 788 | 882 | 2,098 | 460,427 | 380,742 (`82.7%`) | 440 (`48.67%`) | 15 (`1.66%`) |
| `valid.jsonl` | 115 | 184 | 523 | 519.2 | 773 | 897 | 1,134 | 59,707 | 49,915 (`83.6%`) | 61 (`53.04%`) | 1 (`0.87%`) |
| `test.jsonl` | 122 | 149 | 477 | 471.4 | 717 | 804 | 1,396 | 57,516 | 49,293 (`85.7%`) | 53 (`43.44%`) | 1 (`0.82%`) |

- **Truncation Tradeoff under `max_seq_length=512`:** Nearly half (`48.67%`) of training examples exceed 512 tokens and will be right-truncated by `mlx_lm`, retaining `82.7%` of total training tokens (`380,742 / 460,427`). For `15` training examples (`1.66%`), the prompt itself reaches `>= 512` tokens, leaving zero assistant completion tokens trained when `mask_prompt=true`. Keeping `max_seq_length=512` prioritizes safe execution inside `8 GB` unified RAM first; increasing sequence length can be evaluated only if approved after checking memory headroom.

---

## 4. Training Configuration & Code Readiness

Verified by reading [config.py](file:///Users/shivanshpandey/Downloads/custom_software/scripts/config.py), [train_lora.py](file:///Users/shivanshpandey/Downloads/custom_software/scripts/train_lora.py), [lora_qwen2.5_coder_1.5b.yaml](file:///Users/shivanshpandey/Downloads/custom_software/configs/lora_qwen2.5_coder_1.5b.yaml), [.env](file:///Users/shivanshpandey/Downloads/custom_software/.env), `mlx_lm.tuner.trainer.train`, and running `.venv/bin/python scripts/train_lora.py --dry-run` (exit `0`):

- **Base Model (read-only):** `/Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit` (`839M`, 28 layers, `hidden_size=1536`, 4-bit `group_size=64`, preserved untouched)
- **Existing Smoke Checkpoints (preserved untouched):** `models/adapters/smoke_test_v1/` (`4.8M`) and `models/adapters/smoke_test_v2/` (`4.8M`)
- **Planned Adapter Output:** `/Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1` (non-destructive check enforced via `ensure_non_destructive_dir`)
- **Resolved `8gb` Profile Settings (Unchanged):**
  - `max_seq_length=512`, `batch_size=1`, `grad_accumulation_steps=4`, `grad_checkpoint=true`
  - `num_layers=8`, `lora_parameters.rank=8`, `scale=20.0`, `dropout=0.05`, `keys=[q_proj, k_proj, v_proj, o_proj]` (`0.623M / 1543.714M` trainable = `0.040%`)
  - `optimizer=adam`, `learning_rate=1.0e-4`, `mask_prompt=true`, `seed=42`
  - `iters=300`, `val_batches=-1`, `steps_per_report=10`, `steps_per_eval=50`, `save_every=100`

### Important Finding on `iters=300` vs. Expanded Training Set Size
Inspecting `mlx_lm/tuner/trainer.py` (`train()`) confirms that **`iters` counts single `batch_size=1` micro-batches**, and `optimizer.update()` runs when `it % grad_accumulation_steps == 0`.
- At **`iters=300`** (`batch_size=1`, `grad_accumulation_steps=4`), training executes **`75` optimizer updates** and sees only **`300 / 904 = 33.2%` of 1 epoch** (around 604 training examples remain unseen; `300` was calibrated when `train.jsonl` had `27` seed examples).
- Full **1-epoch** coverage requires **`iters=904`** (`226` optimizer steps); **2 epochs** requires **`iters=1808`** (`452` optimizer steps).
- Meanwhile, **`val_batches=-1`** evaluates all `115` validation rows at `it=1`, every `steps_per_eval=50`, and at `it=iters` (`7` full eval passes = `805` validation batches at `iters=300`; `19` full eval passes = `2,185` validation batches at `iters=904` unless `steps_per_eval` is also raised).
- Per project guardrails, **no hyperparameters were changed**; this is highlighted for explicit approval before launching training.

---

## 5. Hardware, Memory, Disk & Process Check

Measured live on host (`inspect_env.py`, `vm_stat`, `memory_pressure`, `df -h`, `detect_conflicting_processes()`):

- **Chip & OS:** Apple A18 Pro (`6` CPU cores, `arm64`, native non-Rosetta), `Darwin 26.7.1`, Python `3.12.15`, `mlx==0.32.5`, `mlx-lm==0.32.2`
- **Unified Memory:** `8.0 GB` (`8,589,934,592` bytes). Current `memory_pressure`: **System-wide memory free percentage: `43%`** (`Pages free: 4,504`, `inactive: 100,733`, `active: 103,071`, `wired: 118,847`). Swap activity present (`Swapins: 463,487`, `Swapouts: 1,091,955`). Closing unnecessary GUI apps/browsers/Docker before training is recommended to maximize free Metal headroom.
- **Disk Space:** **`44.72 GB` free** out of `228.23 GB` (`/System/Volumes/Data`).
- **Conflicting Processes:** `[]` — zero Ollama, MLX-LM, or Qdrant processes active (`ollama` binary not installed; `docker` daemon not detected as conflicting).

---

## 6. Duration, Peak Memory & Checkpoint Size Estimates

Grounded in observed `smoke_test_20261206_011608` metrics ([summary.json](file:///Users/shivanshpandey/Downloads/custom_software/logs/training/smoke_test_20261206_011608/summary.json)): `avg_tokens_per_sec = 98.09`, `peak_mem_gb = 1.1331 GB`, `val_took_s = 1.2123s` for 2 batches (`150` trained tokens), adapter file size = `2,497,233 bytes` (`~2.38 MiB`).

- **Estimated Peak Metal Memory:** **`~1.5 GB – 2.2 GB`**
  - Base `1.1331 GB` observed on 150-token smoke batch + higher activation footprint across full `512`-token sequences (`grad_checkpoint=true`) + 4-step gradient accumulation buffer for `0.623M` LoRA parameters (`~2.5 MB`). Leaves healthy headroom inside `8.0 GB` unified memory provided no concurrent Ollama/Qdrant/heavy desktop apps run.
- **Estimated Training Duration:**
  - At `~98 tok/s` (`~80–120 tok/s` range) and average `421.2` capped training tokens/row -> **`~3.5 – 4.5s` per training micro-batch**; full `115`-row validation pass (`~434` capped tokens/row) -> **`~60 – 90s` per eval**.
  - **At current `iters=300` (`val_batches=-1`, `steps_per_eval=50`, `7` evals):**
    - Train (`300` micro-batches): `~19 – 23 min`
    - Validation (`7` full evals × `115` rows): `~7 – 11 min`
    - **Total estimated wall-clock:** **`~26 – 34 minutes`**
  - **If approved for `1` full epoch (`iters=904`):**
    - At `steps_per_eval=50` (`19` evals): `~76 – 96 minutes` (`~57–68 min` train + `~19–28 min` val)
    - If `steps_per_eval=150` (`7` evals): `~64 – 79 minutes`
- **Estimated Checkpoint & Log Storage Size:**
  - Each LoRA checkpoint (`adapters.safetensors` for `rank=8, num_layers=8`): **`2.38 MiB`** (`2,497,233 bytes`, matching `smoke_test_v1` and `smoke_test_v2`).
  - `iters=300, save_every=100` -> `3` numbered checkpoints + final `adapters.safetensors` + logs ≈ **`~10 MB`** total.
  - `iters=904, save_every=100` -> `9` numbered checkpoints + final `adapters.safetensors` + logs ≈ **`~25 MB`** total (`< 0.1%` of `44.72 GB` free disk).

---

## 7. Pre-Training Checklist & Decisions Requested Before Start

1. **Confirm `iters` & `steps_per_eval` choice:** Keep default `iters=300` (`33.2%` of 1 epoch, `~26–34 min`), **or** approve bumping `iters=904` (1 full epoch) / `iters=1808` (2 epochs) via CLI flag `--iters` (and optionally `--steps-per-eval 150`) while keeping all `8gb` memory settings (`max_seq_length=512`, `batch_size=1`, `grad_accumulation_steps=4`, `grad_checkpoint=true`, `num_layers=8`, `rank=8`) unchanged?
2. **Confirm dataset retention as-is:** Retain all `315` manually reviewed examples (including conceptual, repository-understanding, SQL, and TS/React)? (Optionally confirm whether you want the 1 missing brace in `expanded_code_generation.jsonl:139` fixed before training or left untouched.)
3. **Host hygiene before launch:** Close unnecessary background GUI applications/Docker so macOS free memory remains healthy before starting `.venv/bin/python scripts/train_lora.py`.
