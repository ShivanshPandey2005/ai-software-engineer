# Post-Training Audit Report — Full LoRA Fine-Tuning (`lora_8gb_20261206_035957`)

**Model:** `Qwen2.5-Coder-1.5B-Instruct` (`4-bit` MLX QLoRA)  
**Training Run:** `lora_8gb_20261206_035957`  
**Adapter Output:** `/Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1`  
**Eval Report:** [eval_20261206_080211.json](file:///Users/shivanshpandey/Downloads/custom_software/logs/eval/eval_20261206_080211.json) / [eval_20261206_080211.md](file:///Users/shivanshpandey/Downloads/custom_software/logs/eval/eval_20261206_080211.md)  
**Status:** **TRAINING VERIFIED COMPLETE — AUDIT ONLY (NO FUSE, GGUF CONVERSION, OLLAMA DEPLOY, OR EXTRA TRAINING STARTED)**

---

## 1. Training Summary & Log Consistency

Verified from [summary.json](file:///Users/shivanshpandey/Downloads/custom_software/logs/training/lora_8gb_20261206_035957/summary.json), [resolved_config.yaml](file:///Users/shivanshpandey/Downloads/custom_software/logs/training/lora_8gb_20261206_035957/resolved_config.yaml), [metrics.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/logs/training/lora_8gb_20261206_035957/metrics.jsonl), [train.log](file:///Users/shivanshpandey/Downloads/custom_software/logs/training/lora_8gb_20261206_035957/train.log), and `peak_memory.json`:

| Field / Metric | Observed Value | Consistency Check |
| --- | --- | --- |
| `status` / `exit_code` | `completed` / `0` | `504 / 504` iterations completed cleanly |
| `duration_seconds` | `2021.52 s` (`33m 41.52s`) | Matches timestamps `04:02:49Z` – `04:33:38Z` + eval/load overhead |
| `metrics_sources` | `["callback"]` | Captured via `TrainingCallback` (`51` train reports + `5` val reports) |
| `initial_train_loss` (`iter 10`) | `0.916468` | Mean first 5 reports: `0.990178` |
| `final_train_loss` (`iter 504`) | `0.974689` | Mean last 5 reports: `0.920991` (range `0.576942` @ iter `60` to `1.644626` @ iter `80`) |
| `trained_tokens` (`mask_prompt=true`) | `91,319` | Assistant completion tokens trained across `504` micro-batches |
| `avg_tokens_per_sec` | `83.29 tok/s` | Min `65.81`, max `108.94 tok/s` |
| `peak_mem_gb` | `1.5739 GB` | Peak Metal allocation well inside `8.0 GB` unified memory |
| `initial_val_loss` / `final_val_loss` | `NaN` / `NaN` | Recorded honestly as `NaN`; root cause proven in Section 3 below |

---

## 2. Adapter Checkpoint, Tensor & Base Model Verification

### 2.1 Saved Checkpoints & Metadata
All expected files inside `/Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1` exist and are non-empty, and [adapter_config.json](file:///Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1/adapter_config.json) matches `resolved_config.yaml` (`rank=8`, `num_layers=8`, `scale=20.0`, `dropout=0.05`, `batch_size=1`, `grad_accumulation_steps=4`, `iters=504`, `max_seq_length=512`, `mask_prompt=true`, `val_batches=-1`):

| Checkpoint File | Size (Bytes) | Tensors / Elements | Dtype | `NaN` / `Inf` | `lora_b` Non-Zero | `lora_b` L2 Norm (Min / Mean / Max) |
| --- | ---: | --- | --- | ---: | ---: | --- |
| `0000100_adapters.safetensors` | 2,497,233 | `64` / `622,592` (`0.623M`) | `float32` | `0` / `0` | `32 / 32` | `0.139335` / `0.271498` / `0.409550` |
| `0000200_adapters.safetensors` | 2,497,233 | `64` / `622,592` | `float32` | `0` / `0` | `32 / 32` | `0.171268` / `0.340442` / `0.520129` |
| `0000300_adapters.safetensors` | 2,497,233 | `64` / `622,592` | `float32` | `0` / `0` | `32 / 32` | `0.189556` / `0.371927` / `0.575497` |
| `0000400_adapters.safetensors` | 2,497,233 | `64` / `622,592` | `float32` | `0` / `0` | `32 / 32` | `0.198003` / `0.391928` / `0.610603` |
| `0000500_adapters.safetensors` | 2,497,233 | `64` / `622,592` | `float32` | `0` / `0` | `32 / 32` | `0.203584` / `0.406696` / `0.636046` |
| `adapters.safetensors` | 2,497,233 | `64` / `622,592` | `float32` | `0` / `0` | `32 / 32` | `0.203942` / `0.407357` / `0.637180` |

- `lora_b` grew smoothly from iteration `100` (`mean L2 = 0.271498`) through iteration `504` (`mean L2 = 0.407357`, mean delta `+0.135859`, max abs L2 diff `0.231903`), confirming real gradient updates occurred continuously through iteration `504`.
- **Base Model Integrity:** All 8 files inside `/Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit` (`model.safetensors` = `868,629,082` bytes, `config.json`, `tokenizer.json`, etc.) keep unmodified timestamps (`Dec 6 06:40`), and `smoke_test_v1` / `smoke_test_v2` remain untouched.

---

## 3. Root-Cause Investigation of `val nan` (Logging / Metric Edge Case, NOT Training Divergence)

### 3.1 Proven Mechanism in `mlx_lm/tuner/trainer.py`
Validation reported `nan` at iterations `1` (`iter 0`), `150` (`149`), `300` (`299`), `450` (`449`), and `504` (`503`) **even before any optimizer step ran at iteration 1**, while training losses and saved adapter tensors remained `100%` finite (`0` NaNs/Infs).

Inspecting `mlx_lm/tuner/trainer.py` and `mlx_lm/tuner/datasets.py` proves why:
1. In `ChatDataset.process()` (`datasets.py`), `mask_prompt=true` computes `offset = len(prompt_tokens)`. In untouched [valid.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/valid.jsonl), **row `63`** has `offset = 647` prompt tokens (`835` total tokens).
2. In `iterate_batches()` (`trainer.py` lines 166–172), sequences exceeding `max_seq_length=512` are right-truncated (`truncated_length = 512`), while `offset = 647` is **not** clamped -> `lengths = [[647, 512]]`.
3. In `default_loss()` (`trainer.py` lines 94–99), `steps = [1..511]`, so `mask = (steps >= 647) & (steps <= 512)` is all-`False`, yielding **`ntoks = 0`** and **`ce = 0.0 / 0 = NaN`**.
4. In `evaluate()` (`trainer.py` lines 206–209), `all_losses += losses * toks` executes `all_losses += NaN * 0`. Under IEEE-754 floating-point rules, `NaN * 0.0 == NaN`, poisoning the entire `115`-row validation average to **`NaN`**.

### 3.2 Empirical Verification (Without Modifying Splits or `summary.json`)
Re-running `mlx_lm.tuner.trainer.evaluate` directly on `valid.jsonl` and `test.jsonl` (note: [test.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/test.jsonl) **row `15`** also has `offset = 676 >= 512` and triggers the same `NaN` at `max_seq_length=512`):

| Check (Read-Only Evaluation at `max_seq_length=512`) | Base Model | Fine-Tuned LoRA | Delta |
| --- | ---: | ---: | ---: |
| `valid.jsonl` row `63` alone (`offset=647`) | `nan` | — | Reproduces `0/0` NaN |
| `valid.jsonl` (`114` rows excl. row `63`) **Validation Loss** | **`0.771485`** | **`0.659683`** | **`-0.111802` (`-14.49%`)** |
| `test.jsonl` row `15` alone (`offset=676`) | `nan` | — | Reproduces `0/0` NaN |
| `test.jsonl` (`121` rows excl. row `15`) **Held-Out Test Loss** | **`0.862585`** | **`0.714663`** | **`-0.147922` (`-17.15%`)** |
| `test.jsonl` (`121` rows excl. row `15`) **Held-Out Perplexity** | **`2.3693`** | **`2.0435`** | **`-0.3258` (`-13.75%`)** |

*`summary.json` and `metrics.jsonl` retain the original `NaN` values unmodified for audit fidelity.*

---

## 4. Investigation of `> 512` Sequence Truncation Warnings

- **Count & Location in [train.log](file:///Users/shivanshpandey/Downloads/custom_software/logs/training/lora_8gb_20261206_035957/train.log):**
  - There are exactly `305` `[WARNING] Some sequences are longer than 512 tokens...` lines in `train.log`, grouped into **5 identical bursts of exactly `61` warnings** (length range **`519` to `1,134` tokens**) immediately preceding each of the `5` `val` reports (`lines 14–74`, `91–151`, `162–222`, `239–299`, and `316–376`).
  - **Zero (`0`) warnings occurred during training batches across all `504` iterations.**
- **Comparison vs. Preprocessing Report:** Matches [TRAINING_TRUNCATION_FIX_REPORT.md](file:///Users/shivanshpandey/Downloads/custom_software/docs/TRAINING_TRUNCATION_FIX_REPORT.md) and earlier tokenizer measurements exactly: `train.jsonl` (`502` rows, max `511` tokens) had `0` sequences > `512`, while untouched [valid.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/valid.jsonl) (`115` rows) has exact `61` sequences > `512` (max `1,134` tokens). Every warning originated inside `evaluate()` scanning `valid.jsonl` (`val_batches=-1`).

---

## 5. Held-Out Evaluation Pipeline Results (`122` Prompts, [eval_suite.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/eval/eval_suite.jsonl))

Command executed sequentially (no competing GPU workloads, `temp=0.0`, `top_p=1.0`, `max_tokens=512`):
```bash
.venv/bin/python scripts/evaluate_models.py --prompts-file data/eval/eval_suite.jsonl --max-prompts 0
```

### 5.1 Aggregate Comparison (Base vs. Fine-Tuned)
| Metric | Base Model | Fine-Tuned LoRA | Observed Change |
| --- | ---: | ---: | --- |
| Model Load Time (s) | `1.238` | `1.128` | `-0.110 s` |
| Peak Metal Memory (GB) | `1.2286` | `1.2259` | Essentially identical (`~1.23 GB`) |
| Avg Generation Latency (ms) | `8,800.79` | **`5,635.06`** | **`-35.97%` faster** (shorter, more concise answers) |
| Avg Throughput (tok/s) | `38.22` | **`40.67`** | `+6.41%` (`+2.45 tok/s`) |
| `evaluate_models.py` Python AST Syntax Pass Rate | `0.9556` (`43/45`) | `0.9565` (`44/46`) | Essentially tied (`+0.09%`) |
| Expected Keyword Recall (`11` seed-tagged prompts) | **`0.5000`** | `0.3636` | **`-0.1364` regression** (`1` FT win, `6` ties, `4` Base wins) |
| Held-Out Finite Cross-Entropy Loss (`121` test rows) | `0.862585` (`ppl 2.3693`) | **`0.714663` (`ppl 2.0435`)** | **`-17.15%` loss / `-13.75%` ppl** |

### 5.2 Category-Wise Generation & Multi-Language Validation (`122` Prompts)
*(Plus multi-language syntax validation via `scripts/validate_dataset.validate_assistant_code()` across Python, JavaScript, Node.js, C++, and SQL outputs.)*

| Category (`task_type`) | `n` | Latency B -> FT (ms) | Tok/s B -> FT | Mean Tokens B -> FT (hit-512) | Py AST B -> FT | Validator `verified / unverified / failed` (Base -> FT) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `code_generation` | 21 | 9,153 -> 5,886 | 36.7 -> 38.6 | 324.0 -> 230.0 (`3` -> `1`) | 7/7 -> 6/6 | `10/11/0` -> `8/12/1` |
| `dsa_algorithms` | 20 | 5,788 -> 4,501 | 33.7 -> 35.8 | 205.6 -> 173.3 (`0` -> `0`) | 10/10 -> 10/10 | `19/0/1` -> `20/0/0` |
| `debugging` | 20 | 8,126 -> 5,139 | 38.7 -> 39.3 | 317.9 -> 201.3 (`3` -> `1`) | 9/10 -> 12/12 | `13/5/2` -> `16/2/2` |
| `code_explanation` | 17 | 9,933 -> 7,720 | 41.3 -> 45.1 | 398.6 -> 349.1 (`5` -> `3`) | 7/8 -> 6/8 | `12/3/2` -> `10/5/2` |
| `api_backend` | 15 | 9,078 -> 4,970 | 38.2 -> 40.1 | 356.8 -> 205.1 (`5` -> `3`) | 4/4 -> 4/4 | `7/8/0` -> `7/7/1` |
| `repository_understanding` | 11 | 11,743 -> 4,919 | 38.6 -> 44.1 | 442.5 -> 223.2 (`4` -> `0`) | — | `2/7/2` -> `0/10/1` |
| `unit_testing` | 10 | 9,295 -> 6,995 | 40.6 -> 40.9 | 381.4 -> 292.9 (`4` -> `2`) | 3/3 -> 3/3 | `4/5/1` -> `4/4/2` |
| `bug_detection` | 2 | 5,754 -> 3,425 | 45.8 -> 46.7 | 258.0 -> 160.5 (`0` -> `0`) | — | `2/0/0` -> `2/0/0` |
| `code_debugging` | 2 | 5,466 -> 2,221 | 46.4 -> 45.0 | 252.0 -> 100.5 (`0` -> `0`) | 2/2 -> 2/2 | `2/0/0` -> `2/0/0` |
| `programming_qa` | 2 | 12,786 -> 9,977 | 40.1 -> 51.3 | 512.0 -> 512.0 (`2` -> `2`) | — | `0/1/1` -> `1/1/0` |
| `unit_test_generation` | 2 | 14,024 -> 4,992 | 37.1 -> 50.6 | 495.0 -> 253.5 (`1` -> `0`) | 1/1 -> 1/1 | `2/0/0` -> `1/1/0` |

### 5.3 Multi-Language Breakdown & Observed Qualitative Findings
Across all `122` prompts checked with `validate_assistant_code()`:
- **Aggregate Validator Totals:** Base = `73` verified / `40` unverified / **`9` failed** vs. Fine-Tuned = `71` verified / `42` unverified / **`9` failed**.
- **Per-Language Verification (`Base` vs. `Fine-Tuned`):**
  - `python` (`60`): Base `48/7/5` vs. FT `47/11/2` (`3` fewer Python syntax errors, `0` AST failures in `debugging` `12/12`).
  - `dsa_algorithms` (`20`): FT reached `20/20` (`100%`) verified vs. Base `19/20`.
  - `cpp` (`11`): Base `5/3/3` vs. FT `5/2/4` (e.g., `eval_0044`, `eval_0071` omitted C++ `<algorithm>`/`<vector>`/`<iostream>` headers, likely influenced by headerless `DebugBench` / `LeetCode` snippets in training).
  - `nodejs` (`7`): Base `2/5/0` vs. FT `2/4/1` (`eval_0046` emitted TypeScript type annotations inside a ` ```javascript ` fence).
  - `sql` (`10`): Base `1/9/0` vs. FT `0/9/1` (`eval_0116` referenced non-existent column `c.depth` in generated DDL+SQL).
  - `javascript` (`14`): `13/0/1` vs. `13/0/1`; `react` (`5`): `1/4/0` vs. `1/4/0`; `fastapi` (`2`): `1/1/0` vs. `2/0/0`; `typescript` (`12`): `2/10/0` vs. `0/12/0`.

**Honest Assessment — Do Not Overclaim:**
- **Where FT Improved:** Lower cross-entropy on held-out validation (`0.771 -> 0.660`) and test (`0.863 -> 0.715`), faster & more concise structured answers (`-36%` latency, fewer `512`-token generation cutoffs), `100%` AST/validator pass rates on `dsa_algorithms` (`20/20`) and `debugging` Python AST (`12/12`), and improved keyword recall on `eval_0001` (`0.50 -> 0.75`).
- **Where FT Did NOT Improve or Regressed:** Keyword recall on the `11` seed-checked items dropped (`0.5000 -> 0.3636`), notably on `eval_0006` (`code_debugging`: Base diagnosed the concurrency race condition with `asyncio.Lock` while FT misdiagnosed a non-existent missing `await`), and neither model caught the `eval_0005` (`overlap >= size`) bug. On `eval_0003` (`repository_understanding`), FT hallucinated plausible CLI flags (`--checkpoint-dir`) instead of actual repo helper `ensure_non_destructive_dir` (expected without Phase 11 RAG context). Aggregate multi-language syntax failure count remained `9 / 122` for both models (`95.56%` Base vs `95.65%` FT Python AST pass rate).

---

## 6. Limitations & Recommendations Before Next Phase

1. **Fix `ntoks == 0` Validation/Test `NaN` Vulnerability in Pipeline Scripts (No Code Changes Applied Yet):**
   - `valid.jsonl` (`row 63`, `offset=647`) and `test.jsonl` (`row 15`, `offset=676`) cause `mlx_lm.lora` `0/0 = NaN` at `max_seq_length=512` with `mask_prompt=true`. Note that running `evaluate_models.py --run-test-loss` at `max_seq_length=512` will report `NaN` until either `test.jsonl`/`valid.jsonl` prompt lengths fit under `max_seq_length` (e.g., evaluating `--run-test-loss --max-seq-length 1024`) or `train_lora.py` / `prepare_dataset.py` enforces `prompt_tokens < eval_max_seq_length`.
2. **Evaluate Model Sufficiency vs. Optional Run 2 Before GGUF Conversion:**
   - Run 1 (`1` epoch, `502` rows `<= 512` tokens, `rank=8, num_layers=8, 0.040%` weights) effectively adapted style, conciseness, and held-out perplexity (`2.37 -> 2.04`), but `1` epoch on `0.623M` params was conservative for deeper bug-localization/debugging gains (`eval_0005`, `eval_0006`).
   - **Recommended decision point before Phase 9 (Fuse/GGUF/Ollama):**
     - **Option A:** Proceed to Qwen-to-GGUF conversion & Ollama integration + FastAPI/Qdrant RAG (Phases 9–11) using `qwen2.5-coder-1.5b-lora-v1`, recognizing RAG provides the repository context needed for questions like `eval_0003`.
     - **Option B (Recommended if targeting stronger debugging accuracy):** Approve a Run 2 experiment (e.g., `2` epochs / `~1000` iters, optionally including more `debugging`/`code_debugging` coverage or `rank=16` if memory permits within the measured `1.57 GB` peak Metal envelope — leaving plenty of headroom under `8 GB`) and clean `valid.jsonl` row `63` / run `max_seq_length=768` so validation loss tracks cleanly without `NaN` during training.
3. **Strict C++ Header & JS/TS Fence Discipline:** In any future dataset refresh, ensure `cpp` training examples consistently include standard `#include` headers and `nodejs`/`javascript` fences contain zero TypeScript type syntax (`eval_0046` regression).
