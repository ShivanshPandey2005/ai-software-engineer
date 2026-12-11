# Final Approved Training Configuration Report

**Project:** Custom AI Software Engineer (`Qwen2.5-Coder-1.5B-Instruct`, Apple MLX 4-bit QLoRA)  
**Target Host:** Apple A18 Pro (`6` cores, `arm64`, `8.0 GB` unified memory, `Darwin 26.7.1`)  
**Status:** **CONFIGURED & VALIDATED — TRAINING NOT STARTED (AWAITING EXPLICIT LAUNCH APPROVAL)**

---

## 1. Exact Approved Configuration

Configured across [configs/lora_qwen2.5_coder_1.5b.yaml](file:///Users/shivanshpandey/Downloads/custom_software/configs/lora_qwen2.5_coder_1.5b.yaml), [.env](file:///Users/shivanshpandey/Downloads/custom_software/.env), [.env.example](file:///Users/shivanshpandey/Downloads/custom_software/.env.example), and [scripts/train_lora.py](file:///Users/shivanshpandey/Downloads/custom_software/scripts/train_lora.py), and verified via `.venv/bin/python scripts/train_lora.py --dry-run` (exit `0`):

```yaml
model: /Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit
train: true
fine_tune_type: lora
data: /Users/shivanshpandey/Downloads/custom_software/data/processed
seed: 42
batch_size: 1
grad_accumulation_steps: 4
grad_checkpoint: true
max_seq_length: 512
iters: 904
learning_rate: 0.0001
val_batches: -1
steps_per_report: 10
steps_per_eval: 150
save_every: 100
mask_prompt: true
num_layers: 8
adapter_path: /Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1
lora_parameters:
  keys:
  - self_attn.q_proj
  - self_attn.k_proj
  - self_attn.v_proj
  - self_attn.o_proj
  rank: 8
  scale: 20.0
  dropout: 0.05
```

- **Epoch & Step Schedule:**
  - `iters=904` at `batch_size=1` executes **exactly 1 full pass** across the `904` training rows and stops cleanly after `904` micro-batches (a second epoch is **not** triggered automatically).
  - `grad_accumulation_steps=4` (`904 % 4 == 0`) performs **`226` optimizer updates** cleanly with zero leftover unapplied gradients.
  - `steps_per_eval=150` verified compatible with `mlx_lm.tuner.trainer.train()` (`if val_dataset and (it == 1 or it % args.steps_per_eval == 0 or it == args.iters):`), triggering **`8` full validation passes** (`val_batches=-1` across all `115` validation rows) at iterations `1, 150, 300, 450, 600, 750, 900, 904`.
  - `save_every=100` writes numbered checkpoints `0000100_adapters.safetensors` through `0000900_adapters.safetensors` plus final `adapters.safetensors` inside the isolated directory `/Users/shivanshpandey/Downloads/custom_software/models/adapters/qwen2.5-coder-1.5b-lora-v1` (verified absent beforehand: `Target adapter exists already = False`).
  - `--smoke-test --dry-run` re-verified unchanged behavior targeting `models/adapters/smoke_test_v2` (`iters=1`, `grad_accumulation_steps=1`, `val_batches=2`).

---

## 2. Exact Data Paths & Preservation Verification

| Artifact / Split | Exact File Path | Row Count | SHA-256 | Notes |
| --- | --- | ---: | --- | --- |
| **Train** | `/Users/shivanshpandey/Downloads/custom_software/data/processed/train.jsonl` | 904 | `cd9f553d3045a893114215a3e46a371b58ee29f6709eb0a8cbbc8cd8f61c7848` | Updated row `42` with unambiguous JSX closing brace (`SampleComponent`) |
| **Validation** | `/Users/shivanshpandey/Downloads/custom_software/data/processed/valid.jsonl` | 115 | `0004be630ca66e3b3ea30a23fdaf15033b62607dcf35bbd4cdf5d09858c2d66b` | Unchanged byte-for-byte |
| **Test** | `/Users/shivanshpandey/Downloads/custom_software/data/processed/test.jsonl` | 122 | `06011c4830c5d9abb297e1e70c6b0621e1592486fcfc5255267e3cfe6a35829c` | Unchanged byte-for-byte (`0 / 122` in train/valid; lines `1–7` preserved) |
| **Eval Suite** | `/Users/shivanshpandey/Downloads/custom_software/data/eval/eval_suite.jsonl` | 122 | `47fa1e594f2f1a43659273f286a5c954b880402f1725e9a2dbf704bbcad0d668` | Unchanged byte-for-byte |
| **Preserved Seed Raw** | `/Users/shivanshpandey/Downloads/custom_software/data/raw/seed_coding_dataset.jsonl` | 41 | `fdba3fd07d2747b7825b2f9896f4ef23c458bb3c724c55b839713eab8b4a6bbf` | Unchanged byte-for-byte |
| **Base Model** | `/Users/shivanshpandey/Downloads/custom_software/models/base/qwen2.5-coder-1.5b-instruct-4bit` | — | — | Preserved untouched (`Dec 6 06:40`, `839M`) |
| **Smoke Adapter v1** | `/Users/shivanshpandey/Downloads/custom_software/models/adapters/smoke_test_v1` | — | — | Preserved untouched (`Dec 6 06:41`, `4.8M`) |
| **Smoke Adapter v2** | `/Users/shivanshpandey/Downloads/custom_software/models/adapters/smoke_test_v2` | — | — | Preserved untouched (`Dec 6 06:46`, `4.8M`) |

- **Strict Test Exclusion:** Checked pairwise SHA-256 and 5-gram shingle overlap directly: `test.jsonl` vs `train.jsonl` has **`0` exact prompt overlaps, `0` assistant overlaps, and `0` near-duplicate overlaps (`>= 0.85`)**; `test.jsonl` vs `valid.jsonl` also has `0` overlap.
- **Provenance & Licensing Preserved:** All `1,100` expanded raw records retain explicit `source`, `license` (`apache-2.0: 627`, `mit: 258`, `project_curated_original: 215`), `source_revision`, and `source_url` metadata in [data/raw/expanded_*.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/raw/expanded_code_generation.jsonl).

---

## 3. Truncation Analysis (`max_seq_length=512` on `904` Train Rows)

`train.jsonl` was **not** rewritten or pre-truncated (`raw_tokens = 460,429`, `retained_at_512 = 380,744` tokens = `82.7%`). Tokenizing all `904` training examples with `Qwen2.5-Coder-1.5B-Instruct`'s chat template shows **`440 / 904` (`48.67%`)** exceed `512` tokens:

### 3.1 Distribution of the `440` Truncated Examples
- **By Token Length Bucket:** `513–600`: `130` (`29.5%`), `601–768`: `206` (`46.8%`), `769–1024`: `88` (`20.0%`), `>1024`: `16` (`3.6%`).
- **By Category:** `dsa_algorithms`: `130`, `debugging`: `94`, `code_explanation`: `67`, `code_generation`: `62`, `api_backend`: `52`, `unit_testing`: `35`.
- **By Language:** `python`: `257`, `cpp`: `71`, `javascript`: `60`, `typescript`: `18`, `nodejs`: `16`, `fastapi`: `7`, `react`: `6`, `sql`: `5`.

### 3.2 What Content Is Lost Under Right-Truncation
Mean assistant token fraction retained across the `440` truncated rows is **`57.41%`**:

| Impact Classification | Count (`440`) | Loss Impact under `mask_prompt=true` |
| --- | ---: | --- |
| `code_fence_cut_mid_block` | 219 | Assistant code block cuts off mid-implementation (odd ``` count before token 512), losing helper functions, return paths, edge-case branches, or closing assertions. |
| `code_intact_trailing_prose_cut` | 137 | Primary code block completes cleanly before token 512; only trailing complexity/usage narrative is clipped. |
| `other_asst_cut` (multi-block) | 69 | First code block finishes cleanly, while subsequent code/test blocks or follow-up variants truncate. |
| `prompt_ge_512_zero_asst` | 15 | Prompt alone uses `519–979` tokens (`10` LeetCode Python DSA, `1` DebugBench Python, `1` JS DSA, `2` Python/FastAPI backend, `1` JS debug). **Zero assistant tokens contribute to loss** on pass 1 unless sequence length is raised later. |

### 3.3 Suggested Safe Preprocessing Improvements (Separate, Not Applied Yet)
1. **Strip Remaining Boilerplate Prefixes on Prompt-Heavy HF Rows:** `9` of the `15` `prompt >= 512` examples retain the 34-token `"You are an expert Python programmer..."` LeetCode header because of spacing variations; stripping verbose wrapper phrasing before tokenization reclaims prompt budget cleanly.
2. **Optional Follow-Up `max_seq_length=768` / `1024` Pass (Run-2 Candidate):** Raising `max_seq_length` from `512` to `768` would retain full context for all `130` (`513–600`) and `206` (`601–768`) examples (`76.4%` of truncated examples) once peak Metal memory headroom during pass 1 (`512`) is confirmed on hardware.
3. **Condense Oversized Prompts (>512 tokens) Without Altering Core Code:** For future dataset revisions (`v2`), trim redundant problem prose/test-case examples on prompts exceeding `450` tokens so at least `150–250` assistant completion tokens remain unclipped at `512`.

---

## 4. Dataset Quality Review (`246` Unverified Train & `115` Valid Rows)

### 4.1 Unverified Training Examples (`246 / 904`)
Every unverified training record was audited and intentionally retained (`0` silently discarded):
- `architecture_prose_only` (`81`): `30` Python, `21` TypeScript, `10` C++, `10` Node.js, `10` SQL (`repository_understanding` design/CI/deployment scenarios).
- `typescript_react_no_local_tsc` (`70`): `51` TypeScript, `19` React JSX/TSX (no `tsc` installed locally).
- `sql_runtime_executed_with_prompt_ddl` (`44`): SQL queries whose DDL lives in the prompt; all `44` executed cleanly in `sqlite3 :memory:` during assembly.
- `sql_standalone_or_postgres_dialect` (`25`): Valid standalone SQL (`17` cohort-wide) and PostgreSQL syntax queries.
- `conceptual_prose_no_fenced_code` (`26`): `12` Python, `4` TypeScript, `2` C++, `2` JS, `2` SQL, `1` FastAPI, `1` Node.js, `1` React, `1` General prose explanations.

**JSX Fix Applied cleanly:**
- Inspected [expanded_code_generation.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/raw/expanded_code_generation.jsonl#L139) (`train.jsonl` line `42`, React HOC example): `class SampleComponent` cleanly showed `render()` closing `}` without closing the class body before `const EnhancedSampleComponent = withLoading(SampleComponent);`. Fixed unambiguously to add the missing closing class brace `}` and recorded `fixed_jsx_closing_brace` in `verification_notes`. Regenerating splits kept `valid.jsonl`, `test.jsonl`, `eval_suite.jsonl`, and `seed_coding_dataset.jsonl` byte-identical.

### 4.2 Validation Set Review (`115` Total: `88` Verified, `27` Unverified)
- **By Category (`115`):** `code_generation: 20`, `debugging: 20`, `dsa_algorithms: 20`, `code_explanation: 16`, `api_backend: 15`, `repository_understanding: 10`, `unit_testing: 10`, plus `1` each of seed `bug_detection`, `code_debugging`, `programming_qa`, `unit_test_generation`.
- **Unverified Breakdown (`27`):** `architecture_prose_only: 9` (`4` TS, `3` Python, `1` Node.js, `1` SQL), `typescript_react_no_local_tsc: 9` (`6` TS, `3` React), `sql_runtime_executed_with_prompt_ddl: 4`, `conceptual_prose_no_fenced_code: 3` (`python`), `sql_standalone_or_postgres_dialect: 2`.
- All `115` validation rows are clean, disjoint from train/test, and representative across all categories/languages.

---

## 5. Hardware & Resource Estimates (`iters=904`, `steps_per_eval=150`)

- **Host Status:** Apple A18 Pro (`8.0 GB` unified RAM, `43%` free memory percentage during idle inspection), **`44.72 GB` free disk**, **`[]` active conflicting processes**.
- **Estimated Peak Metal Memory:** **`~1.5 GB – 2.2 GB`** (extrapolated from `1.1331 GB` observed in `smoke_test_20261206_011608` [summary.json](file:///Users/shivanshpandey/Downloads/custom_software/logs/training/smoke_test_20261206_011608/summary.json), accounting for full `512`-token sequences under `grad_checkpoint=true` and `grad_accumulation_steps=4`).
- **Estimated Runtime:** **`~64 – 79 minutes`** total:
  - Training (`904` micro-batches at average `421.2` capped tokens/row, `~80–120 tok/s` around `98.09 tok/s` observed in smoke test): `~57 – 68 minutes`.
  - Validation (`8` full passes × `115` rows at `val_batches=-1` and `steps_per_eval=150`): `~7 – 11 minutes`.
- **Estimated Disk Footprint:** **`~25 MB`** (`9` numbered checkpoints + final `adapters.safetensors` × `2.38 MiB` + `adapter_config.json` + JSONL/log artifacts inside `logs/training/`).

---

## 6. Verification Results & Pre-Launch Blockers

### Verified Checks (Executed After All Code, Config & Dataset Edits)
- `.venv/bin/python -m py_compile scripts/*.py tests/*.py`: exited `0`.
- `.venv/bin/python scripts/train_lora.py --dry-run`: exited `0` (verified `iters=904`, `steps_per_eval=150`, `val_batches=-1`, `save_every=100`, `8gb` settings).
- `.venv/bin/python scripts/train_lora.py --smoke-test --dry-run`: exited `0`.
- `.venv/bin/python -m pytest -v tests/test_pipeline_scripts.py`: **`7 passed in 99.72s`** (full suite passed after updating config/test/dataset edits, prior to authoring this Markdown report).

### Known Operational Notes / Blockers Before Launch
1. **Host Memory Hygiene (Operational Precaution, Not Code Blocker):** On an `8.0 GB` unified-memory Mac currently showing `43%` system-wide free memory and swap activity, close unnecessary desktop apps/browsers/Docker before launching training so peak Metal allocation (`~1.5–2.2 GB`) runs without swap thrashing.
2. **`max_seq_length=512` Prompt Truncation Note:** `15` training examples with `prompt >= 512` tokens will train zero assistant tokens during this pass; this is expected and accepted for safe `8 GB` memory stability on Run 1.
3. **Explicit Approval Required:** Training will run cleanly via `.venv/bin/python scripts/train_lora.py` only after your explicit go-ahead.
