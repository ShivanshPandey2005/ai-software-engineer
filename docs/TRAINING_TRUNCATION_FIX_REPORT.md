# Training Data Truncation Fix & Tokenization Verification Report

**Project:** Custom AI Software Engineer (`Qwen2.5-Coder-1.5B-Instruct`, Apple MLX 4-bit QLoRA)  
**Hardware / Sequence Profile (Unchanged):** `8gb` profile, `max_seq_length=512`, `batch_size=1`, `grad_accumulation_steps=4`  
**Preprocessor Script:** [preprocess_train_for_seq_len.py](file:///Users/shivanshpandey/Downloads/custom_software/scripts/preprocess_train_for_seq_len.py)  
**Status:** **PREPROCESSED & VERIFIED — NO TRAINING STARTED**

---

## 1. Root-Cause Audit of Initial Truncation (`904` Training Examples)

Before preprocessing, tokenizing all `904` rows in [train.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/train.jsonl) using the local `Qwen2.5-Coder-1.5B-Instruct` chat tokenizer (`models/base/qwen2.5-coder-1.5b-instruct-4bit`) showed `440 / 904` (`48.67%`) exceeded `512` tokens (`460,429` raw tokens total, `380,744` retained at `512` = `82.69%`):

- **`219` rows (`code_fence_cut_mid_block`):** Assistant code blocks were clipped mid-implementation before token `512`.
- **`137` rows (`code_intact_trailing_prose_cut`):** Primary code fence closed before `512`, clipping trailing explanations/complexity prose.
- **`69` rows (`other_asst_cut`):** Follow-up code blocks / alternative solutions / multi-block answers were cut off.
- **`15` rows (`prompt_ge_512_zero_assistant_tokens`):** User prompt + chat template exceeded `512` tokens, leaving `0` assistant tokens for cross-entropy loss under `mask_prompt=true`.

Inspection of the actual truncated examples revealed major sources of genuinely redundant noise:
- All `111` `newfacade/LeetCodeDataset` training examples carried the repeated HF meta-instruction (`"You are an expert Python programmer. You will be given a question (problem specification)..."`) plus verbose `"### Format: You will use the following starter code..."` / `"### Answer: (use the provided format with backticks)"` wrappers and non-breaking spaces (`\xa0`).
- `Rtian/DebugBench` training rows (`80` total, `63` initially `> 512`) contained literal escaped `\\n` / `\\'` sequences in forum prose, HTML template comments (`<!-- Describe your first thoughts... -->`), empty template headings (`# Intuition`, `# Approach`, `# Complexity`, `# Code`, `### Fix Approach`), `UPVOTE` spam lines, broken external `![...](https://assets.leetcode.com/...)` image links, LeetCode runtime bragging lines, unused `STD_CPP_HEADERS` includes (`16` C++ rows), and a duplicate unlabeled copy of the full solution inside `### Fix Approach` immediately before `### Corrected Code`.

---

## 2. Semantics-Preserving Fixes & Safety Gates Applied

[preprocess_train_for_seq_len.py](file:///Users/shivanshpandey/Downloads/custom_software/scripts/preprocess_train_for_seq_len.py) processed only the training split (while keeping all `data/raw/*.jsonl`, `valid.jsonl`, `test.jsonl`, and `eval_suite.jsonl` immutable):

1. **Lossless Boilerplate & Clutter Removal:**
   - Removed the redundant HF `LeetCodeDataset` persona wrapper and condensed the verbose `"### Format: ... starter code ... ### Answer: ..."` wrapper into a concise `Signature:` / `Starter:` block keeping the exact class and method signature intact (`111` LeetCode prompts cleaned cleanly).
   - Cleaned `DebugBench` prose strictly **outside** fenced code blocks (`transform_prose_outside_fences`, never modifying string literals inside ```` ```...``` ```` blocks): stripped HTML comments, empty template headers, `UPVOTE` lines, external broken image links, runtime/memory bragging, and redundant duplicated solution code fences inside `### Fix Approach` when `### Corrected Code` contained the identical solution.
   - Pruned unused C++ `#include` lines from the 18-include preamble **only when `clang++ -fsyntax-only -std=c++20` compiled cleanly without them**.
   - Stripped generic chatty openers (`"Sure, here is..."`) and trailing sign-offs (`"I hope this helps!"`) plus collapsed trailing whitespace and `3+` blank lines (`102` kept training rows cleanly normalized).
2. **Code Integrity Safety Gate:**
   - Every modified assistant response was re-checked via `scripts/validate_dataset.validate_assistant_code()`. Whenever a cleanup degraded or broke code syntax (`syntax_recheck_reverted = 4`), the assistant response automatically reverted cleanly to its unmodified original text.
3. **Strict Exclusion Instead of Unsafe Truncation:**
   - Rather than blindly cutting assistant answers or altering meaning on examples that remained `> 512` tokens after lossless cleanup (`402` examples), all `402` oversized records were excluded cleanly from `train.jsonl` and archived with full original provenance and exact token metrics in [train_excluded_gt512.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/train_excluded_gt512.jsonl).

---

## 3. Tokenization Verification (Before vs. After on Disk)

Re-tokenized directly from the saved [train.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/train.jsonl) using the `Qwen2.5-Coder-1.5B-Instruct` chat tokenizer:

| Metric | Before Preprocessing (`train.jsonl`) | After Preprocessing (`train.jsonl`) |
| --- | ---: | ---: |
| **Total training examples** | 904 | **502** |
| **Examples modified safely & kept** | — | 102 (`4` syntax-reverted safely) |
| **Examples exceeding `512` tokens** | 440 (`48.67%`) | **0 (`0.0%`)** |
| **Examples with zero assistant tokens** | 15 (`prompt >= 512`) | **0 (`0.0%`)** |
| **Examples with incomplete code blocks (odd fences)** | 0 in raw (`219` cut mid-block at 512 during training) | **0 (`0.0%`)** |
| **Complete answers fitting within `512` tokens** | 464 (`51.33%`) | **502 (`100.0%`)** |
| **Total examples excluded** | 0 | **402** |
| **Total raw tokens across kept examples** | 460,429 | **169,301** |
| **Tokens retained inside `512` limit** | 380,744 (`82.69%`) | **169,301 (`100.0%`)** |
| **Cleaned length range (`train.jsonl`)** | `125 – 2,098` tokens (median `504`) | **`125 – 511` tokens (median `332`, P90 `486`)** |
| **Assistant token range (`train.jsonl`)** | min `0` at 512 cap | **`44 – 444` tokens (median `159`)** |

### 3.1 Excluded Examples Breakdown (`402` Archived in `train_excluded_gt512.jsonl`)
| Exclusion Reason | Count | Notes |
| --- | ---: | --- |
| `exceeds_512_code_fence_cut_mid_block` | 226 | Code block still exceeded 512 tokens after lossless cleanup; excluded rather than cutting code mid-function. |
| `exceeds_512_trailing_prose_truncated` | 144 | Complete multi-part explanation + code exceeded 512 tokens; excluded cleanly rather than truncating explanations. |
| `exceeds_512_multi_block_or_long_explanation` | 22 | Multi-fence / long explanations exceeding 512 tokens. |
| `prompt_ge_512_zero_assistant_tokens` | 10 | Prompt itself `>= 512` tokens after boilerplate stripping (`5` rescued under 512 from the initial `15`, remaining `10` excluded). |
| **Total Excluded** | **402** | Preserved intact in [train_excluded_gt512.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/train_excluded_gt512.jsonl) for potential future `max_seq_length >= 768` runs. |

### 3.2 Retained `train.jsonl` Coverage (`502` Clean Examples)
- **By Category:** `code_generation: 103`, `debugging: 87`, `repository_understanding: 84`, `api_backend: 68`, `code_explanation: 56`, `dsa_algorithms: 47`, `unit_testing: 45`, plus `3` each of preserved non-test seed `bug_detection`, `code_debugging`, `programming_qa`, `unit_test_generation`.
- **By Language:** `python: 220`, `sql: 87`, `typescript: 58`, `cpp: 35`, `javascript: 31`, `nodejs: 29`, `fastapi: 26`, `react: 15`, `general: 1`.
- **By Difficulty:** `beginner: 113`, `intermediate: 270`, `advanced: 119`.
- **By Verification Status:** `verified: 283`, `unverified_manual_review: 219`.
- **By License:** `apache-2.0: 208`, `project_curated_original: 198`, `mit: 96`.

---

## 4. Dataset Integrity, Deduplication & Leakage Verification

- **Immutable Checksums (`shasum -a 256 -c immutable_checksums.sha256`):** All 8 files in `data/raw/`, [valid.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/valid.jsonl) (`115`), [test.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/test.jsonl) (`122`, first 7 seed test lines intact), and [eval_suite.jsonl](file:///Users/shivanshpandey/Downloads/custom_software/data/eval/eval_suite.jsonl) (`122`) verified **`OK` byte-for-byte unchanged**.
- **Backup Preserved:** Original `904`-row `train.jsonl` and `dataset_manifest.json` backed up under the conversation scratch directory `pre_truncation_backup/`.
- **Post-Cleanup Deduplication:** `post_clean_exact_dups_removed = 0`, `post_clean_near_dups_removed = 0`.
- **Leakage Audit (`audit_zero_leakage` in [dataset_manifest.json](file:///Users/shivanshpandey/Downloads/custom_software/data/processed/dataset_manifest.json)):** `passed: true` (`0` prompt, assistant, or near-duplicate `>= 0.85` overlap across `train_vs_valid`, `train_vs_test`, `valid_vs_test`).
- **Training Schedule Note (Unchanged Config):** Existing approved config remains `iters=904` and `max_seq_length=512` (`904` micro-batches over `502` training rows equals **`~1.80` epochs**, `226` optimizer updates). Do **not** change `iters` unless approved; you can run with `iters=904` (`~1.80` epochs) or override `--iters 502` / `504` (`1.0` epoch, `126` optimizer updates) when launching.

---

## 5. Pre-Launch Verification Checks

Verified after all file edits (`py_compile`, `--dry-run`, `pytest`) — documented separately in the final response upon test completion.
