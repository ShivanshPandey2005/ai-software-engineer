# Dataset Quality Report

## 1. Executive Summary

- **Preserved Seed Dataset (`data/raw/seed_coding_dataset.jsonl`):** `41` examples (unchanged)
- **Expanded Dataset (`data/raw/expanded_*.jsonl`):** `1100` new examples across all 7 target categories
- **Total Raw Pool:** `1141` records (`0` rejected by `prepare_dataset.py`)
- **Processed Splits (`data/processed/`):** Active `train=502` (`904` initial minus `402` excluded `>512` tokens into `train_excluded_gt512.jsonl`), `valid=115`, `test=122` (`7` preserved original test + `115` new held-out test; active splits total `739`)
- **Zero-Leakage Audit:** `passed=True` (`0` prompt, assistant, or near-duplicate overlap across `train`/`valid`/`test`)
- **Preserved Test Integrity:** First `7` lines of `data/processed/test.jsonl` match original held-out test set verbatim (`prefix_exact_match=True`), with `0` overlap in `train` and `0` in `valid`.

## 2. Total Examples per Category

### Expanded Dataset Targets (`1,100` New Examples)

| Category (`task_category`) | Count | Target | Verified | Unverified (Manual Review) |
| --- | ---: | ---: | ---: | ---: |
| `code_generation` | 200 | 200 | 119 | 81 |
| `debugging` | 200 | 200 | 181 | 19 |
| `dsa_algorithms` | 200 | 200 | 200 | 0 |
| `code_explanation` | 150 | 150 | 129 | 21 |
| `unit_testing` | 100 | 100 | 85 | 15 |
| `api_backend` | 150 | 150 | 96 | 54 |
| `repository_understanding` | 100 | 100 | 0 | 100 |
| **Total Expanded** | **1100** | **1100** | **810** | **290** |

### Combined Processed Corpus by `task_type` (`1,141` Examples: Seed + Expanded)

| Category | Overall | Train | Valid | Test |
| --- | ---: | ---: | ---: | ---: |
| `api_backend` | 150 | 68 | 15 | 15 |
| `bug_detection` | 6 | 3 | 1 | 2 |
| `code_debugging` | 6 | 3 | 1 | 2 |
| `code_explanation` | 156 | 56 | 16 | 17 |
| `code_generation` | 206 | 103 | 20 | 21 |
| `debugging` | 200 | 87 | 20 | 20 |
| `dsa_algorithms` | 200 | 47 | 20 | 20 |
| `programming_qa` | 6 | 3 | 1 | 2 |
| `repository_understanding` | 105 | 84 | 10 | 11 |
| `unit_test_generation` | 6 | 3 | 1 | 2 |
| `unit_testing` | 100 | 45 | 10 | 10 |

## 3. Language & Stack Distribution

| Language / Stack | Expanded (`1,100`) | Combined Overall (`1,141`) | Standalone Verified | Unverified (Manual Review) |
| --- | ---: | ---: | ---: | ---: |
| `python` | 534 | 568 | 509 | 59 |
| `cpp` | 121 | 121 | 107 | 14 |
| `javascript` | 117 | 117 | 115 | 2 |
| `sql` | 109 | 110 | 13 | 97 |
| `typescript` | 94 | 98 | 0 | 98 |
| `nodejs` | 55 | 55 | 40 | 15 |
| `fastapi` | 41 | 41 | 40 | 1 |
| `react` | 29 | 29 | 2 | 27 |
| `general` | 0 | 2 | 0 | 2 |

## 4. Difficulty Distribution

| Difficulty | Expanded (`1,100`) | Combined Overall (`1,141`) |
| --- | ---: | ---: |
| `beginner` | 186 | 186 |
| `intermediate` | 483 | 524 |
| `advanced` | 431 | 431 |

## 5. Duplicate & Near-Duplicate Filtering

| Stage & Check | Count | Notes |
| --- | ---: | --- |
| Builder (`build_expanded_dataset.py`) exact SHA-256 duplicates rejected | 15 | Normalized prompt/assistant collisions filtered against seed/test & candidate pool |
| Builder (`build_expanded_dataset.py`) near-duplicates rejected (`Jaccard >= 0.85`) | 7 | 5-gram shingle collisions filtered prior to writing `data/raw/` |
| Prep (`prepare_dataset.py`) exact pair duplicates removed | 0 | Verified zero duplicate pairs in `data/raw/` |
| Prep (`prepare_dataset.py`) exact user-prompt duplicates removed | 0 | Verified zero duplicate prompts in `data/raw/` |
| Prep (`prepare_dataset.py`) near-duplicates removed | 0 | Verified zero near-duplicate collisions across `data/raw/` |
| Prep (`prepare_dataset.py`) excluded by preserved test set | 7 | The 7 original seed rows reserved verbatim in `test.jsonl` |

## 6. Syntax & Execution Validation Results

Standalone assistant validation (`scripts/validate_dataset.py`) across all `1141` records:

- **Verified (`verification_status="verified"`):** `826`
  - Python (`ast.parse` + `compile`): `509` Python + `40` FastAPI
  - JavaScript / Node.js (`node --check` ESM/CJS): `115` JavaScript + `40` Node.js + `2` React plain-JS
  - C++20 (`clang++ -fsyntax-only -std=c++20`): `107` C++
  - Standalone SQL (`sqlite3 :memory:` with embedded DDL): `13` SQL
- **Unverified / Flagged for Manual Review (`verification_status="unverified_manual_review"`):** `315`
  - `architecture_prose_only`: `100` (expanded `repository_understanding` architectural Q&A)
  - `typescript_react_no_local_tsc`: `94` (TypeScript / React TSX / JSX snippets — `tsc` is not installed locally)
  - `sql_standalone_or_postgres_dialect`: `83` (SQL without inline `CREATE TABLE` DDL in assistant block, or PostgreSQL-specific syntax; `55` of these from `gretelai/synthetic_text_to_sql` executed cleanly against prompt `sql_context` in `sqlite3 :memory:`)
  - `conceptual_prose_no_fenced_code`: `38` (conceptual prose answers with no fenced code block)
  - `other_manual_review`: `0`
- **Additional Subprocess Execution Verification (`build_expanded_dataset.py`):**
  - `newfacade/LeetCodeDataset` Python DSA (`check(candidate)` harness passed): `135` examples
  - `Rtian/DebugBench` Python debugging (`solution` passed `check(candidate)` AND `buggy_code` failed syntax/tests): `80` examples
  - `gretelai/synthetic_text_to_sql` SQL queries (executed in `sqlite3 :memory:` with prompt `sql_context`): `55` examples

## 7. Train / Validation / Test Splits & Leakage Audit

| Split | File | Record Count | Preserved Seed Test Overlap |
| --- | --- | ---: | ---: |
| Train (active `<=512` tokens) | `data/processed/train.jsonl` | 502 | 0 |
| Train (excluded `>512` tokens) | `data/processed/train_excluded_gt512.jsonl` | 402 | 0 |
| Validation | `data/processed/valid.jsonl` | 115 | 0 |
| Test | `data/processed/test.jsonl` | 122 | 7 (lines 1-7 identical) |
| Eval Suite | `data/eval/eval_suite.jsonl` | 122 | 7 (lines 1-7 match `eval_0001..eval_0007`) |

| Pairwise Audit | User Prompt Exact Overlap | Assistant Exact Overlap | Near-Duplicate Overlap (`>=0.85`) |
| --- | ---: | ---: | ---: |
| `train_vs_valid` | 0 | 0 | 0 |
| `train_vs_test` | 0 | 0 | 0 |
| `valid_vs_test` | 0 | 0 | 0 |

## 8. Source Attribution, Licensing & Screening Counts

| Source Family | Count | License | Revision / Commit SHA |
| --- | ---: | --- | --- |
| `curated_api_exp:polyglot` | 35 | `project_curated_original` | `local_curated` |
| `curated_dbg:polyglot` | 30 | `project_curated_original` | `local_curated` |
| `curated_repo:db_cicd_4` | 25 | `project_curated_original` | `local_curated` |
| `curated_repo:fullstack_2` | 25 | `project_curated_original` | `local_curated` |
| `curated_repo:node_cpp_3` | 25 | `project_curated_original` | `local_curated` |
| `curated_repo:py_1` | 25 | `project_curated_original` | `local_curated` |
| `curated_shard:cg_sql_1` | 20 | `project_curated_original` | `local_curated` |
| `curated_ut:polyglot` | 30 | `project_curated_original` | `local_curated` |
| `hf:Rtian/DebugBench` | 100 | `apache-2.0` | `f474dcd2ad92` |
| `hf:gretelai/synthetic_text_to_sql` | 55 | `apache-2.0` | `740ab236e645` |
| `hf:ise-uiuc/Magicoder-OSS-Instruct-75K` | 258 | `mit` | `5f839b1f368a` |
| `hf:m-a-p/CodeFeedback-Filtered-Instruction` | 337 | `apache-2.0` | `a08c213a9748` |
| `hf:newfacade/LeetCodeDataset` | 135 | `apache-2.0` | `215604aeed66` |
| `raw:seed_coding_dataset.jsonl` (preserved) | 41 | `project_curated_original` | `local_seed` |

### Candidate Screening Rejections (`build_expanded_dataset.py`)

| Rejection Reason | Count |
| --- | ---: |
| `cleanliness_or_length` | 476 |
| `debugbench_py_sol_exec_failed` | 41 |
| `duplicate_or_near_duplicate` | 22 |
| `gretel_sql_exec_failed` | 299 |
| `leetcode_exec_failed` | 5 |
| `syntax_validation_failed` | 736 |
| `unverified_when_required` | 8 |

### Artifact SHA-256 Checksums

- `train.jsonl`: `4b4caaceb058f274023ef2e6fe82c0fa9b948c20247dd22fa723796e7d50c35c`
- `valid.jsonl`: `0004be630ca66e3b3ea30a23fdaf15033b62607dcf35bbd4cdf5d09858c2d66b`
- `test.jsonl`: `06011c4830c5d9abb297e1e70c6b0621e1592486fcfc5255267e3cfe6a35829c`
- `eval_suite.jsonl`: `47fa1e594f2f1a43659273f286a5c954b880402f1725e9a2dbf704bbcad0d668`
- `train_excluded_gt512.jsonl`: `4e7f4c3fd9fff57f1d66831e8834618bb122b8681f705071089e37d146e2fc69`
