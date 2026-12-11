"""Verification tests for dataset prep, training precedence, Rich/legacy log parsing, smoke-test config, and evaluation.

Uses temporary directories and monkeypatching so real `data/processed`, `models/`, and `logs/` remain untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import config, convert_model, evaluate_models, inspect_env, prepare_dataset, preprocess_train_for_seq_len, train_lora, validate_dataset


def test_prepare_dataset_end_to_end_zero_leakage(tmp_path: Path) -> None:
    """Validate real seed dataset preparation into temp dirs without modifying workspace splits."""
    out_dir = tmp_path / "processed"
    eval_dir = tmp_path / "eval"

    rc = prepare_dataset.main(
        [
            "--input-dir",
            "data/raw",
            "--output-dir",
            str(out_dir),
            "--eval-dir",
            str(eval_dir),
        ]
    )
    assert rc == 0

    train_lines = (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
    valid_lines = (out_dir / "valid.jsonl").read_text(encoding="utf-8").splitlines()
    test_lines = (out_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(train_lines) > 0
    assert len(valid_lines) > 0
    assert len(test_lines) > 0

    manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["leakage_audit"]["passed"] is True
    for check in manifest["leakage_audit"]["checks"].values():
        assert check["user_prompt_overlap"] == 0
        assert check["assistant_overlap"] == 0
        assert check["near_duplicate_overlap"] == 0

    with pytest.raises(FileExistsError):
        prepare_dataset.main(
            [
                "--input-dir",
                "data/raw",
                "--output-dir",
                str(out_dir),
                "--eval-dir",
                str(eval_dir),
            ]
        )

    eval_rc = evaluate_models.main(
        [
            "--prompts-file",
            str(eval_dir / "eval_suite.jsonl"),
            "--smoke-test",
            "--dry-run",
        ]
    )
    assert eval_rc == 0


def test_deduplication_catches_exact_and_near_duplicates(tmp_path: Path) -> None:
    """Verify exact and near-duplicate coding prompts are filtered before splitting."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    records = [
        {
            "task_type": "code_generation",
            "instruction": "Write a Python function to reverse a linked list iteratively.",
            "output": "def reverse_list(head):\n    prev = None\n    while head:\n        nxt = head.next\n        head.next = prev\n        prev = head\n        head = nxt\n    return prev",
        },
        {
            "task_type": "code_generation",
            "instruction": "Write a Python function to reverse a linked list iteratively!",
            "output": "def reverse_list(head): return None  # duplicate prompt",
        },
        {
            "task_type": "bug_detection",
            "instruction": "Find the bug in `def f(x=[]): x.append(1); return x`.",
            "output": "Mutable default list argument is shared across calls in Python.",
        },
        {
            "task_type": "code_explanation",
            "instruction": "Explain how Python asyncio EventLoop schedules coroutines.",
            "output": "An event loop multiplexes non-blocking I/O and resumes suspended coroutines.",
        },
    ]
    (raw_dir / "sample.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )

    examples, rejected = prepare_dataset.load_raw_examples(raw_dir, min_assistant_chars=20, max_conversation_chars=8000)
    assert len(examples) == 4
    assert rejected == []

    deduped, stats = prepare_dataset.deduplicate_examples(examples, near_dup_threshold=0.85)
    assert len(deduped) == 3
    assert stats["near_dups"] == 1


def test_train_lora_precedence_smoke_test_and_profiles(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify CLI > (.env or explicit YAML) > profile precedence, 8gb unchanged, and smoke_test_v2."""
    monkeypatch.setattr(train_lora, "load_env_file", lambda env_path=None: None)
    monkeypatch.setattr(config, "load_env_file", lambda env_path=None: None)
    for env_key in (
        "MEMORY_PROFILE",
        "SMOKE_TEST_ADAPTER_DIR",
        "LORA_MAX_SEQ_LENGTH",
        "LORA_BATCH_SIZE",
        "LORA_GRAD_ACCUM_STEPS",
        "LORA_NUM_LAYERS",
        "LORA_RANK",
        "LORA_ITERS",
    ):
        monkeypatch.delenv(env_key, raising=False)

    # 1. Normal 8gb profile must retain memory settings and approved iters=504 / steps_per_eval=150
    profile_8, cfg_8 = train_lora.build_resolved_config(train_lora.parse_args([]))
    assert profile_8 == "8gb"
    assert cfg_8["max_seq_length"] == 512
    assert cfg_8["batch_size"] == 1
    assert cfg_8["grad_accumulation_steps"] == 4
    assert cfg_8["grad_checkpoint"] is True
    assert cfg_8["num_layers"] == 8
    assert cfg_8["lora_parameters"]["rank"] == 8
    assert cfg_8["lora_parameters"]["scale"] == pytest.approx(20.0)
    assert cfg_8["lora_parameters"]["dropout"] == pytest.approx(0.05)
    assert cfg_8["learning_rate"] == pytest.approx(1e-4)
    assert cfg_8["iters"] == 504
    assert cfg_8["steps_per_eval"] == 150
    assert cfg_8["save_every"] == 100
    assert cfg_8["val_batches"] == -1

    # 2. Explicit --profile 16gb switches hardware settings over default YAML
    profile_16, cfg_16 = train_lora.build_resolved_config(train_lora.parse_args(["--profile", "16gb"]))
    assert profile_16 == "16gb"
    assert cfg_16["max_seq_length"] == 2048
    assert cfg_16["batch_size"] == 2
    assert cfg_16["grad_accumulation_steps"] == 4
    assert cfg_16["num_layers"] == 16
    assert cfg_16["lora_parameters"]["rank"] == 16

    # 3. .env override beats default YAML, and CLI beats .env
    monkeypatch.setenv("LORA_MAX_SEQ_LENGTH", "768")
    _, cfg_env = train_lora.build_resolved_config(train_lora.parse_args([]))
    assert cfg_env["max_seq_length"] == 768

    _, cfg_cli = train_lora.build_resolved_config(train_lora.parse_args(["--max-seq-length", "640"]))
    assert cfg_cli["max_seq_length"] == 640

    # 4. Explicit custom YAML overrides .env defaults
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text("iters: 75\nval_batches: 3\nmax_seq_length: 384\n", encoding="utf-8")
    monkeypatch.setenv("LORA_ITERS", "300")
    _, cfg_yaml = train_lora.build_resolved_config(train_lora.parse_args(["--config", str(custom_yaml)]))
    assert cfg_yaml["iters"] == 75
    assert cfg_yaml["val_batches"] == 3
    assert cfg_yaml["max_seq_length"] == 384

    # 5. --smoke-test uses isolated smoke_test_v2, iters=1, and grad_accumulation_steps=1
    monkeypatch.delenv("LORA_MAX_SEQ_LENGTH", raising=False)
    monkeypatch.delenv("LORA_ITERS", raising=False)
    _, cfg_smoke = train_lora.build_resolved_config(train_lora.parse_args(["--smoke-test"]))
    assert cfg_smoke["adapter_path"].endswith("models/adapters/smoke_test_v2")
    assert cfg_smoke["iters"] == 1
    assert cfg_smoke["grad_accumulation_steps"] == 1
    assert cfg_smoke["batch_size"] == 1
    assert cfg_smoke["save_every"] == 1
    assert cfg_smoke["steps_per_report"] == 1
    assert cfg_smoke["steps_per_eval"] == 1
    assert cfg_smoke["val_batches"] == 2
    assert cfg_smoke["max_seq_length"] == 512

    assert train_lora.main(["--smoke-test", "--dry-run"]) == 0


def test_rich_table_and_legacy_log_parsing(tmp_path: Path) -> None:
    """Verify MLX-LM 0.32.2 Rich table lines, ANSI escapes, legacy lines, and summary nulls."""
    rich_val = "\x1b[90m     1\x1b[0m    \x1b[35mval\x1b[0m \x1b[1m3.511\x1b[0m    \x1b[90m2.02s\x1b[0m"
    parsed_rval = train_lora.parse_mlx_log_line(rich_val)
    assert parsed_rval is not None
    assert parsed_rval["event"] == "val"
    assert parsed_rval["iter"] == 1
    assert parsed_rval["val_loss"] == pytest.approx(3.511)
    assert parsed_rval["val_took_s"] == pytest.approx(2.02)
    assert parsed_rval["peak_mem_gb"] is None

    rich_train_down = "     1    1.063 ▼       45      0.1k"
    parsed_rt1 = train_lora.parse_mlx_log_line(rich_train_down)
    assert parsed_rt1 is not None
    assert parsed_rt1["event"] == "train"
    assert parsed_rt1["iter"] == 1
    assert parsed_rt1["train_loss"] == pytest.approx(1.063)
    assert parsed_rt1["tok_sec"] == pytest.approx(45.0)
    assert parsed_rt1["trained_tokens"] == 100
    assert parsed_rt1["lr"] is None
    assert parsed_rt1["peak_mem_gb"] is None

    rich_train_up = "\x1b[90m   100\x1b[0m    \x1b[33m0.842 ▲\x1b[0m    1,245     14.2k"
    parsed_rt2 = train_lora.parse_mlx_log_line(rich_train_up)
    assert parsed_rt2 is not None
    assert parsed_rt2["iter"] == 100
    assert parsed_rt2["train_loss"] == pytest.approx(0.842)
    assert parsed_rt2["tok_sec"] == pytest.approx(1245.0)
    assert parsed_rt2["trained_tokens"] == 14200

    # Non-metric UI chrome lines must return None
    assert train_lora.parse_mlx_log_line("  iter   train_loss     tok/s     tokens") is None
    assert train_lora.parse_mlx_log_line("train ██████████████████████████████ 100% ·     1/1") is None
    assert train_lora.parse_mlx_log_line("  save  0000001_adapters.safetensors") is None

    # Legacy plain-text format still parses
    legacy_train = (
        "Iter 100: Train loss 1.425, Learning Rate 1.000e-04, "
        "It/sec 0.812, Tokens/sec 310.4, Trained Tokens 12450, Peak mem 3.210 GB"
    )
    parsed_lt = train_lora.parse_mlx_log_line(legacy_train)
    assert parsed_lt is not None
    assert parsed_lt["iter"] == 100
    assert parsed_lt["train_loss"] == pytest.approx(1.425)
    assert parsed_lt["peak_mem_gb"] == pytest.approx(3.21)

    legacy_val = "Iter 100: Val loss 1.380, Val took 4.125s"
    parsed_lv = train_lora.parse_mlx_log_line(legacy_val)
    assert parsed_lv is not None
    assert parsed_lv["val_loss"] == pytest.approx(1.380)

    # Summary helper preserves real values and leaves unavailable fields None
    summary = train_lora.build_training_summary(
        run_name="test_run",
        profile_name="8gb",
        smoke_test=True,
        exit_code=0,
        duration_seconds=5.0,
        resolved={"model": "m", "adapter_path": "a"},
        resolved_config_path=tmp_path / "cfg.yaml",
        raw_log_path=tmp_path / "train.log",
        metrics_jsonl_path=tmp_path / "metrics.jsonl",
        events=[parsed_rval, parsed_rt1],
        fallback_peak_mem_gb=2.145,
    )
    assert summary["initial_train_loss"] == pytest.approx(1.063)
    assert summary["best_val_loss"] == pytest.approx(3.511)
    assert summary["avg_tokens_per_sec"] == pytest.approx(45.0)
    assert summary["peak_mem_gb"] == pytest.approx(2.145)


def test_process_conflict_detector_and_cli_commands(tmp_path: Path) -> None:
    """Verify conflict detection, modern mlx_lm subcommands, and eval smoke settings."""
    fake_ps = "\n".join(
        [
            "  101 /usr/local/bin/ollama serve",
            "  202 /Users/dev/.venv/bin/python -m mlx_lm lora --config foo.yaml",
            "  303 /usr/local/bin/qdrant --config-path qdrant.yaml",
            "  404 /opt/homebrew/bin/python3.12 -m pytest -v",
            "  505 /bin/zsh -c ls",
        ]
    )
    conflicts = config.parse_conflicting_processes(fake_ps, exclude_pids={404})
    assert [(pid, label) for pid, label, _ in conflicts] == [
        (101, "Ollama server/inference"),
        (202, "MLX-LM job"),
        (303, "Qdrant vector DB"),
    ]

    conv_cmd = convert_model.build_convert_command(convert_model.parse_args(["--dry-run"]))
    assert conv_cmd[1:4] == ["-m", "mlx_lm", "convert"]

    eval_cmd = evaluate_models.build_test_loss_command(
        base_model_dir=Path("models/base/test"),
        adapter_path=None,
        data_dir=Path("data/processed"),
        max_seq_length=512,
    )
    assert eval_cmd[1:4] == ["-m", "mlx_lm", "lora"]
    assert "--max-seq-length" in eval_cmd
    assert eval_cmd[eval_cmd.index("--max-seq-length") + 1] == "512"
    assert eval_cmd[eval_cmd.index("--adapter-path") + 1] == ""

    smoke_eval = evaluate_models.resolve_eval_settings(evaluate_models.parse_args(["--smoke-test"]))
    assert str(smoke_eval["adapter_dir"]).endswith("models/adapters/smoke_test_v2")
    assert smoke_eval["max_prompts"] == 1
    assert smoke_eval["max_tokens"] == 128
    assert smoke_eval["max_seq_length"] == 512

    good_resp = "Here is the code:\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\n"
    bad_resp = "Broken:\n```python\ndef add(a, b)\n    return a + b\n```"
    ts_resp = "TypeScript:\n```typescript\nconst x: number = 1;\n```"

    assert evaluate_models.check_python_syntax(good_resp) is True
    assert evaluate_models.check_python_syntax(bad_resp) is False
    assert evaluate_models.check_python_syntax(ts_resp) is None
    assert evaluate_models.compute_keyword_recall(good_resp, ["def add", "return", "missing"]) == pytest.approx(0.6667)

    assert convert_model.main(["--mlx-dir", str(tmp_path / "mlx_dry_run"), "--dry-run"]) == 0
    report = inspect_env.collect_environment_report()
    assert report["architecture"] == "arm64"
    assert report["recommended_memory_profile"] in {"8gb", "16gb"}


def test_validate_assistant_code_honest_verification_statuses() -> None:
    """Verify multi-language validation distinguishes verified, failed, and manual-review code."""
    py_ok = validate_dataset.validate_assistant_code("```python\ndef f(x: int) -> int:\n    return x + 1\n```", "python")
    assert py_ok["verification_status"] == "verified"

    py_bad = validate_dataset.validate_assistant_code("```python\ndef f(x)\n    return x\n```", "python")
    assert py_bad["verification_status"] == "failed"

    js_ok = validate_dataset.validate_assistant_code("```javascript\nexport function add(a, b) { return a + b; }\n```", "javascript")
    assert js_ok["verification_status"] == "verified"

    cpp_ok = validate_dataset.validate_assistant_code("```cpp\n#include <vector>\nint sum(const std::vector<int>& v) { return (int)v.size(); }\n```", "cpp")
    assert cpp_ok["verification_status"] == "verified"

    sql_ddl = validate_dataset.validate_assistant_code("```sql\nCREATE TABLE t(id INTEGER);\nSELECT id FROM t;\n```", "sql")
    assert sql_ddl["verification_status"] == "verified"

    sql_standalone = validate_dataset.validate_assistant_code("```sql\nSELECT id FROM users;\n```", "sql")
    assert sql_standalone["verification_status"] == "unverified_manual_review"

    ts_res = validate_dataset.validate_assistant_code("```typescript\nconst x: number = 42;\n```", "typescript")
    assert ts_res["verification_status"] == "unverified_manual_review"


def test_prepare_dataset_preserves_held_out_test_and_expanded_schema(tmp_path: Path) -> None:
    """Verify --preserve-test-file locks existing test rows out of train/valid while splitting new data."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"
    eval_dir = tmp_path / "eval"
    preserved_test = tmp_path / "preserved_test.jsonl"

    preserved_row = {
        "messages": [
            {"role": "system", "content": "You are an expert AI software engineer. Provide clean, production-grade code and concise technical explanations."},
            {"role": "user", "content": "Held-out unique prompt that must never enter train or valid splits."},
            {"role": "assistant", "content": "```python\ndef held_out_ok() -> int:\n    return 42\n```"},
        ]
    }
    preserved_test.write_text(json.dumps(preserved_row) + "\n", encoding="utf-8")

    rows = [
        {
            "task_type": "code_generation",
            "language": "python",
            "difficulty": "beginner",
            "source": "test_fixture",
            "messages": preserved_row["messages"][1:],
        }
    ]
    distinct_topics = [
        ("debugging", "Fix the off-by-one fencepost error inside the pagination slice cursor.", "def paginate(items, page): return items[(page-1)*10:page*10]"),
        ("dsa_algorithms", "Compute shortest unweighted graph hops using deque breadth-first traversal.", "def bfs_hops(adj, src): return {src: 0}"),
        ("code_generation", "Implement an environment variable parser for positive integers with defaults.", "def env_int(v, d=1): return int(v) if v else d"),
        ("code_explanation", "Explain how Python generators suspend execution frames across yield statements.", "def gen(): yield 1"),
        ("unit_testing", "Write assertions checking empty CSV header parsing raises ValueError cleanly.", "def test_empty(): assert True"),
        ("api_backend", "Build a health check route returning database connectivity latency in milliseconds.", "def health(): return {'ok': True}"),
        ("repository_understanding", "Trace configuration loading order across CLI flags and YAML defaults.", "def load_cfg(): return {}"),
        ("debugging", "Resolve stale dictionary mutation inside recursive memoization cache helper.", "def memo(n): return n"),
        ("dsa_algorithms", "Merge overlapping intervals sorted by ascending start timestamp boundaries.", "def merge(iv): return iv"),
        ("code_generation", "Sanitize uploaded filenames to strip nested parent directory traversals safely.", "def clean_name(s): return s.strip('/')"),
    ]
    for i, (tt, prompt_txt, code_txt) in enumerate(distinct_topics):
        rows.append(
            {
                "task_type": tt,
                "language": "python",
                "difficulty": "intermediate",
                "source": "test_fixture",
                "messages": [
                    {"role": "user", "content": prompt_txt},
                    {"role": "assistant", "content": f"```python\n{code_txt}\n```"},
                ],
            }
        )
    (raw_dir / "expanded_fixture.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rc = prepare_dataset.main(
        [
            "--input-dir",
            str(raw_dir),
            "--output-dir",
            str(out_dir),
            "--eval-dir",
            str(eval_dir),
            "--preserve-test-file",
            str(preserved_test),
        ]
    )
    assert rc == 0
    test_lines = [json.loads(l) for l in (out_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_lines = [json.loads(l) for l in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    valid_lines = [json.loads(l) for l in (out_dir / "valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    assert test_lines[0] == preserved_row
    held_prompt = preserved_row["messages"][1]["content"]
    assert all(m["content"] != held_prompt for row in train_lines for m in row["messages"])
    assert all(m["content"] != held_prompt for row in valid_lines for m in row["messages"])
    manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["leakage_audit"]["passed"] is True


def test_preprocess_train_for_seq_len_lossless_cleanup_and_exclusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify lossless cleanup keeps code literals intact and excludes oversized rows safely."""
    # 1. Code fences must stay intact (including \n literals inside strings) and keep leading newline
    db_answer = (
        "### Bug Explanation\nForgot newline handling.\n\n"
        "### Fix Approach\n<!-- empty comment -->\nUPVOTE if you like!\n\n"
        "### Corrected Code\n```python\ndef fmt():\n    return \"a\\\\nb\"\n```"
    )
    cleaned = preprocess_train_for_seq_len.clean_assistant_lossless(db_answer)
    assert "### Corrected Code\n```python" in cleaned
    assert 'return "a\\\\nb"' in cleaned
    assert "UPVOTE" not in cleaned
    assert "<!--" not in cleaned
    assert "### Fix Approach" not in cleaned

    # 2. End-to-end preprocessing in tmp_path excluding >max_seq_length rows cleanly
    class _WhitespaceTok:
        @staticmethod
        def apply_chat_template(messages, tokenize=True, add_generation_prompt=False):
            tokens = " ".join(m["content"] for m in messages).split()
            return list(range(len(tokens)))

        @staticmethod
        def decode(ids, skip_special_tokens=True):
            return ""

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()
    proc_dir.mkdir()

    short_rec = {
        "task_type": "code_generation",
        "language": "python",
        "difficulty": "beginner",
        "source": "fixture",
        "license": "mit",
        "verification_status": "verified",
        "verification_notes": "py",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.\n\n### Question:\nAdd two ints."},
            {"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
        ],
    }
    long_rec = {
        "task_type": "debugging",
        "language": "python",
        "difficulty": "advanced",
        "source": "fixture",
        "license": "apache-2.0",
        "verification_status": "verified",
        "verification_notes": "py",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Fix long function " + " ".join(f"w{i}" for i in range(40))},
            {"role": "assistant", "content": "```python\ndef f():\n    return " + " + ".join(str(i) for i in range(30)) + "\n```"},
        ],
    }
    valid_rec = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Explain Python generators cleanly."},
            {"role": "assistant", "content": "Generators yield values lazily across iterations."},
        ]
    }
    test_rec = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Explain SQLite transactions concisely."},
            {"role": "assistant", "content": "Transactions ensure atomic commits and rollbacks."},
        ]
    }
    (raw_dir / "expanded_fixture.jsonl").write_text(
        "\n".join(json.dumps({"messages": r["messages"][1:], **{k: v for k, v in r.items() if k != "messages"}}) for r in (short_rec, long_rec)) + "\n",
        encoding="utf-8",
    )
    (proc_dir / "train.jsonl").write_text("\n".join(json.dumps({"messages": r["messages"]}) for r in (short_rec, long_rec)) + "\n", encoding="utf-8")
    (proc_dir / "valid.jsonl").write_text(json.dumps(valid_rec) + "\n", encoding="utf-8")
    (proc_dir / "test.jsonl").write_text(json.dumps(test_rec) + "\n", encoding="utf-8")
    (proc_dir / "dataset_manifest.json").write_text(
        json.dumps({"counts": {"train": 2}, "distributions": {"train_category": {}}, "sha256": {}}),
        encoding="utf-8",
    )

    monkeypatch.setattr(preprocess_train_for_seq_len.AutoTokenizer, "from_pretrained", staticmethod(lambda _p: _WhitespaceTok()))
    summary = preprocess_train_for_seq_len.preprocess_train_split(
        processed_dir=proc_dir,
        raw_dir=raw_dir,
        tokenizer_dir=tmp_path,
        max_seq_length=32,
        write=True,
    )
    assert summary["before_train_count"] == 2
    assert summary["after_train_count"] == 1
    assert summary["excluded_count"] == 1
    assert summary["token_metrics"]["after_gt_512_count"] == 0
    assert summary["leakage_audit"]["passed"] is True
    assert (proc_dir / "train_excluded_gt512.jsonl").is_file()
    # Valid and test splits stay untouched
    assert json.loads((proc_dir / "valid.jsonl").read_text(encoding="utf-8")) == valid_rec
    assert json.loads((proc_dir / "test.jsonl").read_text(encoding="utf-8")) == test_rec
