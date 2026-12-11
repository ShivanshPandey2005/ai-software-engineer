"""Reproducible builder for the 1,100-example expanded coding dataset.

Reads:
  - Curated polyglot shards in `scratch/curated/` and `scratch/shards/cg_sql_1.json`
  - Local HF datasets (`newfacade/LeetCodeDataset`, `Rtian/DebugBench`,
    `ise-uiuc/Magicoder-OSS-Instruct-75K`) using `HF_HUB_OFFLINE=1`
  - Cached streaming slices in `scratch/hf_stream_cache/`
    (`codefeedback_candidates.jsonl`, `gretelai_sql_1200.jsonl`)

Enforces:
  - Strict exclusion of `data/raw/seed_coding_dataset.jsonl` and the preserved
    held-out test rows (`scratch/original_seed_test.jsonl`)
  - Exact SHA-256 + 5-gram Jaccard >= 0.85 near-duplicate filtering
  - Problem slug isolation across `LeetCodeDataset` and `DebugBench`
  - Python AST stdlib/allowlist import checks and fenced language validation
  - Subprocess-isolated execution checks (with timeout) on Python DSA & DebugBench
  - Real `clang++ -fsyntax-only -std=c++20`, `node --check`, `ast.parse`, and
    `sqlite3 :memory:` validation via `scripts/validate_dataset.py`
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sqlite3
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from prepare_dataset import (  # noqa: E402
    build_shingles,
    jaccard_similarity,
    normalize_text,
    sha256_text,
)
from validate_dataset import extract_fenced_blocks, validate_assistant_code  # noqa: E402

DEFAULT_SCRATCH_DIR = Path(
    "/Users/shivanshpandey/.gemini/antigravity/brain/"
    "01a1e4df-82be-4324-85f0-33b233667a89/scratch"
)

TARGET_COUNTS: Dict[str, int] = {
    "code_generation": 200,
    "debugging": 200,
    "dsa_algorithms": 200,
    "code_explanation": 150,
    "unit_testing": 100,
    "api_backend": 150,
    "repository_understanding": 100,
}

SOURCE_PROVENANCE: Dict[str, Dict[str, str]] = {
    "hf:newfacade/LeetCodeDataset": {
        "license": "apache-2.0",
        "source_revision": "215604aeed660029df7de2fea5a4d7b6ed476a08",
        "source_url": "https://huggingface.co/datasets/newfacade/LeetCodeDataset",
    },
    "hf:Rtian/DebugBench": {
        "license": "apache-2.0",
        "source_revision": "f474dcd2ad9276dfb48f96670f830da694870447",
        "source_url": "https://huggingface.co/datasets/Rtian/DebugBench",
    },
    "hf:ise-uiuc/Magicoder-OSS-Instruct-75K": {
        "license": "mit",
        "source_revision": "5f839b1f368a76b161028bb9edff055db34022b2",
        "source_url": "https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K",
    },
    "hf:m-a-p/CodeFeedback-Filtered-Instruction": {
        "license": "apache-2.0",
        "source_revision": "a08c213a9748c66c15d0225814be80a2e77adf4a",
        "source_url": "https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction",
    },
    "hf:gretelai/synthetic_text_to_sql": {
        "license": "apache-2.0",
        "source_revision": "740ab236e64503fba51be1101df7a1be83bf455d",
        "source_url": "https://huggingface.co/datasets/gretelai/synthetic_text_to_sql",
    },
    "curated": {
        "license": "project_curated_original",
        "source_revision": "local_curated",
        "source_url": "local://curated_shards",
    },
}


def resolve_provenance(source: str) -> Dict[str, str]:
    """Return license, revision commit/tag, and source URL metadata for attribution."""
    if source.startswith("hf:"):
        key = ":".join(source.split(":")[:2])
        if key in SOURCE_PROVENANCE:
            return SOURCE_PROVENANCE[key]
    return SOURCE_PROVENANCE["curated"]

STD_CPP_HEADERS = (
    "#include <algorithm>\n"
    "#include <climits>\n"
    "#include <cmath>\n"
    "#include <cstdint>\n"
    "#include <deque>\n"
    "#include <functional>\n"
    "#include <iostream>\n"
    "#include <map>\n"
    "#include <numeric>\n"
    "#include <queue>\n"
    "#include <set>\n"
    "#include <stack>\n"
    "#include <string>\n"
    "#include <unordered_map>\n"
    "#include <unordered_set>\n"
    "#include <utility>\n"
    "#include <vector>\n"
    "using namespace std;\n\n"
)

BASE_ALLOWED_PY_MODULES: Set[str] = set(sys.stdlib_module_names) | {
    "typing_extensions",
}
BACKEND_ALLOWED_PY_MODULES: Set[str] = BASE_ALLOWED_PY_MODULES | {
    "fastapi",
    "pydantic",
    "starlette",
    "uvicorn",
    "httpx",
    "sqlalchemy",
    "flask",
    "werkzeug",
    "jwt",
    "passlib",
    "aiohttp",
    "pytest",
    "unittest",
    "requests",
}
TEST_ALLOWED_PY_MODULES: Set[str] = BACKEND_ALLOWED_PY_MODULES

# Small subprocess runner script executed with python -c for LeetCode/DebugBench verification.
EXEC_CHECK_HARNESS = r"""
import contextlib, io, json, sys
payload = json.loads(sys.stdin.read())
ns = {}
buf = io.StringIO()
with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
    exec(payload["code"], ns)
"""


def run_python_test_harness(code: str, timeout_s: float = 2.5) -> Tuple[bool, str]:
    """Run LeetCode/DebugBench test harness in an isolated subprocess with timeout."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", EXEC_CHECK_HARNESS],
            input=json.dumps({"code": code}),
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        return proc.returncode == 0, (proc.stderr or "")[:200]
    except subprocess.TimeoutExpired:
        return False, "timeout"


def python_blocks_imports_allowed(
    text: str, allowed_modules: Set[str], reject_syntax_warnings: bool = True
) -> bool:
    """Return True if all Python fenced blocks parse cleanly and import only allowed top-level modules."""
    py_blocks = [
        code
        for lang, code in extract_fenced_blocks(text)
        if lang in ("python", "py", "python3")
    ]
    if not py_blocks:
        return False
    for block in py_blocks:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", SyntaxWarning)
                tree = ast.parse(block)
                compile(tree, "<ast_check>", "exec")
            if reject_syntax_warnings and any(
                issubclass(w.category, SyntaxWarning) for w in caught
            ):
                return False
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in allowed_modules:
                        return False
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    return False
                if node.module:
                    top = node.module.split(".")[0]
                    if top not in allowed_modules:
                        return False
    return True


def normalize_fence_lang(tag: str) -> str:
    tag = tag.strip().lower()
    mapping = {
        "py": "python",
        "python3": "python",
        "js": "javascript",
        "mjs": "javascript",
        "cjs": "javascript",
        "ts": "typescript",
        "c++": "cpp",
        "cc": "cpp",
        "cxx": "cpp",
    }
    return mapping.get(tag, tag)


def has_matching_code_fence(text: str, expected_language: str) -> bool:
    blocks = extract_fenced_blocks(text)
    if not blocks:
        return False
    langs = {normalize_fence_lang(tag) for tag, _ in blocks}
    expected_map = {
        "python": {"python"},
        "fastapi": {"python"},
        "javascript": {"javascript"},
        "nodejs": {"javascript"},
        "typescript": {"typescript"},
        "react": {"tsx", "jsx", "typescript", "javascript"},
        "cpp": {"cpp"},
        "sql": {"sql"},
    }
    accepted = expected_map.get(expected_language, {expected_language})
    return bool(langs & accepted)


def js_has_no_local_requires(text: str) -> bool:
    """Reject snippets importing unresolved local files like './foo' or '../bar'."""
    for _, code in extract_fenced_blocks(text):
        if re.search(r"""(?:require\(|from\s+)\s*['"]\.\.?/""", code):
            return False
    return True


def looks_clean_snippet(user: str, assistant: str, max_chars: int = 4500) -> bool:
    """Basic quality hygiene: length bounds, balanced line-start fences, no meta chatter."""
    total = len(user.strip()) + len(assistant.strip())
    if len(user.strip()) < 30 or len(assistant.strip()) < 80:
        return False
    if total > max_chars:
        return False
    fence_lines = sum(
        1 for ln in assistant.splitlines() if ln.lstrip().startswith("```")
    )
    if fence_lines % 2 != 0:
        return False
    bad_markers = (
        "as an ai language model",
        "i don't have access to your codebase",
        "lorem ipsum",
        "implement the logic",
        "your implementation here",
        "your code here",
        "add your implementation",
        "add your logic here",
        "// todo",
        "# todo",
        "raise notimplementederror",
        "throw new error('not implemented",
        'throw new error("not implemented',
        "<<email>>",
    )
    al = assistant.lower()
    if any(m in al for m in bad_markers):
        return False
    if re.search(r"^\s*pass\s+#", assistant, flags=re.M):
        return False
    return True


def infer_difficulty(user: str, assistant: str, fallback: str = "intermediate") -> str:
    """Deterministic complexity-based difficulty classification when metadata lacks it."""
    combined = f"{user}\n{assistant}".lower()
    adv_cues = (
        "dynamic programming",
        "dijkstra",
        "topological",
        "segment tree",
        "fenwick",
        "trie",
        "async",
        "asyncio",
        "lock",
        "mutex",
        "thread",
        "deadlock",
        "rate limit",
        "window function",
        "recursive cte",
        "monkeypatch",
        "mock",
        "infer ",
        "conditional type",
        "custom hook",
        "useeffect",
        "race condition",
        "memory leak",
        "lru cache",
        "red-black",
        "union-find",
        "disjoint set",
        "backoff",
        "idempoten",
    )
    beg_cues = (
        "basic",
        "beginner",
        "simple function",
        "for loop",
        "while loop",
        "factorial",
        "palindrome",
        "even or odd",
        "reverse a string",
        "sum of",
        "let and const",
        "hello world",
    )
    if any(c in combined for c in adv_cues) or len(assistant) > 1500:
        return "advanced"
    if any(c in combined for c in beg_cues) and len(assistant) < 850:
        return "beginner"
    return fallback


class DedupRegistry:
    """Exact SHA-256 and 5-gram Jaccard near-duplicate tracker across splits."""

    def __init__(self, jaccard_threshold: float = 0.85) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.user_hashes: Set[str] = set()
        self.assistant_hashes: Set[str] = set()
        self.shingles: List[frozenset[str]] = []
        self.used_lc_slugs: Set[str] = set()
        self.duplicates_rejected: int = 0
        self.near_duplicates_rejected: int = 0
        self.rejections: Counter = Counter()

    def seed_from_file(self, path: Path) -> None:
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "messages" in row:
                    msgs = row["messages"]
                    u = next((m["content"] for m in msgs if m["role"] == "user"), "")
                    a = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
                else:
                    u = row.get("instruction") or row.get("user") or ""
                    a = row.get("output") or row.get("assistant") or ""
                if u:
                    self.user_hashes.add(sha256_text(normalize_text(u)))
                    self.shingles.append(build_shingles(u))
                if a:
                    self.assistant_hashes.add(sha256_text(normalize_text(a)))

    def is_duplicate(self, user: str, assistant: str, count_rejection: bool = True) -> bool:
        uh = sha256_text(normalize_text(user))
        ah = sha256_text(normalize_text(assistant))
        if uh in self.user_hashes or ah in self.assistant_hashes:
            if count_rejection:
                self.duplicates_rejected += 1
            return True
        sh = build_shingles(user)
        if sh:
            for existing in self.shingles:
                if jaccard_similarity(sh, existing) >= self.jaccard_threshold:
                    if count_rejection:
                        self.near_duplicates_rejected += 1
                    return True
        return False

    def register(self, user: str, assistant: str, lc_slug: Optional[str] = None) -> None:
        self.user_hashes.add(sha256_text(normalize_text(user)))
        self.assistant_hashes.add(sha256_text(normalize_text(assistant)))
        sh = build_shingles(user)
        if sh:
            self.shingles.append(sh)
        if lc_slug:
            self.used_lc_slugs.add(lc_slug)


def try_add_record(
    registry: DedupRegistry,
    bucket: List[Dict[str, Any]],
    *,
    task_category: str,
    language: str,
    difficulty: str,
    source: str,
    user: str,
    assistant: str,
    require_verified: bool = False,
    lc_slug: Optional[str] = None,
    extra_notes: Optional[str] = None,
    override_check: Optional[Tuple[str, str]] = None,
) -> bool:
    """Validate, syntax-check, deduplicate, and append one normalized record."""
    if not looks_clean_snippet(user, assistant):
        registry.rejections["cleanliness_or_length"] += 1
        return False
    if registry.is_duplicate(user, assistant):
        registry.rejections["duplicate_or_near_duplicate"] += 1
        return False

    if override_check is not None:
        v_status, v_notes = override_check
    else:
        val = validate_assistant_code(assistant, language)
        v_status = val["verification_status"]
        v_notes = val["verification_notes"]

    if v_status == "failed":
        registry.rejections["syntax_validation_failed"] += 1
        return False
    if require_verified and v_status != "verified":
        registry.rejections["unverified_when_required"] += 1
        return False

    if extra_notes:
        v_notes = f"{v_notes};{extra_notes}"

    prov = resolve_provenance(source)
    rec = {
        "task_type": task_category,
        "task_category": task_category,
        "language": language,
        "difficulty": difficulty,
        "source": source,
        "license": prov["license"],
        "source_revision": prov["source_revision"],
        "source_url": prov["source_url"],
        "verification_status": v_status,
        "verification_notes": v_notes,
        "messages": [
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": assistant.strip()},
        ],
    }
    registry.register(user.strip(), assistant.strip(), lc_slug=lc_slug)
    bucket.append(rec)
    return True


def load_curated_rows(scratch_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load curated shards grouped by task_category."""
    files = [
        scratch_dir / "shards" / "cg_sql_1.json",
        scratch_dir / "curated" / "repo_py_1.jsonl",
        scratch_dir / "curated" / "repo_fullstack_2.jsonl",
        scratch_dir / "curated" / "repo_node_cpp_3.jsonl",
        scratch_dir / "curated" / "repo_db_cicd_4.jsonl",
        scratch_dir / "curated" / "curated_unit_tests.jsonl",
        scratch_dir / "curated" / "curated_debugging_web_api.jsonl",
        scratch_dir / "curated" / "curated_api_explain_polyglot.jsonl",
    ]
    grouped: Dict[str, List[Dict[str, Any]]] = {k: [] for k in TARGET_COUNTS}
    for path in files:
        if path.suffix == ".json":
            rows = json.loads(path.read_text(encoding="utf-8"))
        else:
            with path.open("r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        for row in rows:
            cat = row.get("task_category") or row.get("task_type")
            if cat in grouped:
                grouped[cat].append(row)
    return grouped


def clean_leetcode_query(raw_query: str) -> str:
    """Remove redundant wrapper boilerplate while preserving problem statement, examples, constraints."""
    prefix = (
        "You are an expert Python programmer. You will be given a question "
        "(problem specification) and will generate a correct Python program "
        "that matches the specification and passes all tests.\n\nQuestion:\n"
    )
    q = raw_query.strip()
    if q.startswith(prefix):
        q = q[len(prefix) :].strip()
    return q


def build_all_categories(scratch_dir: Path) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Construct all 7 target dataset categories cleanly."""
    registry = DedupRegistry(jaccard_threshold=0.85)
    registry.seed_from_file(ROOT / "data" / "raw" / "seed_coding_dataset.jsonl")
    registry.seed_from_file(scratch_dir / "original_seed_test.jsonl")
    registry.seed_from_file(scratch_dir / "original_seed_eval_suite.jsonl")

    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in TARGET_COUNTS}
    curated = load_curated_rows(scratch_dir)

    # ------------------------------------------------------------------
    # Load datasets once
    # ------------------------------------------------------------------
    lc_ds = load_dataset("newfacade/LeetCodeDataset", split="train")
    lc_by_slug = {r["task_id"]: r for r in lc_ds}
    db_ds = load_dataset("Rtian/DebugBench", split="test")
    mc_ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")

    cf_path = scratch_dir / "hf_stream_cache" / "codefeedback_candidates.jsonl"
    cf_rows: List[Dict[str, Any]] = []
    with cf_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cf_rows.append(json.loads(line))

    sql_path = scratch_dir / "hf_stream_cache" / "gretelai_sql_1200.jsonl"
    gretel_verified: List[Dict[str, Any]] = []
    with sql_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ctx = (r.get("sql_context") or "").strip()
            sql = (r.get("sql") or "").strip()
            if not ctx or not sql:
                continue
            try:
                conn = sqlite3.connect(":memory:")
                conn.executescript(ctx)
                cur = conn.cursor()
                cur.execute(sql)
                cur.fetchall()
                conn.close()
                gretel_verified.append(r)
            except Exception:
                registry.rejections["gretel_sql_exec_failed"] += 1
                continue

    # ------------------------------------------------------------------
    # 1. REPOSITORY UNDERSTANDING (100 curated)
    # ------------------------------------------------------------------
    for row in curated["repository_understanding"]:
        if len(buckets["repository_understanding"]) >= TARGET_COUNTS["repository_understanding"]:
            break
        try_add_record(
            registry,
            buckets["repository_understanding"],
            task_category="repository_understanding",
            language=row["language"],
            difficulty=row["difficulty"],
            source=row["source"],
            user=row["user"],
            assistant=row["assistant"],
            override_check=("unverified_manual_review", "architecture_prose_only"),
        )

    # ------------------------------------------------------------------
    # 2. DSA AND ALGORITHMS (200: ~135 LeetCode Py + ~40 C++ + ~25 JS/TS)
    # ------------------------------------------------------------------
    lc_diff_targets = {"beginner": 45, "intermediate": 65, "advanced": 25}
    lc_diff_counts = Counter()
    for row in lc_ds:
        if sum(lc_diff_counts.values()) >= 135:
            break
        diff_map = {"Easy": "beginner", "Medium": "intermediate", "Hard": "advanced"}
        diff = diff_map.get(row.get("difficulty") or "", "intermediate")
        if lc_diff_counts[diff] >= lc_diff_targets[diff]:
            continue
        q_clean = clean_leetcode_query(row.get("query") or "")
        resp = (row.get("response") or "").strip()
        ql = q_clean.lower()
        rl = resp.lower()
        if "constraints:" not in ql:
            continue
        if not (("example" in ql or "edge" in ql) and ("o(" in rl or "complexity" in rl)):
            continue
        if len(q_clean) + len(resp) > 3500:
            continue
        if not has_matching_code_fence(resp, "python"):
            continue
        if not python_blocks_imports_allowed(resp, BASE_ALLOWED_PY_MODULES):
            continue
        full_code = f"{row.get('prompt') or ''}\n{row.get('completion') or ''}\n{row.get('test') or ''}\ncheck({row.get('entry_point') or ''})\n"
        passed, _ = run_python_test_harness(full_code, timeout_s=2.5)
        if not passed:
            registry.rejections["leetcode_exec_failed"] += 1
            continue
        added = try_add_record(
            registry,
            buckets["dsa_algorithms"],
            task_category="dsa_algorithms",
            language="python",
            difficulty=diff,
            source=f"hf:newfacade/LeetCodeDataset:{row['task_id']}",
            user=q_clean,
            assistant=resp,
            require_verified=True,
            lc_slug=row["task_id"],
            extra_notes="leetcode_check:passed",
        )
        if added:
            lc_diff_counts[diff] += 1

    # C++ DSA from CodeFeedback + Magicoder (target 40 verified C++)
    dsa_cpp_added = 0
    for r in cf_rows:
        if dsa_cpp_added >= 20:
            break
        lang = normalize_fence_lang(r.get("lang") or "")
        if lang != "cpp":
            continue
        q, a = r["query"].strip(), r["answer"].strip()
        ql, al = q.lower(), a.lower()
        if not (("constraint" in ql or "edge case" in ql or "example" in ql or "<=" in q) and "o(" in al and "complexity" in al):
            continue
        if not has_matching_code_fence(a, "cpp"):
            continue
        diff = infer_difficulty(q, a, "intermediate")
        if try_add_record(
            registry,
            buckets["dsa_algorithms"],
            task_category="dsa_algorithms",
            language="cpp",
            difficulty=diff,
            source="hf:m-a-p/CodeFeedback-Filtered-Instruction",
            user=q,
            assistant=a,
            require_verified=True,
        ):
            dsa_cpp_added += 1

    for r in mc_ds:
        if dsa_cpp_added >= 40:
            break
        if (r.get("lang") or "").lower() != "cpp":
            continue
        p, s = (r.get("problem") or "").strip(), (r.get("solution") or "").strip()
        pl, sl = p.lower(), s.lower()
        if not ("o(" in sl and "complexity" in sl and any(k in pl for k in ("constraint", "example", "edge case", "array", "tree", "graph", "binary search", "dynamic programming"))):
            continue
        if not has_matching_code_fence(s, "cpp"):
            continue
        diff = infer_difficulty(p, s, "intermediate")
        if try_add_record(
            registry,
            buckets["dsa_algorithms"],
            task_category="dsa_algorithms",
            language="cpp",
            difficulty=diff,
            source="hf:ise-uiuc/Magicoder-OSS-Instruct-75K",
            user=p,
            assistant=s,
            require_verified=True,
        ):
            dsa_cpp_added += 1

    # JS / TS DSA from CodeFeedback (fill remaining up to 200)
    for r in cf_rows:
        if len(buckets["dsa_algorithms"]) >= TARGET_COUNTS["dsa_algorithms"]:
            break
        lang = normalize_fence_lang(r.get("lang") or "")
        if lang not in ("javascript", "typescript"):
            continue
        q, a = r["query"].strip(), r["answer"].strip()
        ql, al = q.lower(), a.lower()
        if not (("constraint" in ql or "edge case" in ql or "example" in ql or "<=" in q or "algorithm" in ql) and "o(" in al and "complexity" in al):
            continue
        if not has_matching_code_fence(a, lang):
            continue
        if not js_has_no_local_requires(a):
            continue
        diff = infer_difficulty(q, a, "intermediate")
        try_add_record(
            registry,
            buckets["dsa_algorithms"],
            task_category="dsa_algorithms",
            language=lang,
            difficulty=diff,
            source="hf:m-a-p/CodeFeedback-Filtered-Instruction",
            user=q,
            assistant=a,
            require_verified=(lang == "javascript"),
        )

    # ------------------------------------------------------------------
    # 3. DEBUGGING (200: 30 curated + ~80 DebugBench Py + ~50 DebugBench C++ + ~40 CF JS/TS/SQL)
    # ------------------------------------------------------------------
    for row in curated["debugging"]:
        if len(buckets["debugging"]) >= 30:
            break
        try_add_record(
            registry,
            buckets["debugging"],
            task_category="debugging",
            language=row["language"],
            difficulty=row["difficulty"],
            source=row["source"],
            user=row["user"],
            assistant=row["assistant"],
        )

    db_py_added = 0
    for row in db_ds:
        if db_py_added >= 80:
            break
        if row.get("language") != "python3":
            continue
        slug = row.get("slug") or ""
        if slug in registry.used_lc_slugs or slug not in lc_by_slug:
            continue
        sol = (row.get("solution") or "").strip()
        buggy = (row.get("buggy_code") or "").strip()
        bug_exp = (row.get("bug_explanation") or "").strip()
        sol_exp = (row.get("solution_explanation") or "").strip()
        if not sol or not buggy or not bug_exp or sol == buggy or len(bug_exp) < 25:
            continue
        question_summary = (row.get("question") or "").strip()[:400]
        user_msg = (
            f"Debug the following Python solution for `{slug}`.\n\n"
            f"**Problem Context:**\n{question_summary}\n\n"
            f"**Buggy Code:**\n```python\n{buggy}\n```\n\n"
            "Explain the root cause bug and provide the corrected implementation."
        )
        asst_msg = (
            f"### Bug Explanation\n{bug_exp}\n\n"
            f"### Fix Approach\n{sol_exp}\n\n"
            f"### Corrected Code\n```python\n{sol}\n```"
        )
        if not looks_clean_snippet(user_msg, asst_msg):
            continue
        lcr = lc_by_slug[slug]
        sol_harness = f"{lcr.get('prompt') or ''}\n{sol}\n{lcr.get('test') or ''}\ncheck({lcr.get('entry_point') or ''})\n"
        sol_ok, _ = run_python_test_harness(sol_harness, timeout_s=2.0)
        if not sol_ok:
            registry.rejections["debugbench_py_sol_exec_failed"] += 1
            continue
        # Confirm buggy_code actually has a syntax error or fails LeetCode tests.
        bug_is_broken = False
        try:
            ast.parse(buggy)
        except SyntaxError:
            bug_is_broken = True
        if not bug_is_broken:
            bug_harness = f"{lcr.get('prompt') or ''}\n{buggy}\n{lcr.get('test') or ''}\ncheck({lcr.get('entry_point') or ''})\n"
            bug_ok, _ = run_python_test_harness(bug_harness, timeout_s=2.0)
            bug_is_broken = not bug_ok
        if not bug_is_broken:
            registry.rejections["debugbench_py_bug_not_failing"] += 1
            continue

        diff = {"easy": "beginner", "medium": "intermediate", "hard": "advanced"}.get(
            (row.get("level") or "").lower(), "intermediate"
        )
        if try_add_record(
            registry,
            buckets["debugging"],
            task_category="debugging",
            language="python",
            difficulty=diff,
            source=f"hf:Rtian/DebugBench:{slug}",
            user=user_msg,
            assistant=asst_msg,
            require_verified=True,
            lc_slug=slug,
            extra_notes="leetcode_sol_passed;buggy_verified_failing",
        ):
            db_py_added += 1

    db_cpp_added = 0
    for row in db_ds:
        if db_cpp_added >= 50:
            break
        if row.get("language") != "cpp":
            continue
        slug = row.get("slug") or ""
        if slug in registry.used_lc_slugs:
            continue
        sol = (row.get("solution") or "").strip()
        buggy = (row.get("buggy_code") or "").strip()
        bug_exp = (row.get("bug_explanation") or "").strip()
        sol_exp = (row.get("solution_explanation") or "").strip()
        if not sol or not buggy or not bug_exp or sol == buggy or len(bug_exp) < 25:
            continue
        if any(t in sol for t in ("ListNode", "TreeNode", "Node*")):
            continue
        sol_with_headers = sol if "#include" in sol else f"{STD_CPP_HEADERS}{sol}"
        question_summary = (row.get("question") or "").strip()[:400]
        user_msg = (
            f"Debug the following C++ solution for `{slug}`.\n\n"
            f"**Problem Context:**\n{question_summary}\n\n"
            f"**Buggy Code:**\n```cpp\n{buggy}\n```\n\n"
            "Identify the bug, explain why it occurs, and provide the corrected C++20 code."
        )
        asst_msg = (
            f"### Bug Explanation\n{bug_exp}\n\n"
            f"### Fix Approach\n{sol_exp}\n\n"
            f"### Corrected Code\n```cpp\n{sol_with_headers}\n```"
        )
        diff = {"easy": "beginner", "medium": "intermediate", "hard": "advanced"}.get(
            (row.get("level") or "").lower(), "intermediate"
        )
        if try_add_record(
            registry,
            buckets["debugging"],
            task_category="debugging",
            language="cpp",
            difficulty=diff,
            source=f"hf:Rtian/DebugBench:{slug}",
            user=user_msg,
            assistant=asst_msg,
            require_verified=True,
            lc_slug=slug,
        ):
            db_cpp_added += 1

    # Remaining debugging examples from CodeFeedback (JS, TS/React, SQL, C++, Python)
    dbg_lang_quotas = {"javascript": 18, "typescript": 12, "sql": 10, "cpp": 15, "python": 40}
    dbg_lang_counts = Counter()
    for r in cf_rows:
        if len(buckets["debugging"]) >= TARGET_COUNTS["debugging"]:
            break
        raw_lang = (r.get("lang") or "").lower()
        lang = "typescript" if raw_lang in ("typescript", "tsx", "jsx") else normalize_fence_lang(raw_lang)
        if lang not in dbg_lang_quotas or dbg_lang_counts[lang] >= dbg_lang_quotas[lang]:
            continue
        q, a = r["query"].strip(), r["answer"].strip()
        ql = q.lower()
        if "```" not in q or not any(k in ql for k in ("debug", "fix ", "fix the", "bug", "error", "not working", "wrong with")):
            continue
        if not has_matching_code_fence(a, lang):
            continue
        if lang in ("javascript", "typescript") and not js_has_no_local_requires(a):
            continue
        if lang == "python" and not python_blocks_imports_allowed(a, BACKEND_ALLOWED_PY_MODULES):
            continue
        target_lang = "react" if raw_lang in ("jsx", "tsx") or "react" in ql else lang
        if try_add_record(
            registry,
            buckets["debugging"],
            task_category="debugging",
            language=target_lang,
            difficulty=infer_difficulty(q, a, "intermediate"),
            source="hf:m-a-p/CodeFeedback-Filtered-Instruction",
            user=q,
            assistant=a,
            require_verified=(target_lang in ("javascript", "python", "cpp")),
        ):
            dbg_lang_counts[lang] += 1

    # ------------------------------------------------------------------
    # 4. CODE GENERATION (200: 20 curated SQL + 25 gretel SQL + 65 Py + 25 TS + 20 React + 25 JS + 20 C++)
    # ------------------------------------------------------------------
    for row in curated["code_generation"]:
        if len(buckets["code_generation"]) >= 20:
            break
        try_add_record(
            registry,
            buckets["code_generation"],
            task_category="code_generation",
            language=row["language"],
            difficulty=row["difficulty"],
            source=row["source"],
            user=row["user"],
            assistant=row["assistant"],
        )

    # 25 Gretelai SQL (split cleanly: first half for code_generation, second half reserved for api_backend)
    sql_gen_added = 0
    gretel_used_ids: Set[str] = set()
    for r in gretel_verified:
        if sql_gen_added >= 25:
            break
        prompt_text = (
            f"Write an accurate SQL query to satisfy the following requirements:\n\n"
            f"**Task:** {r['sql_prompt'].strip()}\n\n"
            f"**Schema Context:**\n```sql\n{r['sql_context'].strip()}\n```\n\n"
            "**Edge Cases & Expectations:** Ensure accurate joins, NULL handling, and grouping semantics."
        )
        asst_text = (
            f"```sql\n{r['sql'].strip()}\n```\n\n"
            f"**Explanation:** {r.get('sql_explanation', '').strip()}"
        )
        comp = (r.get("sql_complexity") or "").lower()
        diff = "beginner" if "basic" in comp else ("intermediate" if comp in ("aggregation", "single join") else "advanced")
        # Include sqlite execution note while honoring validate_assistant_code status cleanly
        if try_add_record(
            registry,
            buckets["code_generation"],
            task_category="code_generation",
            language="sql",
            difficulty=diff,
            source=f"hf:gretelai/synthetic_text_to_sql:{r['id']}",
            user=prompt_text,
            assistant=asst_text,
            extra_notes="sqlite3_harness_w_context:passed",
        ):
            sql_gen_added += 1
            gretel_used_ids.add(str(r["id"]))

    # Polyglot code_generation quotas
    cg_targets = {"python": 65, "typescript": 25, "react": 20, "cpp": 20}
    cg_counts = Counter()
    spec_cues = ("edge case", "empty", "invalid", "error", "return", "constraint", "should ", "must ", "handle ")
    for r in mc_ds:
        if all(cg_counts[k] >= cg_targets[k] for k in cg_targets):
            break
        raw_lang = (r.get("lang") or "").lower()
        p, s = (r.get("problem") or "").strip(), (r.get("solution") or "").strip()
        pl, sl = p.lower(), s.lower()
        if any(k in pl for k in ("unit test", "pytest", "jest", "vitest", "unittest", "fastapi", "express", "debug ", "fix the bug")):
            continue
        if len(p) < 100 or not any(c in pl for c in spec_cues):
            continue

        if raw_lang == "python" and cg_counts["python"] < cg_targets["python"]:
            if not has_matching_code_fence(s, "python"):
                continue
            if not python_blocks_imports_allowed(s, BASE_ALLOWED_PY_MODULES):
                continue
            if try_add_record(
                registry,
                buckets["code_generation"],
                task_category="code_generation",
                language="python",
                difficulty=infer_difficulty(p, s, "intermediate"),
                source="hf:ise-uiuc/Magicoder-OSS-Instruct-75K",
                user=p,
                assistant=s,
                require_verified=True,
            ):
                cg_counts["python"] += 1
        elif raw_lang == "typescript":
            is_react = any(k in pl or k in sl for k in ("react", "jsx", "tsx", "usestate", "useeffect", "component"))
            cat_lang = "react" if is_react else "typescript"
            if cg_counts[cat_lang] >= cg_targets[cat_lang]:
                continue
            if not has_matching_code_fence(s, cat_lang):
                continue
            if try_add_record(
                registry,
                buckets["code_generation"],
                task_category="code_generation",
                language=cat_lang,
                difficulty=infer_difficulty(p, s, "intermediate"),
                source="hf:ise-uiuc/Magicoder-OSS-Instruct-75K",
                user=p,
                assistant=s,
            ):
                cg_counts[cat_lang] += 1
        elif raw_lang == "cpp" and cg_counts["cpp"] < cg_targets["cpp"]:
            if not has_matching_code_fence(s, "cpp"):
                continue
            if try_add_record(
                registry,
                buckets["code_generation"],
                task_category="code_generation",
                language="cpp",
                difficulty=infer_difficulty(p, s, "intermediate"),
                source="hf:ise-uiuc/Magicoder-OSS-Instruct-75K",
                user=p,
                assistant=s,
                require_verified=True,
            ):
                cg_counts["cpp"] += 1

    # 25 JS code_generation from CodeFeedback (verified via node --check)
    for r in cf_rows:
        if len(buckets["code_generation"]) >= TARGET_COUNTS["code_generation"]:
            break
        if normalize_fence_lang(r.get("lang") or "") != "javascript":
            continue
        q, a = r["query"].strip(), r["answer"].strip()
        ql = q.lower()
        if any(k in ql for k in ("debug", "fix ", "explain", "what does", "how does", "unit test", "jest", "express", "endpoint")):
            continue
        if len(q) < 60 or not has_matching_code_fence(a, "javascript") or not js_has_no_local_requires(a):
            continue
        try_add_record(
            registry,
            buckets["code_generation"],
            task_category="code_generation",
            language="javascript",
            difficulty=infer_difficulty(q, a, "intermediate"),
            source="hf:m-a-p/CodeFeedback-Filtered-Instruction",
            user=q,
            assistant=a,
            require_verified=True,
        )

    # ------------------------------------------------------------------
    # 5. CODE EXPLANATION (150: 15 curated + strict CodeFeedback across Py/JS/C++/SQL)
    # ------------------------------------------------------------------
    for row in curated["code_explanation"]:
        if len(buckets["code_explanation"]) >= 15:
            break
        try_add_record(
            registry,
            buckets["code_explanation"],
            task_category="code_explanation",
            language=row["language"],
            difficulty=row["difficulty"],
            source=row["source"],
            user=row["user"],
            assistant=row["assistant"],
        )

    exp_targets = {"cpp": 12, "javascript": 15, "sql": 6, "python": 102}
    exp_counts = Counter()
    for r in cf_rows:
        if len(buckets["code_explanation"]) >= TARGET_COUNTS["code_explanation"]:
            break
        lang = normalize_fence_lang(r.get("lang") or "")
        if lang not in exp_targets or exp_counts[lang] >= exp_targets[lang]:
            continue
        q, a = r["query"].strip(), r["answer"].strip()
        ql = q.lower()
        if not re.match(
            r"^(explain|what does|what is the difference|how does|walk me? through|break down|describe|why does|analyze)\b",
            ql,
        ):
            continue
        if any(bad in ql for bad in ("fix the bug", "debug", "refactor", "write a ", "create a ", "implement ", "build a ", "update the")):
            continue
        if len(a) < 200 or not has_matching_code_fence(a, lang):
            continue
        if lang == "python" and not python_blocks_imports_allowed(a, BASE_ALLOWED_PY_MODULES):
            continue
        if try_add_record(
            registry,
            buckets["code_explanation"],
            task_category="code_explanation",
            language=lang,
            difficulty=infer_difficulty(q, a, "beginner"),
            source="hf:m-a-p/CodeFeedback-Filtered-Instruction",
            user=q,
            assistant=a,
            require_verified=(lang in ("python", "javascript", "cpp")),
        ):
            exp_counts[lang] += 1

    # ------------------------------------------------------------------
    # 6. UNIT TESTING (100: 30 curated + ~45 Py + ~15 JS + ~10 TS/C++)
    # ------------------------------------------------------------------
    for row in curated["unit_testing"]:
        if len(buckets["unit_testing"]) >= 30:
            break
        try_add_record(
            registry,
            buckets["unit_testing"],
            task_category="unit_testing",
            language=row["language"],
            difficulty=row["difficulty"],
            source=row["source"],
            user=row["user"],
            assistant=row["assistant"],
        )

    ut_targets = {"python": 40, "javascript": 15, "typescript": 10, "cpp": 5}
    ut_counts = Counter()
    for r in mc_ds:
        if all(ut_counts[k] >= ut_targets[k] for k in ("python", "typescript", "cpp")):
            break
        raw_lang = (r.get("lang") or "").lower()
        p, s = (r.get("problem") or "").strip(), (r.get("solution") or "").strip()
        pl = p.lower()
        if not any(k in pl for k in ("unit test", "pytest", "unittest", "jest", "vitest", "test suite", "test cases for")):
            continue
        if raw_lang == "python" and ut_counts["python"] < ut_targets["python"]:
            if not python_blocks_imports_allowed(s, TEST_ALLOWED_PY_MODULES):
                continue
            if try_add_record(
                registry,
                buckets["unit_testing"],
                task_category="unit_testing",
                language="python",
                difficulty=infer_difficulty(p, s, "intermediate"),
                source="hf:ise-uiuc/Magicoder-OSS-Instruct-75K",
                user=p,
                assistant=s,
                require_verified=True,
            ):
                ut_counts["python"] += 1
        elif raw_lang == "typescript" and ut_counts["typescript"] < ut_targets["typescript"]:
            if not has_matching_code_fence(s, "typescript") or not js_has_no_local_requires(s):
                continue
            if try_add_record(
                registry,
                buckets["unit_testing"],
                task_category="unit_testing",
                language="typescript",
                difficulty=infer_difficulty(p, s, "intermediate"),
                source="hf:ise-uiuc/Magicoder-OSS-Instruct-75K",
                user=p,
                assistant=s,
            ):
                ut_counts["typescript"] += 1
        elif raw_lang == "cpp" and ut_counts["cpp"] < ut_targets["cpp"]:
            if "<gtest" in s or "<catch2" in s or not has_matching_code_fence(s, "cpp"):
                continue
            if try_add_record(
                registry,
                buckets["unit_testing"],
                task_category="unit_testing",
                language="cpp",
                difficulty=infer_difficulty(p, s, "intermediate"),
                source="hf:ise-uiuc/Magicoder-OSS-Instruct-75K",
                user=p,
                assistant=s,
                require_verified=True,
            ):
                ut_counts["cpp"] += 1

    # Add CodeFeedback JS + fallback Python unit tests to reach exact 100
    for r in cf_rows:
        if len(buckets["unit_testing"]) >= TARGET_COUNTS["unit_testing"]:
            break
        lang = normalize_fence_lang(r.get("lang") or "")
        q, a = r["query"].strip(), r["answer"].strip()
        ql = q.lower()
        if not any(k in ql for k in ("unit test", "pytest", "jest", "vitest", "unittest")):
            continue
        if lang == "javascript" and ut_counts["javascript"] < ut_targets["javascript"]:
            if not has_matching_code_fence(a, "javascript") or not js_has_no_local_requires(a):
                continue
            if try_add_record(
                registry,
                buckets["unit_testing"],
                task_category="unit_testing",
                language="javascript",
                difficulty=infer_difficulty(q, a, "intermediate"),
                source="hf:m-a-p/CodeFeedback-Filtered-Instruction",
                user=q,
                assistant=a,
                require_verified=True,
            ):
                ut_counts["javascript"] += 1

    for r in cf_rows:
        if len(buckets["unit_testing"]) >= TARGET_COUNTS["unit_testing"]:
            break
        lang = normalize_fence_lang(r.get("lang") or "")
        if lang != "python":
            continue
        q, a = r["query"].strip(), r["answer"].strip()
        if not any(k in q.lower() for k in ("unit test", "pytest", "unittest")):
            continue
        if not python_blocks_imports_allowed(a, TEST_ALLOWED_PY_MODULES):
            continue
        try_add_record(
            registry,
            buckets["unit_testing"],
            task_category="unit_testing",
            language="python",
            difficulty=infer_difficulty(q, a, "intermediate"),
            source="hf:m-a-p/CodeFeedback-Filtered-Instruction",
            user=q,
            assistant=a,
            require_verified=True,
        )

    # ------------------------------------------------------------------
    # 7. API / BACKEND DEVELOPMENT (150: 20 curated + 25 FastAPI/Py + 35 Node/JS + 20 TS + 30 SQL + 20 C++)
    # ------------------------------------------------------------------
    for row in curated["api_backend"]:
        if len(buckets["api_backend"]) >= 20:
            break
        try_add_record(
            registry,
            buckets["api_backend"],
            task_category="api_backend",
            language=row["language"],
            difficulty=row["difficulty"],
            source=row["source"],
            user=row["user"],
            assistant=row["assistant"],
        )

    # 30 SQL backend queries from Gretelai (disjoint IDs from code_generation)
    api_sql_added = 0
    for r in gretel_verified:
        if api_sql_added >= 30:
            break
        if str(r["id"]) in gretel_used_ids:
            continue
        if (r.get("sql_complexity") or "").lower() == "basic sql":
            continue
        prompt_text = (
            f"Write a backend database SQL query for the `{r.get('domain', 'application')}` domain:\n\n"
            f"**Requirement:** {r['sql_prompt'].strip()}\n\n"
            f"**Schema:**\n```sql\n{r['sql_context'].strip()}\n```"
        )
        asst_text = (
            f"```sql\n{r['sql'].strip()}\n```\n\n"
            f"**Query Logic:** {r.get('sql_explanation', '').strip()}"
        )
        comp = (r.get("sql_complexity") or "").lower()
        diff = "intermediate" if comp in ("aggregation", "single join") else "advanced"
        if try_add_record(
            registry,
            buckets["api_backend"],
            task_category="api_backend",
            language="sql",
            difficulty=diff,
            source=f"hf:gretelai/synthetic_text_to_sql:{r['id']}",
            user=prompt_text,
            assistant=asst_text,
            extra_notes="sqlite3_harness_w_context:passed",
        ):
            api_sql_added += 1
            gretel_used_ids.add(str(r["id"]))

    # FastAPI + Python backend + TypeScript API + C++ backend utilities from Magicoder
    api_targets = {"fastapi": 20, "python": 15, "typescript": 20, "cpp": 15}
    api_counts = Counter()
    for r in mc_ds:
        if all(api_counts[k] >= api_targets[k] for k in api_targets):
            break
        raw_lang = (r.get("lang") or "").lower()
        p, s = (r.get("problem") or "").strip(), (r.get("solution") or "").strip()
        pl, sl = p.lower(), s.lower()
        if raw_lang == "python":
            is_fa = "fastapi" in pl or "fastapi" in sl
            cat_l = "fastapi" if is_fa else "python"
            if cat_l == "python" and not any(k in pl for k in ("flask", "rest api", "api endpoint", "sqlite3", "middleware", "jwt", "http server", "webhook", "rate limit")):
                continue
            if api_counts[cat_l] >= api_targets[cat_l]:
                continue
            if not python_blocks_imports_allowed(s, BACKEND_ALLOWED_PY_MODULES):
                continue
            if try_add_record(
                registry,
                buckets["api_backend"],
                task_category="api_backend",
                language=cat_l,
                difficulty=infer_difficulty(p, s, "intermediate"),
                source="hf:ise-uiuc/Magicoder-OSS-Instruct-75K",
                user=p,
                assistant=s,
                require_verified=True,
            ):
                api_counts[cat_l] += 1
        elif raw_lang == "typescript" and api_counts["typescript"] < api_targets["typescript"]:
            if not any(k in pl for k in ("express", "api", "endpoint", "middleware", "server", "route", "fastapi", "rest")):
                continue
            if not has_matching_code_fence(s, "typescript") or not js_has_no_local_requires(s):
                continue
            if try_add_record(
                registry,
                buckets["api_backend"],
                task_category="api_backend",
                language="typescript",
                difficulty=infer_difficulty(p, s, "intermediate"),
                source="hf:ise-uiuc/Magicoder-OSS-Instruct-75K",
                user=p,
                assistant=s,
            ):
                api_counts["typescript"] += 1
        elif raw_lang == "cpp" and api_counts["cpp"] < api_targets["cpp"]:
            if not any(k in pl for k in ("http", "server", "socket", "thread pool", "concurrent", "api", "json", "cache", "rate limit")):
                continue
            if not has_matching_code_fence(s, "cpp"):
                continue
            if try_add_record(
                registry,
                buckets["api_backend"],
                task_category="api_backend",
                language="cpp",
                difficulty=infer_difficulty(p, s, "advanced"),
                source="hf:ise-uiuc/Magicoder-OSS-Instruct-75K",
                user=p,
                assistant=s,
                require_verified=True,
            ):
                api_counts["cpp"] += 1

    # Fill Node.js / JS API endpoints from CodeFeedback up to target 150
    for r in cf_rows:
        if len(buckets["api_backend"]) >= TARGET_COUNTS["api_backend"]:
            break
        if normalize_fence_lang(r.get("lang") or "") != "javascript":
            continue
        q, a = r["query"].strip(), r["answer"].strip()
        ql = q.lower()
        if not any(k in ql for k in ("express", "fastify", "rest api", "api endpoint", "middleware", "jwt", "http.createserver")):
            continue
        if not any(k in a.lower() for k in ("app.get", "app.post", "router.", "req, res", "req,res", "createserver", "express(", "fastify", "jwt", "status(")):
            continue
        if not has_matching_code_fence(a, "javascript") or not js_has_no_local_requires(a):
            continue
        try_add_record(
            registry,
            buckets["api_backend"],
            task_category="api_backend",
            language="nodejs",
            difficulty=infer_difficulty(q, a, "intermediate"),
            source="hf:m-a-p/CodeFeedback-Filtered-Instruction",
            user=q,
            assistant=a,
            require_verified=True,
        )

    # Top-up fallback if any CodeFeedback Python backend needed to hit exact 150
    for r in cf_rows:
        if len(buckets["api_backend"]) >= TARGET_COUNTS["api_backend"]:
            break
        if normalize_fence_lang(r.get("lang") or "") != "python":
            continue
        q, a = r["query"].strip(), r["answer"].strip()
        ql = q.lower()
        if not any(k in ql for k in ("fastapi", "flask", "rest api", "api endpoint", "middleware", "jwt", "pagination", "sqlite3")):
            continue
        if not python_blocks_imports_allowed(a, BACKEND_ALLOWED_PY_MODULES):
            continue
        lang_tag = "fastapi" if ("fastapi" in ql or "fastapi" in a.lower()) else "python"
        try_add_record(
            registry,
            buckets["api_backend"],
            task_category="api_backend",
            language=lang_tag,
            difficulty=infer_difficulty(q, a, "intermediate"),
            source="hf:m-a-p/CodeFeedback-Filtered-Instruction",
            user=q,
            assistant=a,
            require_verified=True,
        )

    stats = {
        "counts": {k: len(v) for k, v in buckets.items()},
        "targets": TARGET_COUNTS,
        "total_built": sum(len(v) for v in buckets.values()),
        "duplicates_rejected": registry.duplicates_rejected,
        "near_duplicates_rejected": registry.near_duplicates_rejected,
        "rejection_counts": dict(sorted(registry.rejections.items())),
        "by_language": dict(sorted(Counter(r["language"] for v in buckets.values() for r in v).items())),
        "by_difficulty": dict(sorted(Counter(r["difficulty"] for v in buckets.values() for r in v).items())),
        "by_verification": dict(sorted(Counter(r["verification_status"] for v in buckets.values() for r in v).items())),
        "by_license": dict(sorted(Counter(r["license"] for v in buckets.values() for r in v).items())),
        "by_source": dict(sorted(Counter(r["source"].split(":")[0] + ":" + r["source"].split(":")[1] if ":" in r["source"] else r["source"] for v in buckets.values() for r in v).items())),
        "source_provenance": SOURCE_PROVENANCE,
    }
    return buckets, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Build expanded 1,100-example dataset.")
    parser.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=DEFAULT_SCRATCH_DIR / "assembly_metrics.json",
    )
    parser.add_argument("--write", action="store_true", help="Write expanded_*.jsonl into --output-dir.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing expanded_*.jsonl files.")
    args = parser.parse_args()

    buckets, stats = build_all_categories(args.scratch_dir)
    if args.metrics_out:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))

    missing = {k: TARGET_COUNTS[k] - len(buckets[k]) for k in TARGET_COUNTS if len(buckets[k]) != TARGET_COUNTS[k]}
    if missing:
        print(f"SHORTFALL_OR_MISMATCH: {missing}")
        return 2

    if args.write:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for cat, rows in buckets.items():
            out_path = args.output_dir / f"expanded_{cat}.jsonl"
            if out_path.exists() and not args.force:
                raise FileExistsError(f"Refusing to overwrite {out_path} without --force")
            with out_path.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote 7 expanded JSONL files ({stats['total_built']} records) to {args.output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
