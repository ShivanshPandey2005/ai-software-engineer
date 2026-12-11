"""Safe, semantics-preserving training-split preprocessing for max_seq_length=512.

Reads the existing `data/processed/train.jsonl` alongside read-only metadata in
`data/raw/*.jsonl`, applies strictly lossless boilerplate/clutter cleanup (never
chopping code or modifying `data/raw/`, `valid.jsonl`, `test.jsonl`, or
`eval_suite.jsonl`), re-verifies syntax on any touched assistant code blocks,
tokenizes with the actual Qwen2.5-Coder tokenizer, keeps only examples whose
full chat conversation fits cleanly within `max_seq_length` (512 tokens),
excludes remaining oversized examples with explicit reasons, and re-runs
deduplication + zero-leakage audits against `valid.jsonl` and `test.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from prepare_dataset import (  # noqa: E402
    PreparedExample,
    audit_zero_leakage,
    build_shingles,
    jaccard_similarity,
    normalize_text,
    sha256_text,
)
from validate_dataset import extract_fenced_blocks, validate_assistant_code  # noqa: E402

DEFAULT_TOKENIZER_DIR = ROOT / "models" / "base" / "qwen2.5-coder-1.5b-instruct-4bit"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_RAW_DIR = ROOT / "data" / "raw"

FENCE_SPLIT_RE = re.compile(r"(```[a-zA-Z0-9_+-]*\n[\s\S]*?```)")

CPP_HEADER_CUES: Dict[str, Tuple[str, ...]] = {
    "vector": ("vector",),
    "string": ("string", "to_string", "stoi", "stoll", "substr"),
    "algorithm": (
        "sort(",
        "reverse(",
        "min(",
        "max(",
        "lower_bound",
        "upper_bound",
        "fill(",
        "swap(",
        "min_element",
        "max_element",
        "__gcd",
        "next_permutation",
    ),
    "unordered_map": ("unordered_map",),
    "unordered_set": ("unordered_set",),
    "map": ("map<", "multimap<"),
    "set": ("set<", "multiset<"),
    "queue": ("queue<", "priority_queue<"),
    "stack": ("stack<",),
    "deque": ("deque<",),
    "climits": ("INT_MAX", "INT_MIN", "LLONG_MAX", "LLONG_MIN"),
    "cmath": ("abs(", "sqrt(", "pow(", "ceil(", "floor(", "log2("),
    "cstdint": ("int64_t", "uint64_t", "int32_t", "uint32_t"),
    "numeric": ("accumulate(", "iota(", "gcd(", "lcm(", "partial_sum("),
    "functional": ("function<", "greater<", "less<"),
    "utility": ("pair<", "make_pair", "move("),
    "iostream": ("cout", "cin", "endl"),
}


def transform_prose_outside_fences(text: str, transform_fn: Callable[[str], str]) -> str:
    """Apply `transform_fn` strictly to markdown prose outside ```...``` blocks."""
    parts = FENCE_SPLIT_RE.split(text)
    out: List[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
        else:
            out.append(transform_fn(part))
    return "".join(out)


def prune_unused_cpp_headers(asst: str, clang_bin: str = "clang++") -> str:
    """Prune unused STD_CPP_HEADERS includes only if clang++ -std=c++20 compiles cleanly."""
    if "#include <algorithm>\n#include <climits>" not in asst:
        return asst
    new_asst = asst
    for lang, code in extract_fenced_blocks(asst):
        if lang not in ("cpp", "c++") or "#include <algorithm>\n#include <climits>" not in code:
            continue
        lines = code.splitlines()
        hdr_lines: List[str] = []
        body_lines: List[str] = []
        in_hdr = True
        for ln in lines:
            if in_hdr and (
                ln.startswith("#include ")
                or ln.strip() == "using namespace std;"
                or ln.strip() == ""
            ):
                hdr_lines.append(ln)
            else:
                in_hdr = False
                body_lines.append(ln)
        body = "\n".join(body_lines)
        kept_hdrs: List[str] = []
        for hl in hdr_lines:
            if hl.strip() == "using namespace std;":
                kept_hdrs.append(hl)
                continue
            if not hl.startswith("#include "):
                continue
            hdr_name = hl.split("<")[-1].split(">")[0]
            cues = CPP_HEADER_CUES.get(hdr_name, ())
            if any(c in body for c in cues):
                kept_hdrs.append(hl)
        candidate = "\n".join(kept_hdrs) + "\n\n" + body
        try:
            proc = subprocess.run(
                [clang_bin, "-fsyntax-only", "-std=c++20", "-x", "c++", "-"],
                input=candidate,
                text=True,
                capture_output=True,
                timeout=10,
            )
            if proc.returncode == 0:
                new_asst = new_asst.replace(code, candidate, 1)
        except (OSError, subprocess.SubprocessError):
            continue
    return new_asst


def clean_prompt_lossless(prompt: str) -> str:
    """Strip genuinely redundant wrapper preambles/blank clutter without altering meaning."""
    s = prompt.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    s = re.sub(
        r"^You are an expert Python programmer\. You will be given a question "
        r"\(problem specification\) and will generate a correct Python program that "
        r"matches the specification and passes all tests\.\s*(?:###\s*)?Question:\s*",
        "",
        s,
    )

    def _compact_starter(match: re.Match[str]) -> str:
        code = match.group(1)
        sig_lines = [
            ln.strip()
            for ln in code.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if len(sig_lines) <= 2 and any(ln.startswith("class Solution") for ln in sig_lines):
            return "\n\nSignature: `" + " ".join(sig_lines) + "`"
        return "\n\nStarter:\n" + "\n".join(ln for ln in code.splitlines() if ln.strip())

    s = re.sub(
        r"\s*### Format: You will use the following starter code to write the solution to the problem "
        r"and enclose your code within delimiters\.\s*(```python\n.*?\n```)\s*"
        r"(?:### Answer: \(use the provided format with backticks\))?\s*$",
        _compact_starter,
        s,
        flags=re.S,
    )
    s = transform_prose_outside_fences(
        s,
        lambda prose: re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+(?=\n|$)", "", prose)),
    )
    return s.strip()


def _clean_debugbench_prose(prose: str) -> str:
    s = prose.replace("\\n", "\n").replace("\\'", "'")
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    kept_lines: List[str] = []
    for ln in s.splitlines():
        low = ln.lower()
        stripped = ln.strip()
        if "upvote" in low:
            continue
        if re.match(r"^!\[[^\]]*\]\(https?://[^)]+\)$", stripped):
            continue
        if re.match(r"^Runtime:\s*\d+\s*ms,\s*faster than", stripped, re.I):
            continue
        if re.match(r"^Memory Usage:\s*[0-9.]+\s*[KMG]B,\s*less than", stripped, re.I):
            continue
        if re.match(r"^-\s*(?:Time|Space)\s*complexity:\s*$", stripped, re.I):
            continue
        kept_lines.append(ln)
    return "\n".join(kept_lines)


def clean_assistant_lossless(assistant: str) -> str:
    """Remove HTML comments, forum spam, duplicate DebugBench code blocks, and excess blanks."""
    s = assistant.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    if "### Bug Explanation" in s and "### Corrected Code" in s:
        parts = s.split("### Corrected Code")
        if len(parts) == 2:
            head, tail = parts[0], parts[1]
            head = transform_prose_outside_fences(head, _clean_debugbench_prose)
            corr_blocks = extract_fenced_blocks(tail)
            if corr_blocks:
                corr_norm = re.sub(r"\s+", "", corr_blocks[0][1])

                def _strip_dup_fence(m: re.Match[str]) -> str:
                    inner_norm = re.sub(r"\s+", "", m.group(1))
                    if inner_norm == corr_norm or (
                        len(inner_norm) > 80 and (inner_norm in corr_norm or corr_norm in inner_norm)
                    ):
                        return ""
                    return m.group(0)

                head = re.sub(r"```[a-zA-Z0-9_+]*\n(.*?)```", _strip_dup_fence, head, flags=re.S)
            for _ in range(4):
                head = re.sub(
                    r"(?:^|\n)#+\s*(?:Fix Approach|Intuition|Approach|Complexity|Code)\s*(?=\n+(?:#+\s*|\Z))",
                    "",
                    head,
                )
            s = head.rstrip() + "\n\n### Corrected Code" + tail
        s = prune_unused_cpp_headers(s)

    s = re.sub(
        r"^(?:Sure[,!.]\s*|Certainly[,!.]\s*)?(?:Here(?:'s| is) (?:a |an |the )?"
        r"(?:corrected |updated |modified |complete |working |example )?"
        r"(?:version of the |implementation of |code for |solution(?: to [^\n:]+)?|"
        r"JavaScript function[^\n:]*|Python function[^\n:]*):)\s*\n+",
        "",
        s,
        flags=re.I,
    )
    s = re.sub(
        r"\n+(?:I hope this helps[!.]?|Let me know if you have any (?:further )?questions[!.]?|"
        r"Feel free to ask[^.\n]*[!.]?)\s*$",
        "",
        s,
        flags=re.I,
    )
    s = transform_prose_outside_fences(
        s,
        lambda prose: re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+(?=\n|$)", "", prose)),
    )
    return s.strip()


def load_raw_metadata_index(raw_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Map normalized user-prompt SHA-256 hashes from `data/raw` to full provenance metadata."""
    meta_map: Dict[str, Dict[str, Any]] = {}
    seed_path = raw_dir / "seed_coding_dataset.jsonl"
    if seed_path.is_file():
        for line in seed_path.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            u = r.get("instruction") or next(m["content"] for m in r.get("messages", []) if m["role"] == "user")
            a = r.get("output") or next(m["content"] for m in r.get("messages", []) if m["role"] == "assistant")
            val = validate_assistant_code(a, r.get("language", "general"))
            meta_map[sha256_text(normalize_text(u))] = {
                "task_type": r.get("task_type"),
                "task_category": r.get("task_type"),
                "language": r.get("language", "general"),
                "difficulty": r.get("difficulty", "intermediate"),
                "source": "raw:seed_coding_dataset.jsonl",
                "license": "project_curated_original",
                "verification_status": val["verification_status"],
                "verification_notes": val["verification_notes"],
            }
    for p in sorted(raw_dir.glob("expanded_*.jsonl")):
        for line in p.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            u = next(m["content"] for m in r["messages"] if m["role"] == "user")
            meta_map[sha256_text(normalize_text(u))] = {
                "task_type": r.get("task_type"),
                "task_category": r.get("task_category"),
                "language": r.get("language"),
                "difficulty": r.get("difficulty"),
                "source": r.get("source"),
                "license": r.get("license"),
                "source_revision": r.get("source_revision"),
                "source_url": r.get("source_url"),
                "verification_status": r.get("verification_status"),
                "verification_notes": r.get("verification_notes"),
            }
    return meta_map


def count_chat_tokens(tok: Any, messages: List[Dict[str, str]]) -> Tuple[int, int, List[int]]:
    full_ids = tok.apply_chat_template(messages, tokenize=True)
    prompt_ids = tok.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=True)
    if not isinstance(full_ids, list):
        full_ids = full_ids["input_ids"]
    if not isinstance(prompt_ids, list):
        prompt_ids = prompt_ids["input_ids"]
    return len(full_ids), len(prompt_ids), full_ids


def classify_oversized_reason(tok: Any, messages: List[Dict[str, str]], full_ids: List[int], prompt_len: int, max_seq_len: int) -> str:
    if prompt_len >= max_seq_len:
        return "prompt_ge_512_zero_assistant_tokens"
    asst = messages[-1]["content"]
    kept_asst = tok.decode(full_ids[prompt_len:max_seq_len], skip_special_tokens=True)
    kept_fences = sum(1 for ln in kept_asst.splitlines() if ln.lstrip().startswith("```"))
    total_fences = sum(1 for ln in asst.splitlines() if ln.lstrip().startswith("```"))
    if total_fences > 0 and kept_fences % 2 == 1:
        return "exceeds_512_code_fence_cut_mid_block"
    if total_fences > 0 and kept_fences >= total_fences:
        return "exceeds_512_trailing_prose_truncated"
    return "exceeds_512_multi_block_or_long_explanation"


def _to_prepared_example(
    messages: List[Dict[str, str]],
    meta: Dict[str, Any],
    source_file: str = "train.jsonl",
    source_line: int = 0,
) -> PreparedExample:
    u = messages[1]["content"]
    a = messages[2]["content"]
    nu = normalize_text(u)
    na = normalize_text(a)
    return PreparedExample(
        messages=messages,
        task_type=str(meta.get("task_type") or "code_generation"),
        language=str(meta.get("language") or "general"),
        difficulty=str(meta.get("difficulty") or "intermediate"),
        source=str(meta.get("source") or "unknown"),
        source_file=str(meta.get("source_file") or source_file),
        source_line=int(meta.get("source_line") or source_line),
        verification_status=str(meta.get("verification_status") or "unverified_manual_review"),
        verification_notes=str(meta.get("verification_notes") or ""),
        user_hash=sha256_text(nu),
        pair_hash=sha256_text(f"{nu}\n---\n{na}"),
        assistant_hash=sha256_text(na),
        shingles=build_shingles(u),
    )


def preprocess_train_split(
    processed_dir: Path,
    raw_dir: Path,
    tokenizer_dir: Path,
    max_seq_length: int = 512,
    write: bool = False,
) -> Dict[str, Any]:
    """Process `train.jsonl` safely without modifying `data/raw`, `valid.jsonl`, or `test.jsonl`."""
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    raw_meta = load_raw_metadata_index(raw_dir)

    train_path = processed_dir / "train.jsonl"
    valid_path = processed_dir / "valid.jsonl"
    test_path = processed_dir / "test.jsonl"
    manifest_path = processed_dir / "dataset_manifest.json"
    excluded_path = processed_dir / "train_excluded_gt512.jsonl"

    train_rows = [json.loads(l) for l in train_path.open("r", encoding="utf-8") if l.strip()]
    valid_rows = [json.loads(l) for l in valid_path.open("r", encoding="utf-8") if l.strip()]
    test_rows = [json.loads(l) for l in test_path.open("r", encoding="utf-8") if l.strip()]

    before_tokens_total = 0
    before_tokens_retained_512 = 0
    before_gt512 = 0
    before_prompt_ge512 = 0

    after_kept_tokens_total = 0
    kept_records: List[Dict[str, Any]] = []
    kept_prepared: List[PreparedExample] = []
    excluded_records: List[Dict[str, Any]] = []
    excluded_reasons: Counter = Counter()

    syntax_recheck_reverted = 0
    modified_count = 0
    exact_dups_removed = 0
    near_dups_removed = 0

    seen_user_hashes: Set[str] = set()
    seen_asst_hashes: Set[str] = set()
    seen_shingles: List[frozenset[str]] = []

    for idx, row in enumerate(train_rows, 1):
        msgs = row["messages"]
        sys_msg, orig_u, orig_a = msgs[0]["content"], msgs[1]["content"], msgs[2]["content"]
        orig_u_hash = sha256_text(normalize_text(orig_u))
        meta = dict(raw_meta.get(orig_u_hash, {}))

        b_total, b_prompt, _ = count_chat_tokens(tok, msgs)
        before_tokens_total += b_total
        before_tokens_retained_512 += min(b_total, max_seq_length)
        if b_total > max_seq_length:
            before_gt512 += 1
        if b_prompt >= max_seq_length:
            before_prompt_ge512 += 1

        # Apply lossless cleanup
        clean_u = clean_prompt_lossless(orig_u)
        clean_a = clean_assistant_lossless(orig_a)

        # Safety gate: never allow cleanup to break code syntax
        if clean_a != orig_a:
            recheck = validate_assistant_code(clean_a, str(meta.get("language", "general")))
            if recheck["verification_status"] == "failed":
                clean_a = orig_a
                syntax_recheck_reverted += 1
            elif meta.get("verification_status") == "verified" and recheck["verification_status"] != "verified":
                clean_a = orig_a
                syntax_recheck_reverted += 1

        new_msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": clean_u},
            {"role": "assistant", "content": clean_a},
        ]
        a_total, a_prompt, a_ids = count_chat_tokens(tok, new_msgs)

        if a_total > max_seq_length or (a_total - a_prompt) <= 0:
            reason = classify_oversized_reason(tok, new_msgs, a_ids, a_prompt, max_seq_length)
            excluded_reasons[reason] += 1
            excluded_records.append(
                {
                    "original_train_index": idx,
                    "exclusion_reason": reason,
                    "original_tokens": b_total,
                    "cleaned_tokens": a_total,
                    "cleaned_prompt_tokens": a_prompt,
                    **meta,
                    "messages": new_msgs,
                }
            )
            continue

        # Exact & near-duplicate safety verification after prompt cleanup
        uh = sha256_text(normalize_text(clean_u))
        ah = sha256_text(normalize_text(clean_a))
        sh = build_shingles(clean_u)
        if uh in seen_user_hashes or ah in seen_asst_hashes:
            exact_dups_removed += 1
            excluded_reasons["post_clean_exact_duplicate"] += 1
            continue
        if sh and any(jaccard_similarity(sh, prev) >= 0.85 for prev in seen_shingles):
            near_dups_removed += 1
            excluded_reasons["post_clean_near_duplicate"] += 1
            continue

        seen_user_hashes.add(uh)
        seen_asst_hashes.add(ah)
        if sh:
            seen_shingles.append(sh)

        if clean_u != orig_u or clean_a != orig_a:
            modified_count += 1

        after_kept_tokens_total += a_total
        kept_records.append({"messages": new_msgs})
        kept_prepared.append(_to_prepared_example(new_msgs, meta, source_file="train.jsonl", source_line=idx))

    # Build PreparedExample lists for untouched valid.jsonl and test.jsonl to run full leakage audit
    valid_prepared = [
        _to_prepared_example(r["messages"], raw_meta.get(sha256_text(normalize_text(r["messages"][1]["content"])), {}))
        for r in valid_rows
    ]
    test_prepared = [
        _to_prepared_example(r["messages"], raw_meta.get(sha256_text(normalize_text(r["messages"][1]["content"])), {}))
        for r in test_rows
    ]
    leakage = audit_zero_leakage(kept_prepared, valid_prepared, test_prepared, near_dup_threshold=0.85)

    # Verify zero kept records have unclosed code fences or > 512 tokens
    incomplete_fences = 0
    for rec in kept_records:
        asst = rec["messages"][-1]["content"]
        if sum(1 for ln in asst.splitlines() if ln.lstrip().startswith("```")) % 2 != 0:
            incomplete_fences += 1

    kept_by_cat = dict(sorted(Counter(p.task_type for p in kept_prepared).items()))
    kept_by_lang = dict(sorted(Counter(p.language for p in kept_prepared).items()))
    kept_by_diff = dict(sorted(Counter(p.difficulty for p in kept_prepared).items()))
    kept_by_ver = dict(sorted(Counter(p.verification_status for p in kept_prepared).items()))
    excl_indices = {e["original_train_index"] for e in excluded_records}
    kept_lic_counter = Counter()
    for idx, row in enumerate(train_rows, 1):
        if idx not in excl_indices:
            u_orig = row["messages"][1]["content"]
            meta = raw_meta.get(sha256_text(normalize_text(u_orig)), {})
            kept_lic_counter[meta.get("license", "project_curated_original")] += 1

    summary: Dict[str, Any] = {
        "max_seq_length": max_seq_length,
        "before_train_count": len(train_rows),
        "after_train_count": len(kept_records),
        "modified_kept_count": modified_count,
        "excluded_count": len(excluded_records),
        "excluded_reasons": dict(sorted(excluded_reasons.items())),
        "syntax_recheck_reverted": syntax_recheck_reverted,
        "post_clean_exact_dups_removed": exact_dups_removed,
        "post_clean_near_dups_removed": near_dups_removed,
        "token_metrics": {
            "before_total_raw_tokens": before_tokens_total,
            "before_tokens_retained_at_512": before_tokens_retained_512,
            "before_retention_pct": round(100.0 * before_tokens_retained_512 / max(1, before_tokens_total), 2),
            "before_gt_512_count": before_gt512,
            "before_prompt_ge_512_count": before_prompt_ge512,
            "after_kept_total_tokens": after_kept_tokens_total,
            "after_kept_tokens_retained_at_512": after_kept_tokens_total,
            "after_retention_pct": 100.0,
            "after_gt_512_count": 0,
            "after_prompt_ge_512_count": 0,
            "after_incomplete_code_blocks": incomplete_fences,
            "after_complete_answers_fitting": len(kept_records),
        },
        "kept_distributions": {
            "category": kept_by_cat,
            "language": kept_by_lang,
            "difficulty": kept_by_diff,
            "verification_status": kept_by_ver,
            "license": dict(sorted(kept_lic_counter.items())),
        },
        "leakage_audit": leakage,
    }

    if write:
        if not leakage["passed"]:
            raise RuntimeError(f"Leakage audit failed after preprocessing: {leakage}")
        train_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in kept_records) + "\n",
            encoding="utf-8",
        )
        excluded_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in excluded_records) + "\n",
            encoding="utf-8",
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["counts"]["train_before_seq512_filter"] = len(train_rows)
        manifest["counts"]["train_excluded_gt512"] = len(excluded_records)
        manifest["counts"]["train"] = len(kept_records)
        manifest["counts"]["total_active_splits"] = len(kept_records) + len(valid_rows) + len(test_rows)
        manifest["distributions"]["train_category"] = kept_by_cat
        manifest["train_seq_len_preprocessing"] = summary
        manifest["leakage_audit"] = leakage
        manifest["sha256"]["train.jsonl"] = sha256_text(train_path.read_text(encoding="utf-8"))
        manifest["sha256"]["train_excluded_gt512.jsonl"] = sha256_text(excluded_path.read_text(encoding="utf-8"))
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess train.jsonl safely for max_seq_length=512.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--write", action="store_true", help="Write cleaned train.jsonl, exclusion audit, and manifest.")
    args = parser.parse_args()

    summary = preprocess_train_split(
        processed_dir=args.processed_dir,
        raw_dir=args.raw_dir,
        tokenizer_dir=args.tokenizer_dir,
        max_seq_length=args.max_seq_length,
        write=args.write,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["leakage_audit"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
