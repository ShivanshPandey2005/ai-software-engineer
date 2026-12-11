"""Phase 1: Inspect macOS hardware, Apple Silicon Python, disk, and dependencies.

Read-only audit script. Never modifies system state, datasets, or model weights.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.config import MEMORY_PROFILES, PROJECT_ROOT, load_env_file


def _run_cmd(cmd: List[str]) -> str:
    """Run a quick read-only diagnostic command and return stripped stdout."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _package_version(package_name: str) -> str | None:
    """Return installed version of a Python package or None if missing."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_environment_report() -> Dict[str, Any]:
    """Collect verified system, hardware, CLI tool, and Python package telemetry."""
    load_env_file()
    mem_bytes_raw = _run_cmd(["sysctl", "-n", "hw.memsize"])
    mem_bytes = int(mem_bytes_raw) if mem_bytes_raw.isdigit() else 0
    mem_gb = round(mem_bytes / (1024 ** 3), 2) if mem_bytes else None

    disk_usage = shutil.disk_usage(PROJECT_ROOT)
    free_gb = round(disk_usage.free / (1024 ** 3), 2)
    total_gb = round(disk_usage.total / (1024 ** 3), 2)

    recommended_profile = "16gb" if (mem_gb is not None and mem_gb >= 15.0) else "8gb"

    python_packages = {
        pkg: _package_version(pkg)
        for pkg in (
            "mlx",
            "mlx-lm",
            "huggingface-hub",
            "transformers",
            "datasets",
            "safetensors",
            "PyYAML",
            "fastapi",
            "uvicorn",
            "qdrant-client",
            "fastembed",
            "pytest",
        )
    }

    cli_tools = {
        tool: shutil.which(tool)
        for tool in ("python3", "python3.11", "python3.12", "ollama", "docker", "node", "npm", "git", "brew")
    }

    rosetta_check = _run_cmd(["sysctl", "-n", "sysctl.proc_translated"])

    return {
        "workspace_root": str(PROJECT_ROOT),
        "os": platform.system(),
        "os_version": _run_cmd(["sw_vers", "-productVersion"]) or platform.release(),
        "architecture": platform.machine(),
        "is_rosetta_translated": rosetta_check == "1",
        "chip": _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or "unknown",
        "physical_cores": _run_cmd(["sysctl", "-n", "hw.physicalcpu"]) or "unknown",
        "unified_memory_gb": mem_gb,
        "recommended_memory_profile": recommended_profile,
        "disk_total_gb": total_gb,
        "disk_free_gb": free_gb,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_compatible_for_mlx": sys.version_info >= (3, 11),
        "xcode_clt_path": _run_cmd(["xcode-select", "-p"]) or None,
        "cli_tools": cli_tools,
        "python_packages": python_packages,
    }


def main() -> int:
    """Print human-readable or JSON hardware & dependency diagnostics."""
    as_json = "--json" in sys.argv
    report = collect_environment_report()

    if as_json:
        print(json.dumps(report, indent=2))
        return 0

    print("=" * 72)
    print("CUSTOM AI SOFTWARE ENGINEER — Environment & Hardware Audit")
    print("=" * 72)
    print(f"Workspace          : {report['workspace_root']}")
    print(f"OS / Arch          : {report['os']} {report['os_version']} ({report['architecture']})")
    print(f"Chip / Cores       : {report['chip']} ({report['physical_cores']} cores)")
    print(f"Unified Memory     : {report['unified_memory_gb']} GB -> Recommended profile: {report['recommended_memory_profile']}")
    print(f"Disk Free / Total  : {report['disk_free_gb']} GB free / {report['disk_total_gb']} GB total")
    print(f"Python Runtime     : {report['python_version']} ({report['python_executable']})")
    print(f"Rosetta Translated : {report['is_rosetta_translated']}")

    if not report["python_compatible_for_mlx"]:
        print("\n[WARN] Active Python < 3.11. Modern mlx-lm requires Python >= 3.11 (use Python 3.11 or 3.12 venv).")
    if report["is_rosetta_translated"]:
        print("\n[WARN] Running under Rosetta x86_64 emulation! Recreate venv using native arm64 Python.")

    print("\nCLI Tooling:")
    for name, path in report["cli_tools"].items():
        status = path if path else "NOT FOUND"
        print(f"  - {name:<12}: {status}")

    print("\nPython Packages (Active Interpreter):")
    for pkg, ver in report["python_packages"].items():
        status = ver if ver else "not installed"
        print(f"  - {pkg:<16}: {status}")

    if report["recommended_memory_profile"] == "8gb":
        p8 = MEMORY_PROFILES["8gb"]
        print(
            "\n[INFO] 8 GB Unified Memory detected: keep MEMORY_PROFILE=8gb in .env "
            f"(4-bit QLoRA, batch_size={p8.batch_size}, grad_accum={p8.grad_accumulation_steps}, "
            f"max_seq_length={p8.max_seq_length})."
        )
    if (report["disk_free_gb"] or 0) < 15:
        print("\n[WARN] Low free disk space (< 15 GB). Keep caches minimal.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
