"""
Path resolution and environment fingerprinting utilities for OFDM & CNN Lab backend.

Ensures all paths (baseline config, ofdm library, Test suite, runs directory)
resolve deterministically regardless of the current working directory.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from functools import lru_cache
from typing import Dict

BACKEND_DIR: Path = Path(__file__).resolve().parent
WEB_DIR: Path = BACKEND_DIR.parent
REPO_ROOT: Path = WEB_DIR.parent
OFDM_PKG_DIR: Path = REPO_ROOT / "ofdm"
TEST_DIR: Path = REPO_ROOT / "Test"
CONFIGS_DIR: Path = OFDM_PKG_DIR / "configs"
BASELINE_CONFIG_PATH: Path = CONFIGS_DIR / "ofdm_baseline.json"
REPO_DATA_DIR: Path = REPO_ROOT / "data"

# Ensure the project root is importable from every backend entry point.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from ofdm.project_paths import (
    CNN_OUTPUTS_DIR, DATA_DIR, WEB_OUTPUTS_DIR,
    resolve_project_path, stored_project_path,
)


def get_dataset_root_dir() -> Path:
    """Dataset library; runtime overrides isolate tests from research data."""
    data_override = os.environ.get("OFDM_DATA_DIR")
    if data_override:
        return resolve_project_path(data_override)
    if os.environ.get("OFDM_WEB_RUNS_DIR"):
        return get_runs_dir() / "datasets"
    return DATA_DIR


def get_dataset_store_dir(purpose: str = "demo") -> Path:
    """Return a purpose-specific dataset location, never a code directory."""
    if purpose not in {"smoke", "demo", "research", "imported"}:
        raise ValueError(f"Unknown dataset purpose: {purpose}")
    target = get_dataset_root_dir() / purpose
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_cnn_runs_dir() -> Path:
    """CNN output location shared by CLI and Web, with test isolation."""
    override = os.environ.get("OFDM_CNN_RUNS_DIR")
    if override:
        target = resolve_project_path(override)
    elif os.environ.get("OFDM_WEB_RUNS_DIR"):
        target = get_runs_dir() / "cnn"
    else:
        target = CNN_OUTPUTS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_runs_dir() -> Path:
    """Return the active runtime directory (defaults to outputs/web/)."""
    env_override = os.environ.get("OFDM_WEB_RUNS_DIR")
    if env_override:
        p = resolve_project_path(env_override)
    else:
        p = WEB_OUTPUTS_DIR
    p.mkdir(parents=True, exist_ok=True)
    (p / "artifacts").mkdir(parents=True, exist_ok=True)
    (p / "configs").mkdir(parents=True, exist_ok=True)
    (p / "tmp").mkdir(parents=True, exist_ok=True)
    return p


def get_db_path() -> Path:
    """Return the SQLite database file path inside the active runs directory."""
    return get_runs_dir() / "ofdm_cnn_lab.db"


def compute_ofdm_code_fingerprint() -> Dict[str, str]:
    """Retrieve code version via Git if available, plus SHA-256 fingerprint of ofdm/*.py."""
    import shutil

    hasher = hashlib.sha256()
    if OFDM_PKG_DIR.exists():
        for py_file in sorted(OFDM_PKG_DIR.glob("*.py")):
            hasher.update(py_file.name.encode("utf-8"))
            hasher.update(py_file.read_bytes())
    src_hash = hasher.hexdigest()[:16]

    git_commit = None
    if shutil.which("git") is not None:
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                git_commit = proc.stdout.strip()
        except (FileNotFoundError, subprocess.SubprocessError, OSError):
            git_commit = None

    return {
        "git_commit": git_commit if git_commit else "unavailable (git not in PATH or not a git repo)",
        "ofdm_src_sha256": src_hash,
        "version_label": f"git:{git_commit} (sha256:{src_hash})" if git_commit else f"sha256:{src_hash} (no-git)",
    }


@lru_cache(maxsize=1)
def _device_info() -> Dict[str, object]:
    """Probe actual CUDA support once; keep OFDM usable without PyTorch/CUDA."""
    try:
        import torch
        if torch.cuda.is_available():
            return {"gpu_available": True, "device_name": torch.cuda.get_device_name(torch.cuda.current_device())}
    except (ImportError, OSError, RuntimeError):
        pass
    return {"gpu_available": False, "device_name": "CPU"}


def get_environment_info() -> Dict[str, object]:
    """Collect environment metadata with a cached hardware probe."""
    import importlib.metadata
    import numpy as np
    import scipy
    import pytest

    torch_version = None
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None

    code_ver = compute_ofdm_code_fingerprint()
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor() or "x86_64",
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pytest_version": pytest.__version__,
        "torch_version": torch_version,
        **_device_info(),
        "code_version": code_ver["version_label"],
        "git_commit": code_ver["git_commit"],
        "ofdm_src_sha256": code_ver["ofdm_src_sha256"],
    }
