"""Shared locations for project assets, independent of the entry point or cwd.

New records store project-relative paths. Legacy names remain resolvable after
the November 2026 directory migration; external files keep absolute paths.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = REPO_ROOT / "outputs"
CNN_OUTPUTS_DIR = OUTPUTS_DIR / "cnn"
OFDM_OUTPUTS_DIR = OUTPUTS_DIR / "ofdm"
WEB_OUTPUTS_DIR = OUTPUTS_DIR / "web"

# Longest/specific prefixes must precede the general Web/runs prefix.
LEGACY_PATH_MAPPINGS = (
    ("src/ofdm", "ofdm"),
    ("configs", "ofdm/configs"),
    ("Web/runs/datasets/ds_10160a675d", "data/demo/ds_10160a675d"),
    ("Web/runs/datasets/ds_bb6fca60ef", "data/research/ds_bb6fca60ef"),
    ("data/cnn_smoke", "data/smoke/cnn_smoke_216_v1"),
    ("data/demo_small", "data/demo/demo_90_v1"),
    ("Web/runs/cnn", "outputs/cnn"),
    ("Cnn/runs", "outputs/cnn"),
    ("Web/runs", "outputs/web"),
    ("demo_output", "outputs/ofdm/demo"),
)


def _updated_relative_path(value: Path) -> Path:
    for old, new in LEGACY_PATH_MAPPINGS:
        try:
            suffix = value.relative_to(Path(old))
        except ValueError:
            continue
        return Path(new) / suffix
    return value


def resolve_project_path(value: str | Path) -> Path:
    """Resolve a stored path, including aliases for migrated project folders."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        return (REPO_ROOT / _updated_relative_path(path)).resolve()
    try:
        relative = path.relative_to(REPO_ROOT)
    except ValueError:
        # Historical absolute paths copied from another machine can be rebased
        # when they clearly identify this project and the new target exists.
        if not path.exists():
            parts = path.parts
            for index, part in enumerate(parts[:-1]):
                if part.casefold() == "code":
                    candidate = REPO_ROOT / _updated_relative_path(Path(*parts[index + 1 :]))
                    if candidate.exists():
                        return candidate.resolve()
        return path.resolve()
    return (REPO_ROOT / _updated_relative_path(relative)).resolve()


def stored_project_path(value: str | Path) -> str:
    """Use portable POSIX paths inside the project; preserve external paths."""
    path = resolve_project_path(value)
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
