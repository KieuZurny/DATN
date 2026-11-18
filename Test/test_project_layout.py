"""Regression checks for portable storage and dataset preservation."""

from pathlib import Path

import pytest

from ofdm import project_paths


def test_stored_project_paths_survive_a_different_working_directory(tmp_path, monkeypatch):
    root = tmp_path / "project"
    bundle = root / "data" / "demo" / "example.npz"
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"dataset")
    monkeypatch.setattr(project_paths, "REPO_ROOT", root)
    monkeypatch.chdir(tmp_path)
    stored = project_paths.stored_project_path(bundle)
    assert stored == "data/demo/example.npz"
    assert project_paths.resolve_project_path(stored).read_bytes() == b"dataset"


def test_legacy_dataset_alias_resolves_to_migrated_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(project_paths, "REPO_ROOT", tmp_path)
    expected = tmp_path / "data/smoke/cnn_smoke_216_v1/example.npz"
    assert project_paths.resolve_project_path("data/cnn_smoke/example.npz") == expected
    assert project_paths.resolve_project_path(tmp_path / "data/cnn_smoke/example.npz") == expected


def test_external_files_keep_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(project_paths, "REPO_ROOT", tmp_path / "project")
    external = tmp_path / "external" / "example.npz"
    assert Path(project_paths.stored_project_path(external)) == external


def test_legacy_source_and_configuration_paths_resolve_after_flattening(tmp_path, monkeypatch):
    monkeypatch.setattr(project_paths, "REPO_ROOT", tmp_path)
    assert project_paths.resolve_project_path("src/ofdm/config.py") == tmp_path / "ofdm/config.py"
    assert project_paths.resolve_project_path("configs/ofdm_baseline.json") == tmp_path / "ofdm/configs/ofdm_baseline.json"
    assert project_paths.stored_project_path(tmp_path / "configs/ofdm_baseline.json") == "ofdm/configs/ofdm_baseline.json"


def test_old_machine_absolute_path_rebases_only_to_existing_asset(tmp_path, monkeypatch):
    root = tmp_path / "restored"
    moved = root / "outputs/cnn/smoke/best.pt"
    moved.parent.mkdir(parents=True)
    moved.write_bytes(b"checkpoint")
    monkeypatch.setattr(project_paths, "REPO_ROOT", root)
    historical = tmp_path / "old_machine/Code/Cnn/runs/smoke/best.pt"
    assert project_paths.resolve_project_path(historical) == moved
    missing = tmp_path / "old_machine/Code/Cnn/runs/missing/best.pt"
    assert project_paths.resolve_project_path(missing) == missing


def test_cli_refuses_to_overwrite_existing_dataset(tmp_path):
    from ofdm.__main__ import run_generate
    from ofdm.config import OFDMConfig

    existing = tmp_path / "ofdm_baseline_demo.npz"
    existing.write_bytes(b"keep this experiment")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_generate(OFDMConfig(), 1, str(tmp_path))
    assert existing.read_bytes() == b"keep this experiment"
