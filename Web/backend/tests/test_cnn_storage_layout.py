"""Regression checks for shared CNN output discovery and explicit data selection."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from Web.backend.services import cnn_service
from Web.backend.adapters import cnn_adapter


def test_shared_store_preserves_cli_ids_and_does_not_duplicate_web_runs(tmp_path, monkeypatch):
    store = tmp_path / "outputs" / "cnn"
    for name in ("smoke", "run_web"):
        folder = store / name
        folder.mkdir(parents=True)
        (folder / "training_summary.json").write_text('[{"branch":"A","status":"success"}]', encoding="utf-8")
    monkeypatch.setattr(cnn_service, "get_cnn_runs_dir", lambda: store)
    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(cnn_service, "list_runs", lambda **kwargs: {"items": [{"run_id": "run_web", "summary": {}}]})

    runs = cnn_service.discover_cnn_runs()

    assert {run["run_id"] for run in runs} == {"fs_cnn_smoke", "run_web"}
    assert cnn_service.find_cnn_run_dir("fs_cnn_smoke") == store / "smoke"
    assert cnn_service.find_cnn_run_dir("run_web") == store / "run_web"
    assert cnn_service.find_cnn_run_dir("fs_cnn_../outside") is None


def test_cli_discovery_uses_recorded_dataset_identity(tmp_path, monkeypatch):
    store = tmp_path / "cnn"
    folder = store / "research_run"
    folder.mkdir(parents=True)
    (folder / "training_summary.json").write_text("[]", encoding="utf-8")
    (folder / "dataset_manifest.json").write_text(json.dumps({
        "npz_sha256": "a" * 64, "data_path": "data/research/my_dataset/data.npz",
    }), encoding="utf-8")
    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(cnn_service, "get_cnn_runs_dir", lambda: store)
    monkeypatch.setattr(cnn_service, "list_runs", lambda **kwargs: {"items": []})
    monkeypatch.setattr(cnn_service, "list_dataset_records", lambda: [{
        "dataset_id": "ds_research", "name": "Research data", "fingerprint": "a" * 20,
        "npz_path": str(tmp_path / "data.npz"),
    }])

    run = cnn_service.discover_cnn_runs()[0]

    assert run["dataset_id"] == "ds_research"
    assert run["dataset_name"] == "Research data"


def test_adapter_rejects_unknown_dataset_instead_of_guessing(monkeypatch):
    from Web.backend.repositories import db

    monkeypatch.setattr(db, "get_dataset_record", lambda dataset_id: None)
    with pytest.raises(ValueError, match="dataset"):
        cnn_adapter.resolve_manifest_dataset("missing")


@pytest.mark.parametrize("payload,expected", [
    ({"dataset_id": "missing"}, "Dataset ID"),
    ({"training_mode": "dataset"}, "dataset_id"),
])
def test_training_job_requires_unambiguous_dataset(tmp_path, monkeypatch, payload, expected):
    from Web.backend.repositories import db
    from Web.backend.services import dataset_service
    from Web.backend.workers.job_manager import JobManager

    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "runtime"))
    db.init_db()
    monkeypatch.setattr(dataset_service, "discover_repo_datasets", lambda: [
        {"dataset_id": "first", "npz_path": "first.npz"},
        {"dataset_id": "second", "npz_path": "second.npz"},
    ])
    manager = JobManager()
    try:
        job = manager.submit_job("cnn_train", payload, sync=True)
    finally:
        manager._executor.shutdown(wait=True)
    assert job["status"] == "failed"
    assert expected in db.get_run(job["run_id"])["error_text"]
