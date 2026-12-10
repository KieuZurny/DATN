"""Web CNN cancellation stops training, skips evaluation, and preserves partial artifacts."""
from __future__ import annotations

import json
from ofdm.project_paths import resolve_project_path, stored_project_path
import pytest

import Cnn.train as training
from ofdm.config import OFDMConfig
from ofdm.dataset import generate_dataset
from Web.backend.adapters import cnn_adapter
from Web.backend.adapters.cnn_contract import DatasetManifest, TrainConfig


@pytest.fixture
def bundle_path(tmp_path):
    generate_dataset(
        OFDMConfig(channel_types=["awgn"]), num_frames_per_condition=6,
        snr_list=[10.0], output_dir=tmp_path / "data", dataset_name="bundle",
    )
    return tmp_path / "data" / "bundle.npz"


def test_web_adapter_stops_on_cancel_and_skips_evaluation(tmp_path, monkeypatch, bundle_path):
    monkeypatch.setattr(training, "train_one_epoch", lambda *args: (1.0, 0.5))
    monkeypatch.setattr(training, "evaluate_split", lambda *args: (1.0, 0.5))

    def unexpected_evaluation(*args, **kwargs):
        pytest.fail("Cancelled training must not start automatic evaluation")

    monkeypatch.setattr(cnn_adapter, "evaluate_run_directory", unexpected_evaluation)
    callbacks = []

    def cancel(info):
        callbacks.append((info["branch"], info["epoch"]))
        return False

    manifest = DatasetManifest("bundle", "", "1.0.0", ["QPSK", "16QAM", "64QAM"],
                               {"QPSK": 0, "16QAM": 1, "64QAM": 2})
    output = tmp_path / "run"
    result = cnn_adapter.PyTorchTrainerAdapter().train(
        manifest, TrainConfig(branch="ALL", epochs=3, device="cpu"),
        epoch_callback=cancel, output_dir=output, data_path=bundle_path,
    )
    assert callbacks == [("A", 1)]
    assert result["status"] == "cancelled"
    assert result["evaluation"] == {}
    assert result["evaluated_split"] is None
    assert len(result["branch_results"]) == 1
    assert len(list(output.rglob("best.pt"))) == 1
    summary = json.loads((output / "training_summary.json").read_text(encoding="utf-8"))
    assert summary == [{**item, "checkpoint_path": stored_project_path(item["checkpoint_path"])}
                       for item in result["branch_results"]]
    assert summary[0]["status"] == "cancelled"


def test_cancelled_cnn_job_preserves_incomplete_artifacts_without_success_progress(
    tmp_path, monkeypatch, bundle_path,
):
    from Web.backend.repositories import db
    from Web.backend.workers.job_manager import JobManager

    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "web_runs"))
    db.init_db()
    manager = JobManager()

    def request_cancel_during_epoch(*args):
        running_job = db.list_jobs()[0]
        manager.request_cancel(running_job["job_id"])
        return 1.0, 0.5

    def unexpected_evaluation(*args, **kwargs):
        pytest.fail("Cancelled jobs must not start automatic evaluation")

    monkeypatch.setattr(training, "train_one_epoch", request_cancel_during_epoch)
    monkeypatch.setattr(training, "evaluate_split", lambda *args: (1.0, 0.5))
    monkeypatch.setattr(cnn_adapter, "evaluate_run_directory", unexpected_evaluation)
    try:
        job = manager.submit_job("cnn_train", {
            "data_path": str(bundle_path), "branches": ["A", "B", "C"],
            "epochs": 3, "device": "cpu",
        }, sync=True)
    finally:
        manager._executor.shutdown(wait=True)

    run = db.get_run(job["run_id"])
    assert job["status"] == "cancelled"
    assert run["status"] == "cancelled"
    assert job["progress_ratio"] < 1.0
    assert "Huấn luyện thành công" not in run["logs_text"]
    assert run["artifacts"]
    assert all(not artifact["complete"] for artifact in run["artifacts"])
    output = tmp_path / "web_runs" / "cnn" / job["run_id"]
    assert len(list(output.rglob("best.pt"))) == 1
    assert not list(output.rglob("metrics_test.json"))


def test_dynamic_job_cancelled_between_batches_skips_remaining_branches(tmp_path, monkeypatch):
    import Cnn.dynamic_training as dynamic
    from Web.backend.repositories import db
    from Web.backend.workers.job_manager import JobManager

    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "dynamic_runtime"))
    db.init_db()
    manager = JobManager()
    original = dynamic.generate_batch
    generated = []

    def cancel_after_generating_first_batch(*args, **kwargs):
        result = original(*args, **kwargs)
        generated.append(len(result["labels"]))
        manager.request_cancel(db.list_jobs()[0]["job_id"])
        return result

    monkeypatch.setattr(dynamic, "generate_batch", cancel_after_generating_first_batch)
    try:
        job = manager.submit_job("cnn_train", {
            "training_mode": "dynamic", "branch": "ALL", "epochs": 2, "device": "cpu",
            "val_samples": 288, "test_samples": 288,
            "dynamic_config": {"samples_per_epoch": 6, "batch_size": 3, "payload_symbols_choices": [1]},
        }, sync=True)
    finally:
        manager._executor.shutdown(wait=True)

    run = db.get_run(job["run_id"])
    assert job["status"] == run["status"] == "cancelled"
    assert generated == [3]
    assert (job["progress_ratio"] or 0) < 1.0
    output = tmp_path / "dynamic_runtime" / "cnn" / job["run_id"]
    assert (output / "dynamic_stream_manifest.json").is_file()
    assert not list(output.rglob("metrics_test.json"))
    assert not (output / "branch_B").exists()
    assert all(not artifact["complete"] for artifact in run["artifacts"])


@pytest.mark.parametrize("branch_results,expected_status", [
    ([{"branch": "A"}], "succeeded"),
    ([{"branch": "A", "status": "success"}], "succeeded"),
    ([{"branch": "A", "status": "success"}, {"branch": "B", "status": "cancelled"}], "cancelled"),
])
def test_filesystem_run_discovery_preserves_cancellation_status(
    tmp_path, monkeypatch, branch_results, expected_status,
):
    from Web.backend.services import cnn_service

    monkeypatch.setattr(cnn_service, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cnn_service, "get_cnn_runs_dir", lambda: tmp_path / "outputs" / "cnn")
    monkeypatch.setattr(cnn_service, "list_runs", lambda **kwargs: {"items": []})
    output = tmp_path / "outputs" / "cnn" / "test_run"
    output.mkdir(parents=True)
    (output / "training_summary.json").write_text(json.dumps(branch_results), encoding="utf-8")
    runs = cnn_service.discover_cnn_runs()
    assert len(runs) == 1
    assert runs[0]["status"] == expected_status
