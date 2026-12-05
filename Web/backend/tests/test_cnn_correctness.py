"""Regression tests for honest CNN predictions, BER, seed and device reporting."""
from pathlib import Path

import numpy as np
import pytest
import torch

from ofdm.config import OFDMConfig
from ofdm.dataset import generate_dataset, simulate_single_frame
from Web.backend.services import cnn_service as service

CLASSES = ["QPSK", "16QAM", "64QAM"]


class FixedModel(torch.nn.Module):
    def __init__(self, prediction):
        super().__init__()
        self.prediction = prediction

    def forward(self, values):
        logits = torch.zeros((len(values), 3))
        logits[:, CLASSES.index(self.prediction)] = 10.0
        return logits


@pytest.fixture
def mock_models(monkeypatch, tmp_path):
    def setup(prediction="QPSK", missing=()):
        def find(branch, run_id=None, training_seed=None):
            if branch in missing:
                raise FileNotFoundError("Checkpoint absent")
            return tmp_path / f"branch_{branch}" / "seed_2026" / "best.pt", CLASSES
        monkeypatch.setattr(service, "find_best_checkpoint_for_branch", find)
        monkeypatch.setattr(service, "load_model_checkpoint", lambda *args, **kwargs: (FixedModel(prediction), {"class_mapping": CLASSES}))
    return setup


def simulation_request(**updates):
    return {"source_mode": "simulate", "mod_type": "QPSK", "channel_type": "awgn", "snr_db": 100, "seed": 2026, "branch": "C", **updates}


def test_missing_selected_checkpoint_cannot_report_ground_truth_as_prediction(mock_models):
    mock_models(missing=("A", "B", "C"))
    with pytest.raises(ValueError, match="Checkpoint absent"):
        service.run_receiver_comparison(simulation_request())


def test_partial_missing_models_keep_selected_prediction_and_report_other_errors(mock_models):
    mock_models(missing=("A", "B"))
    result = service.run_receiver_comparison(simulation_request())
    assert result["cnn_receiver"]["predicted_modulation"] == "QPSK"
    assert result["cnn_receiver"]["training_seed"] == 2026
    assert "error" in result["cnn_receiver"]["branch_predictions"]["A"]


def test_simulation_demaps_raw_not_normalized_branch_c(mock_models, monkeypatch):
    mock_models()
    streams = np.random.SeedSequence(2026).spawn(4)
    result = simulate_single_frame("QPSK", "awgn", 100.0, 1, OFDMConfig(),
        np.random.default_rng(streams[0]), np.random.default_rng(streams[1]),
        np.random.default_rng(streams[2]), collect_diagnostics=True)
    result["C"] = np.zeros_like(result["C"])
    monkeypatch.setattr(service, "simulate_single_frame", lambda **kwargs: result)
    comparison = service.run_receiver_comparison(simulation_request())
    assert comparison["traditional_receiver"]["ber"] == 0
    assert comparison["cnn_receiver"]["ber_after_cnn"] == 0


def test_wrong_modulation_does_not_fabricate_point_five_ber(mock_models):
    mock_models(prediction="16QAM")
    result = service.run_receiver_comparison(simulation_request(assumed_mod="16QAM"))
    assert result["cnn_receiver"]["is_correct"] is False
    assert result["cnn_receiver"]["ber_after_cnn"] is None
    assert result["traditional_receiver"]["ber"] is None


@pytest.fixture
def dataset_request(tmp_path, monkeypatch):
    arrays, metadata = generate_dataset(OFDMConfig(), num_frames_per_condition=12,
        snr_list=[10.0], output_dir=tmp_path, dataset_name="fixture")
    monkeypatch.setattr(service, "get_dataset_record", lambda _: {"npz_path": str(tmp_path / "fixture.npz")})
    def forbidden(**kwargs):
        raise AssertionError("Dataset input must not be re-simulated")
    monkeypatch.setattr(service, "simulate_single_frame", forbidden)
    return {"source_mode": "dataset", "dataset_id": "fixture", "frame_id": 2, "branch": "C"}, metadata


def test_dataset_uses_saved_frame_metadata_without_replaying_rng(dataset_request, mock_models):
    request, metadata = dataset_request
    mock_models()
    result = service.run_receiver_comparison(request)
    frame = metadata["frame_records"][1]
    assert result["frame_info"]["frame_id"] == 2
    assert result["frame_info"]["snr_db"] == 10.0
    assert result["traditional_receiver"]["ber"] == pytest.approx(frame["ber_C"], abs=1e-6)
    assert result["traditional_receiver"]["evm_c_pct"] == pytest.approx(frame["evm_C"] * 100, abs=1e-6)
    assert result["cnn_receiver"]["ber_after_cnn"] is None


@pytest.mark.parametrize("bad_id", [0, 999999])
def test_dataset_does_not_substitute_another_frame_for_invalid_id(dataset_request, mock_models, bad_id):
    request, _ = dataset_request
    mock_models()
    with pytest.raises(ValueError, match=str(bad_id)):
        service.run_receiver_comparison({**request, "frame_id": bad_id})


def test_seed_selection_is_explicit_and_detail_is_consistent(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    for seed in (9, 2):
        child = folder / "branch_C" / f"seed_{seed}"
        child.mkdir(parents=True)
        (child / "history.json").write_text(f'[{{"epoch":{seed}}}]', encoding="utf-8")
    monkeypatch.setattr(service, "find_cnn_run_dir", lambda _: folder)
    default = service.get_cnn_run_detail("run")
    assert default["available_seeds"] == [2, 9]
    assert default["training_seed"] == 2
    selected = service.get_cnn_run_detail("run", 9)
    assert selected["branch_details"]["C"]["history"][0]["epoch"] == 9
    with pytest.raises(ValueError):
        service.get_cnn_run_detail("run", 10)
    for seed in (2, 9):
        (folder / "branch_C" / f"seed_{seed}" / "best.pt").touch()
    with pytest.raises(ValueError):
        service.find_best_checkpoint_for_branch("C", "run")
    assert service.find_best_checkpoint_for_branch("C", "run", 9)[0].parent.name == "seed_9"


@pytest.mark.parametrize("options", [{"optimizer": "sgd"}, {"optimizer": "adamw"}, {"checkpoint_metric": "val_macro_f1"}, {"checkpoint_metric": "val_accuracy"}, {"branch": "ABC_fusion"}])
def test_web_rejects_unsupported_training_options(options, monkeypatch):
    from Web.backend.adapters.cnn_contract import TrainConfig
    from Web.backend.adapters.cnn_adapter import PyTorchTrainerAdapter
    config = TrainConfig(**options)
    assert config.validate()
    monkeypatch.setattr(PyTorchTrainerAdapter, "is_available", lambda _: (True, "ready"))
    with pytest.raises(ValueError):
        PyTorchTrainerAdapter().train(None, config)
    assert TrainConfig().validate() == []


@pytest.mark.parametrize("available", [False, True])
def test_device_info_reports_real_cuda_availability(monkeypatch, available):
    from Web.backend.paths import _device_info
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Fixture GPU")
    _device_info.cache_clear()
    try:
        assert _device_info() == {"gpu_available": available, "device_name": "Fixture GPU" if available else "CPU"}
    finally:
        _device_info.cache_clear()


@pytest.mark.parametrize("option", [{"optimizer": "sgd"}, {"checkpoint_metric": "val_accuracy"}])
def test_training_job_does_not_ignore_unsupported_options(tmp_path, monkeypatch, option):
    from Web.backend.repositories import db
    from Web.backend.services.dataset_service import generate_and_register_dataset
    from Web.backend.workers.job_manager import JobManager
    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "runtime"))
    db.init_db()
    bundle = generate_and_register_dataset(OFDMConfig(), "fixture", 12, "demo", None, None, "fixture")
    manager = JobManager()
    try:
        job = manager.submit_job("cnn_train", {"dataset_id": bundle["dataset_id"], **option}, sync=True)
        assert job["status"] == "failed"
        assert next(iter(option)) in db.get_run(job["run_id"])["error_text"]
    finally:
        manager._executor.shutdown(wait=True)


def test_custom_norm_epsilon_and_m4_window_roundtrip_in_web(tmp_path, monkeypatch):
    from Web.backend.repositories import db
    from Web.backend.services.dataset_service import generate_and_register_dataset
    from Web.backend.workers.job_manager import JobManager

    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("OFDM_CNN_RUNS_DIR", str(tmp_path / "cnn_runs"))
    db.init_db()

    cfg_m4 = OFDMConfig(num_payload_symbols=4, payload_window_length=256, norm_epsilon=1e-10)
    bundle_m4 = generate_and_register_dataset(cfg_m4, "m4_eps_fixture", 10, "demo", None, None, "m4_eps")
    bundle_m2 = generate_and_register_dataset(OFDMConfig(), "m2_fixture", 10, "demo", None, None, "m2_std")

    manager = JobManager()
    try:
        train_job = manager.submit_job(
            "cnn_train",
            {"dataset_id": bundle_m4["dataset_id"], "branch": "C", "epochs": 1, "batch_size": 32},
            sync=True,
        )
        assert train_job["status"] == "succeeded", db.get_run(train_job["run_id"])["error_text"]
        train_run_id = train_job["run_id"]

        eval_job = manager.submit_job(
            "cnn_evaluate",
            {"target_run_id": train_run_id, "run_id": train_run_id, "dataset_id": None, "split": "test"},
            sync=True,
        )
        assert eval_job["status"] == "succeeded", db.get_run(eval_job["run_id"])["error_text"]
        detail = service.get_cnn_run_detail(train_run_id)
        assert detail["run_id"] == train_run_id
        assert "C" in detail["branch_details"]

        sim_res = service.run_receiver_comparison({
            "source_mode": "simulate",
            "mod_type": "16QAM",
            "channel_type": "rayleigh",
            "snr_db": 15.0,
            "seed": 4321,
            "run_id": train_run_id,
            "branch": "C",
        })
        assert sim_res["frame_info"]["window_length"] == 256
        assert sim_res["cnn_receiver"]["predicted_modulation"] in CLASSES

        with pytest.raises(ValueError, match="cửa sổ"):
            service.run_receiver_comparison({
                "source_mode": "dataset",
                "dataset_id": bundle_m2["dataset_id"],
                "frame_id": 1,
                "run_id": train_run_id,
                "branch": "C",
            })
    finally:
        manager._executor.shutdown(wait=True)

