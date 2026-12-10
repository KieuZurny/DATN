"""CNN evaluation regression tests use temporary data, never optional repository artifacts."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from ofdm.config import OFDMConfig
from ofdm.dataset import generate_dataset
from Cnn.data import OFDMDataset, compute_file_sha256
from Cnn.evaluate import (
    evaluate_dataset, evaluate_run_directory, evaluate_single_checkpoint,
    load_model_checkpoint,
)
from Cnn.model import CNN1D
import Cnn.evaluate as evaluation
import Cnn.plots as plots

CLASSES = ["QPSK", "16QAM", "64QAM"]


class FixedModel(torch.nn.Module):
    def forward(self, x):
        assert not self.training, "Evaluator must disable dropout/training behavior"
        logits = torch.zeros(len(x), 3, device=x.device)
        logits[torch.arange(len(x), device=x.device), x[:, 0, 0].long()] = 10.0
        return logits


def fixed_dataset(predictions, targets, snrs=None):
    tensors = np.zeros((len(targets), 2, 128), dtype=np.float32)
    tensors[:, 0, 0] = predictions
    return OFDMDataset(
        tensors, np.asarray(targets, dtype=np.int64),
        np.arange(1, len(targets) + 1),
        np.zeros(len(targets)) if snrs is None else np.asarray(snrs),
        ["awgn"] * len(targets), "A", CLASSES,
    )


@pytest.fixture
def bundle_path(tmp_path):
    generate_dataset(
        OFDMConfig(channel_types=["awgn"], demo_snr_db=[0.0, 10.0]),
        num_frames_per_condition=6, output_dir=tmp_path, dataset_name="bundle",
    )
    return tmp_path / "bundle.npz"


def checkpoint_payload(data_path):
    model = CNN1D(architecture="multiscale_rescnn1d", num_classes=3, conv1_channels=2, conv2_channels=3, fc1_units=4)
    return {
        "state_dict": model.state_dict(),
        "model_config": {
            "num_classes": 3, "conv1_channels": 2, "conv2_channels": 3, "fc1_units": 4,
        },
        "class_mapping": CLASSES, "branch": "A", "training_seed": 2026, "L": 128,
        "norm_info": {"type": "window_rms_unit_energy", "epsilon": 1e-12},
        "dataset_fingerprint": {
            "npz_sha256": compute_file_sha256(data_path),
            "json_sha256": compute_file_sha256(data_path.with_name(f"{data_path.stem}_meta.json")),
        },
    }


def write_checkpoint(tmp_path, payload):
    path = tmp_path / "checkpoint" / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


@pytest.fixture
def no_plot_io(monkeypatch):
    monkeypatch.setattr(evaluation, "plot_confusion_matrix", lambda *args, **kwargs: None)
    monkeypatch.setattr(evaluation, "plot_loss_accuracy_curves", lambda *args, **kwargs: None)


def test_evaluate_metrics_known_inputs():
    dataset = fixed_dataset([0, 0, 1, 2, 2, 2], [0, 0, 1, 1, 2, 2], [0, 0, 10, 10, 20, 20])
    model = FixedModel()
    model.train()
    result = evaluate_dataset(model, dataset, torch.device("cpu"), CLASSES, majority_class_index=0)
    assert model.training  # Evaluation restores the caller's previous mode.
    assert np.isclose(result["overall_accuracy"], 5 / 6)
    assert result["confusion_matrix_raw"].sum() == 6
    assert result["confusion_matrix_raw"][1, 2] == 1
    assert result["per_snr"][0.0]["accuracy"] == 1.0
    assert result["per_snr"][10.0]["accuracy"] == 0.5
    assert result["per_snr"][20.0]["accuracy"] == 1.0
    assert np.isclose(result["majority_baseline"], 1 / 3)
    # Per-class metrics check: targets=[0,0,1,1,2,2], preds=[0,0,1,2,2,2]
    assert result["per_class"]["QPSK"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 2}
    assert np.isclose(result["per_class"]["16QAM"]["precision"], 1.0)
    assert np.isclose(result["per_class"]["16QAM"]["recall"], 0.5)
    assert np.isclose(result["per_class"]["16QAM"]["f1"], 2 / 3)
    assert np.isclose(result["per_class"]["64QAM"]["precision"], 2 / 3)
    assert np.isclose(result["per_class"]["64QAM"]["recall"], 1.0)
    assert np.isclose(result["per_class"]["64QAM"]["f1"], 0.8)


def test_fixed_class_macro_f1_and_missing_confusion_rows():
    dataset = fixed_dataset([0, 0], [0, 0])
    result = evaluate_dataset(FixedModel(), dataset, torch.device("cpu"), CLASSES)
    assert np.isclose(result["macro_f1"], 1 / 3)
    assert np.all(np.isnan(result["confusion_matrix_norm"][1:]))
    assert result["majority_baseline"] is None  # No training-majority class was supplied.


def test_majority_class_is_not_chosen_from_test_labels():
    dataset = fixed_dataset([1, 1, 1], [1, 1, 1])
    result = evaluate_dataset(FixedModel(), dataset, torch.device("cpu"), CLASSES, majority_class_index=0)
    assert result["majority_baseline"] == 0.0


def test_fractional_snr_groups_preserve_all_samples():
    dataset = fixed_dataset([0, 1, 2], [0, 1, 2], [0.12345, 0.12346, 10.0001])
    result = evaluate_dataset(FixedModel(), dataset, torch.device("cpu"), CLASSES)
    assert len(result["per_snr"]) == 3
    assert sum(group["count"] for group in result["per_snr"].values()) == 3
    assert all(group["accuracy"] == 1.0 for group in result["per_snr"].values())


def test_non_finite_logits_rejected():
    class BadModel(torch.nn.Module):
        def forward(self, x):
            return torch.full((len(x), 3), float("nan"))
    with pytest.raises(FloatingPointError, match="logits"):
        evaluate_dataset(BadModel(), fixed_dataset([0], [0]), torch.device("cpu"), CLASSES)


def test_checkpoint_save_and_load_exactness(tmp_path, bundle_path):
    payload = checkpoint_payload(bundle_path)
    # This legacy torch-owned str subclass has a narrow allowlist, not arbitrary pickle loading.
    payload["library_versions"] = {"torch": torch.__version__}
    path = write_checkpoint(tmp_path, payload)
    loaded, _ = load_model_checkpoint(path, torch.device("cpu"))
    reference = CNN1D(architecture="multiscale_rescnn1d", num_classes=3, conv1_channels=2, conv2_channels=3, fc1_units=4)
    reference.load_state_dict(payload["state_dict"])
    reference.eval()
    x = torch.randn(2, 2, 128)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), reference(x))


def test_evaluate_class_mapping_mismatch(tmp_path, bundle_path):
    payload = checkpoint_payload(bundle_path)
    payload["class_mapping"] = ["16QAM", "QPSK", "64QAM"]
    payload.pop("dataset_fingerprint")
    path = write_checkpoint(tmp_path, payload)
    with pytest.raises(ValueError, match="Class mapping mismatch"):
        evaluate_single_checkpoint(path, bundle_path)


@pytest.mark.parametrize("change,error", [
    (lambda p: p["dataset_fingerprint"].__setitem__("npz_sha256", "0" * 64), "fingerprint mismatch"),
    (lambda p: p["dataset_fingerprint"].__setitem__("json_sha256", "0" * 64), "fingerprint mismatch"),
    (lambda p: p.pop("dataset_fingerprint"), "provenance"),
    (lambda p: p.__setitem__("L", 256), "Window length mismatch"),
    (lambda p: p["norm_info"].__setitem__("epsilon", 1e-8), "Normalization epsilon"),
])
def test_checkpoint_dataset_contract_rejected(tmp_path, bundle_path, change, error):
    payload = checkpoint_payload(bundle_path)
    change(payload)
    path = write_checkpoint(tmp_path, payload)
    with pytest.raises(ValueError, match=error):
        evaluate_single_checkpoint(path, bundle_path)


def test_legacy_run_metadata_fingerprint_and_normalization(tmp_path, bundle_path, no_plot_io):
    payload = checkpoint_payload(bundle_path)
    fingerprint = payload.pop("dataset_fingerprint")
    payload["norm_info"] = {
        "type": "window_rms_unit_energy",
        "formula": "z / sqrt(mean(|z|^2) + 1e-12)",
    }
    path = write_checkpoint(tmp_path, payload)
    path.with_name("run_metadata.json").write_text(json.dumps({
        "dataset_npz_sha256": fingerprint["npz_sha256"],
        "dataset_json_sha256": fingerprint["json_sha256"],
    }), encoding="utf-8")
    result = evaluate_single_checkpoint(path, bundle_path)
    assert result["status"] == "success"
    assert result["num_classes"] == 3
    assert result["total_samples"] > 0
    assert path.with_name("metrics_test.json").is_file()
    assert path.with_name("predictions_test.csv").is_file()


def test_empty_test_is_reported_without_using_validation(tmp_path, no_plot_io):
    generate_dataset(
        OFDMConfig(channel_types=["awgn"], split_ratios={"train": 0.8, "val": 0.2, "test": 0.0}),
        num_frames_per_condition=6, snr_list=[10.0], output_dir=tmp_path, dataset_name="empty_test",
    )
    data_path = tmp_path / "empty_test.npz"
    path = write_checkpoint(tmp_path, checkpoint_payload(data_path))
    result = evaluate_single_checkpoint(path, data_path)
    assert result["status"] == "empty_split"
    assert result["total_samples"] == 0
    assert not path.with_name("predictions_test.csv").exists()


def test_seed_aggregation_uses_mean_std_and_dynamic_k(tmp_path, monkeypatch, bundle_path):
    for seed in (1, 2):
        path = tmp_path / f"A_seed{seed}" / "best.pt"
        path.parent.mkdir()
        path.write_bytes(b"fixture")
    def fake_evaluate(path, data_path, split="test", device="auto", *, bundle=None):
        seed = int(path.parent.name[-1])
        accuracy = 0.2 if seed == 1 else 0.8
        group = {"accuracy": accuracy, "count": 2}
        return {
            "status": "success", "branch": "A", "seed": seed, "split": split,
            "class_names": ["QPSK", "16QAM"], "num_classes": 2, "total_samples": 2,
            "model_config": {"num_classes": 2},
            "frame_ids": [1, 2], "targets": [0, 1],
            "overall_accuracy": accuracy, "macro_f1": accuracy,
            "per_snr": {0.0: group}, "per_channel": {"awgn": group},
            "per_snr_channel": {"awgn": {0.0: group}},
        }
    captures = []
    monkeypatch.setattr(evaluation, "evaluate_single_checkpoint", fake_evaluate)
    monkeypatch.setattr(evaluation, "plot_accuracy_vs_snr_comparison", lambda **kwargs: captures.append(kwargs))
    result = evaluate_run_directory(tmp_path, bundle_path)
    aggregate = result["aggregated"]["A"]
    assert np.isclose(aggregate["overall_accuracy"]["mean"], 0.5)
    assert np.isclose(aggregate["overall_accuracy"]["std"], 0.3)
    assert aggregate["overall_accuracy"]["seed_count"] == 2
    assert np.isclose(aggregate["per_snr"][0.0]["mean"], 0.5)
    assert all(capture["num_classes"] == 2 for capture in captures)
    assert np.isclose(captures[0]["branch_snr_data"]["A"][0.0], 0.5)
    assert np.isclose(captures[0]["branch_snr_std"]["A"][0.0], 0.3)


def test_plot_marks_absent_true_class_rows_na(tmp_path, monkeypatch):
    labels = []
    def capture_figure(*args, **kwargs):
        for axes in plots.plt.gcf().axes:
            labels.extend(text.get_text() for text in axes.texts)
    monkeypatch.setattr(plots.plt, "savefig", capture_figure)
    plots.plot_confusion_matrix(
        np.array([[2, 0, 0], [0, 0, 0], [0, 0, 0]]),
        np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 0]]),
        CLASSES, tmp_path / "cm.png",
    )
    assert labels.count("N/A") == 6


@pytest.mark.parametrize("scenario", ["different_seeds", "different_architecture"])
def test_comparison_rejects_unfair_runs(tmp_path, monkeypatch, scenario, bundle_path):
    for name in ("first", "second"):
        checkpoint = tmp_path / name / "best.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"fixture")
    def fake_evaluate(path, *args, **kwargs):
        second = path.parent.name == "second"
        group = {"accuracy": 0.5, "count": 2}
        return {
            "status": "success", "branch": "B" if second else "A",
            "seed": 2 if second and scenario == "different_seeds" else 1,
            "split": "test", "class_names": ["QPSK", "16QAM"], "num_classes": 2,
            "total_samples": 2, "frame_ids": [1, 2], "targets": [0, 1],
            "model_config": {"num_classes": 2, "conv1_channels": 4 if second and scenario == "different_architecture" else 2},
            "overall_accuracy": 0.5, "macro_f1": 0.5, "per_snr": {0.0: group},
            "per_channel": {"awgn": group}, "per_snr_channel": {"awgn": {0.0: group}},
        }
    monkeypatch.setattr(evaluation, "evaluate_single_checkpoint", fake_evaluate)
    with pytest.raises(ValueError, match="same training seeds|model architecture"):
        evaluate_run_directory(tmp_path, bundle_path)


def test_real_run_directory_exports_per_class_and_latency(tmp_path, bundle_path, no_plot_io, monkeypatch):
    monkeypatch.setattr(evaluation, "plot_accuracy_vs_snr_comparison", lambda **kwargs: None)
    for branch in ("A", "B", "C"):
        payload = checkpoint_payload(bundle_path)
        payload["branch"] = branch
        ckpt_path = tmp_path / "run" / f"branch_{branch}" / "seed_2026" / "best.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, ckpt_path)

    res = evaluate_run_directory(
        tmp_path / "run", bundle_path, split="test", device="cpu",
        measure_latency=True, latency_warmup=2, latency_runs=5,
    )
    assert res["status"] == "success"
    assert set(res["latency"].keys()) == {"A", "B", "C"}
    assert (tmp_path / "run" / "latency_benchmark_test.json").is_file()
    assert (tmp_path / "run" / "latency_comparison_test.csv").is_file()
    assert (tmp_path / "run" / "summary_per_class_test.csv").is_file()
    assert (tmp_path / "run" / "branch_C" / "seed_2026" / "per_class_metrics_test.csv").is_file()
    assert res["latency"]["C"]["branch_pipeline"]["mean_ms"] > 0.0
    assert res["latency"]["C"]["cnn_forward"]["mean_ms"] > 0.0
