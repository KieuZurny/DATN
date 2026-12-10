"""Ensure bundle reuse avoids repeated reads without changing experiment contracts."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

from ofdm.config import OFDMConfig
from ofdm.dataset import generate_dataset
from Cnn.config import TrainConfig
from Cnn.model import CNN1D
import Cnn.data as cnn_data
import Cnn.evaluate as evaluation
import Cnn.train as training


@pytest.fixture
def bundle_case(tmp_path):
    config = OFDMConfig(channel_types=["awgn", "rayleigh"], demo_snr_db=[0.12345, 10.0])
    data, metadata = generate_dataset(
        config, num_frames_per_condition=6, output_dir=tmp_path, dataset_name="bundle",
    )
    return tmp_path / "bundle.npz", data, metadata


@pytest.fixture
def disk_reads(monkeypatch):
    original = cnn_data.load_dataset
    calls = []

    def counted_load(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(cnn_data, "load_dataset", counted_load)
    return calls


@pytest.fixture
def no_plots(monkeypatch):
    for name in (
        "plot_confusion_matrix", "plot_loss_accuracy_curves", "plot_accuracy_vs_snr_comparison",
    ):
        monkeypatch.setattr(evaluation, name, lambda *args, **kwargs: None)


def assert_dataset_matches(dataset, raw, metadata, branch, split_id):
    mask = raw["splits"] == split_id
    assert dataset.branch == branch
    assert dataset.class_names == metadata["modulations"]
    np.testing.assert_array_equal(dataset.tensors.numpy(), raw[branch][mask])
    np.testing.assert_array_equal(dataset.labels.numpy(), raw["labels"][mask])
    np.testing.assert_array_equal(dataset.frame_ids, raw["frame_ids"][mask])
    np.testing.assert_array_equal(dataset.snrs, raw["snrs"][mask])
    expected_channels = [
        rec["channel_type"] for rec, selected in zip(metadata["frame_records"], mask) if selected
    ]
    assert dataset.channel_types == expected_channels


def test_dataset_helpers_reuse_one_bundle_for_all_branches_and_splits(bundle_case, disk_reads):
    path, raw, metadata = bundle_case
    original_arrays = {key: value.copy() for key, value in raw.items()}
    bundle = cnn_data.load_cnn_bundle(path)
    for branch in ("A", "B", "C"):
        *datasets, classes = cnn_data.get_cnn_datasets(path, branch, bundle=bundle)
        assert classes == metadata["modulations"]
        for split_id, split_name in enumerate(("train", "val", "test")):
            assert_dataset_matches(datasets[split_id], raw, metadata, branch, split_id)
            single, single_classes = cnn_data.get_single_split_dataset(
                path, branch, split_name, bundle=bundle,
            )
            assert single_classes == classes
            assert_dataset_matches(single, raw, metadata, branch, split_id)
    assert len(disk_reads) == 1
    assert disk_reads[0][1]["validate"] is True
    for key, values in original_arrays.items():
        np.testing.assert_array_equal(raw[key], values)


def test_reused_bundle_keeps_dataset_value_validation(bundle_case):
    path, _, _ = bundle_case
    data, metadata, channels = cnn_data.load_cnn_bundle(path)
    fractional_labels = {**data, "labels": data["labels"].astype(float) + 0.5}
    bundle = (fractional_labels, metadata, channels)
    with pytest.raises(ValueError, match="1D integer"):
        cnn_data.get_cnn_datasets(path, "A", bundle=bundle)
    with pytest.raises(ValueError, match="1D integer"):
        cnn_data.get_single_split_dataset(path, "A", "test", bundle=bundle)


@pytest.mark.parametrize("cancelled", [False, True])
def test_train_pipeline_loads_once_across_branches_and_seeds(
    tmp_path, monkeypatch, bundle_case, disk_reads, cancelled,
):
    path, raw, metadata = bundle_case
    config = TrainConfig(
        branches=["A", "B", "C"], training_seeds=[2026, 2027], device="cpu",
        max_epochs=1, conv1_channels=2, conv2_channels=3, fc1_units=4,
    )
    runs, seen_bundles = [], []
    original_get = training.get_cnn_datasets
    callback = lambda event: True

    def tracked_datasets(*args, **kwargs):
        seen_bundles.append(kwargs.get("bundle"))
        return original_get(*args, **kwargs)

    def capture_training(**kwargs):
        branch, seed = kwargs["branch"], kwargs["seed"]
        assert kwargs["progress_callback"] is callback
        assert_dataset_matches(kwargs["train_ds"], raw, metadata, branch, 0)
        assert_dataset_matches(kwargs["val_ds"], raw, metadata, branch, 1)
        runs.append((branch, seed, copy.deepcopy(kwargs["initial_state_dict"])))
        return {
            "branch": branch, "seed": seed, "status": "cancelled" if cancelled else "success",
            "best_epoch": 1, "best_val_loss": 1.0, "best_val_acc": 0.5,
            "total_epochs": 1, "training_time_sec": 0.0,
        }

    monkeypatch.setattr(training, "get_cnn_datasets", tracked_datasets)
    monkeypatch.setattr(training, "train_single_branch", capture_training)
    output = tmp_path / "isolated_training"
    result = training.train_pipeline(path, config, output, progress_callback=callback)
    assert len(disk_reads) == 1
    assert disk_reads[0][1]["validate"] is True
    assert seen_bundles[0] is not None
    assert all(bundle is seen_bundles[0] for bundle in seen_bundles)
    expected_runs = [("A", 2026)] if cancelled else [
        (branch, seed) for seed in config.training_seeds for branch in config.branches
    ]
    assert [(branch, seed) for branch, seed, _ in runs] == expected_runs
    assert result["status"] == ("cancelled" if cancelled else "success")
    if not cancelled:
        for seed in config.training_seeds:
            states = [state for _, current_seed, state in runs if current_seed == seed]
            for state in states[1:]:
                for key in states[0]:
                    torch.testing.assert_close(state[key], states[0][key], rtol=0, atol=0)
        assert not torch.equal(runs[0][2]["conv1.weight"], runs[3][2]["conv1.weight"])
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["npz_sha256"] == cnn_data.compute_file_sha256(path)
    for split_id, name in enumerate(("train", "val", "test")):
        assert manifest["split_frame_ids"][name] == raw["frame_ids"][raw["splits"] == split_id].tolist()


def checkpoint_payload(path, metadata):
    model = CNN1D(architecture="multiscale_rescnn1d", num_classes=3, conv1_channels=2, conv2_channels=3, fc1_units=4)
    return {
        "state_dict": model.state_dict(),
        "model_config": {"num_classes": 3, "conv1_channels": 2, "conv2_channels": 3, "fc1_units": 4},
        "class_mapping": metadata["modulations"], "branch": "A", "training_seed": 2026,
        "L": 128,
        "norm_info": {"type": "window_rms_unit_energy", "epsilon": 1e-12},
        "dataset_fingerprint": {
            "npz_sha256": cnn_data.compute_file_sha256(path),
            "json_sha256": cnn_data.compute_file_sha256(path.with_name(f"{path.stem}_meta.json")),
        },
    }


def write_checkpoint(directory, payload):
    directory.mkdir(parents=True)
    path = directory / "best.pt"
    torch.save(payload, path)
    return path


def test_single_checkpoint_loads_dataset_once(tmp_path, bundle_case, disk_reads, no_plots):
    path, raw, metadata = bundle_case
    checkpoint = write_checkpoint(tmp_path / "single", checkpoint_payload(path, metadata))
    result = evaluation.evaluate_single_checkpoint(checkpoint, path, device="cpu")
    assert len(disk_reads) == 1
    assert result["status"] == "success"
    assert result["frame_ids"] == raw["frame_ids"][raw["splits"] == 2].tolist()
    assert result["targets"] == raw["labels"][raw["splits"] == 2].tolist()


@pytest.mark.parametrize("contract", ["fingerprint", "classes", "normalization"])
def test_supplied_bundle_keeps_checkpoint_contracts(
    tmp_path, bundle_case, disk_reads, no_plots, contract,
):
    path, _, metadata = bundle_case
    bundle = cnn_data.load_cnn_bundle(path)
    payload = checkpoint_payload(path, metadata)
    if contract == "fingerprint":
        payload["dataset_fingerprint"]["npz_sha256"] = "0" * 64
        error = "fingerprint mismatch"
    elif contract == "classes":
        payload["class_mapping"] = list(reversed(payload["class_mapping"]))
        error = "Class mapping mismatch"
    else:
        payload["norm_info"]["epsilon"] = 1e-8
        error = "Normalization epsilon"
    checkpoint = write_checkpoint(tmp_path / "invalid", payload)
    with pytest.raises(ValueError, match=error):
        evaluation.evaluate_single_checkpoint(checkpoint, path, device="cpu", bundle=bundle)
    assert len(disk_reads) == 1


def test_run_directory_reuses_one_bundle_and_checks_every_checkpoint_sha(
    tmp_path, monkeypatch, bundle_case, disk_reads, no_plots,
):
    path, raw, metadata = bundle_case
    payload = checkpoint_payload(path, metadata)
    run_dir = tmp_path / "isolated_runs"
    for seed in (2026, 2027):
        for branch in ("A", "B", "C"):
            write_checkpoint(run_dir / f"{branch}_seed{seed}", {
                **payload, "branch": branch, "training_seed": seed,
            })
    supplied_bundles, hash_reads = [], []
    original_evaluate = evaluation.evaluate_single_checkpoint
    original_hash = evaluation.compute_file_sha256

    def tracked_evaluate(*args, **kwargs):
        supplied_bundles.append(kwargs.get("bundle"))
        return original_evaluate(*args, **kwargs)

    def tracked_hash(file_path):
        hash_reads.append(file_path)
        return original_hash(file_path)

    monkeypatch.setattr(evaluation, "evaluate_single_checkpoint", tracked_evaluate)
    monkeypatch.setattr(evaluation, "compute_file_sha256", tracked_hash)
    result = evaluation.evaluate_run_directory(run_dir, path, device="cpu")
    assert len(disk_reads) == 1
    assert len(hash_reads) == 12  # Both NPZ and metadata hashes for all six checkpoints.
    assert len(supplied_bundles) == 6
    assert supplied_bundles[0] is not None
    assert all(bundle is supplied_bundles[0] for bundle in supplied_bundles)
    assert result["status"] == "success"
    assert len(result["results"]) == 6
    for metrics in result["results"].values():
        assert metrics["frame_ids"] == raw["frame_ids"][raw["splits"] == 2].tolist()
        assert metrics["targets"] == raw["labels"][raw["splits"] == 2].tolist()
        assert metrics["dataset_fingerprint"] == payload["dataset_fingerprint"]
    assert all(summary["overall_accuracy"]["seed_count"] == 2 for summary in result["aggregated"].values())
