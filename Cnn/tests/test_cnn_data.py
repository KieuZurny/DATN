"""Regression tests for the CNN dataset contract, built from local temporary fixtures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ofdm.config import OFDMConfig
from ofdm.dataset import generate_dataset
from Cnn.data import OFDMDataset, get_cnn_datasets, inspect_dataset, load_cnn_bundle

CLASSES = ["QPSK", "16QAM", "64QAM"]


@pytest.fixture
def bundle_path(tmp_path: Path) -> Path:
    config = OFDMConfig(channel_types=["awgn"], demo_snr_db=[0.12345, 10.0])
    generate_dataset(
        config, num_frames_per_condition=6, snr_list=config.demo_snr_db,
        output_dir=tmp_path, dataset_name="bundle",
    )
    return tmp_path / "bundle.npz"


def make_dataset(labels=None, class_names=None) -> OFDMDataset:
    if labels is None:
        labels = np.array([0, 1], dtype=np.int64)
    return OFDMDataset(
        np.ones((2, 2, 128), dtype=np.float32), labels,
        np.array([1, 2]), np.array([0.12345, 10.0]), ["awgn", "rayleigh"],
        "A", CLASSES if class_names is None else class_names,
    )


def test_ofdm_dataset_integrity():
    dataset = make_dataset()
    assert len(dataset) == 2
    assert dataset[0]["x"].shape == (2, 128)
    assert dataset[0]["y"].item() == 0
    assert dataset[0]["frame_id"] == 1
    assert dataset.L == 128
    with pytest.raises(ValueError, match="Labels out of range"):
        make_dataset(np.array([0, 5]))


@pytest.mark.parametrize("labels", [
    np.array([0.9, 1.9]), np.array([[0], [1]]), np.array([False, True]),
    torch.tensor([0.9, 1.9]), torch.tensor([[0], [1]]), torch.tensor([False, True]),
])
def test_fractional_boolean_or_2d_labels_are_rejected(labels):
    with pytest.raises(ValueError, match="1D integer"):
        make_dataset(labels)


@pytest.mark.parametrize("class_names", [[], ["QPSK", "QPSK"], ["QPSK", ""], ["QPSK", "  "]])
def test_invalid_class_mapping_is_rejected(class_names):
    with pytest.raises(ValueError, match="class_names"):
        make_dataset(class_names=class_names)


def test_non_finite_iq_rejected():
    tensors = np.ones((2, 2, 128), dtype=np.float32)
    tensors[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        OFDMDataset(tensors, np.array([0, 1]), [1, 2], [0, 0], ["awgn"] * 2, "A", CLASSES)


@pytest.mark.parametrize("tensors", [
    np.ones((2, 2, 128), dtype=np.complex64), torch.ones(2, 2, 128, dtype=torch.complex64),
])
def test_complex_iq_tensor_is_not_silently_cast(tensors):
    with pytest.raises(ValueError, match="must be real"):
        OFDMDataset(tensors, np.array([0, 1]), [1, 2], [0, 0], ["awgn"] * 2, "A", CLASSES)


def test_aligned_branches_from_file(bundle_path):
    splits = [get_cnn_datasets(bundle_path, branch) for branch in ("A", "B", "C")]
    for split_index in range(3):
        reference = splits[0][split_index]
        assert len(reference) > 0
        for branch in splits[1:]:
            np.testing.assert_array_equal(reference.frame_ids, branch[split_index].frame_ids)
            torch.testing.assert_close(reference.labels, branch[split_index].labels)
    train, val, test, names = splits[0]
    assert names == CLASSES
    assert set(train.frame_ids).isdisjoint(val.frame_ids)
    assert set(train.frame_ids).isdisjoint(test.frame_ids)
    assert set(val.frame_ids).isdisjoint(test.frame_ids)


def rewrite_metadata(path: Path, change):
    meta_path = path.with_name(f"{path.stem}_meta.json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    change(metadata)
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")


@pytest.mark.parametrize("field,value,error", [
    ("mod_type", "wrong-name", "Class mapping mismatch"),
    ("snr_nominal_db", 123.0, "SNR metadata mismatch"),
])
def test_metadata_class_and_snr_mismatch(bundle_path, field, value, error):
    rewrite_metadata(bundle_path, lambda metadata: metadata["frame_records"][0].__setitem__(field, value))
    with pytest.raises(ValueError, match=error):
        load_cnn_bundle(bundle_path)


def test_realization_group_cannot_cross_splits(bundle_path):
    def change(metadata):
        records = metadata["frame_records"]
        train = next(record for record in records if record["split"] == 0)
        test = next(record for record in records if record["split"] == 2)
        train["realization_id"] = test["realization_id"] = "shared-channel-source"
    rewrite_metadata(bundle_path, change)
    with pytest.raises(ValueError, match="Group split leakage"):
        load_cnn_bundle(bundle_path)


def test_inspection_counts_fractional_snr_exactly_once(bundle_path):
    summary = inspect_dataset(bundle_path)
    assert sum(row["count"] for row in summary["breakdown"]) == summary["total_samples"]
    assert len(summary["unique_snrs"]) == 2
    assert summary["split_counts"]["test"] > 0


def test_inspect_dataset_flags_empty_test_split(tmp_path):
    config = OFDMConfig(
        channel_types=["awgn"], demo_snr_db=[10.0],
        split_ratios={"train": 0.8, "val": 0.2, "test": 0.0},
    )
    generate_dataset(config, num_frames_per_condition=6, output_dir=tmp_path, dataset_name="no_test")
    path = tmp_path / "no_test.npz"
    summary = inspect_dataset(path)
    assert summary["split_counts"]["test"] == 0
    assert summary["split_counts"]["train"] > 0
    assert summary["split_counts"]["val"] > 0
    _, _, test, _ = get_cnn_datasets(path, "A")
    assert len(test) == 0
    assert test.L == 128
