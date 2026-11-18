"""Regression checks for bounded frame caching and reuse of a CNN training bundle."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pytest

from ofdm.config import OFDMConfig
from ofdm.dataset import generate_dataset
from Web.backend.services import dataset_service


@pytest.fixture
def frame_dataset(tmp_path, monkeypatch):
    generate_dataset(
        OFDMConfig(channel_types=["awgn"]), num_frames_per_condition=6,
        snr_list=[10.0], output_dir=tmp_path, dataset_name="bundle",
    )
    npz_path = tmp_path / "bundle.npz"
    meta_path = tmp_path / "bundle_meta.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["frame_records"][0]["notes"] = {"values": [1]}
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(dataset_service, "_FRAME_DATASET_CACHE", dataset_service._FrameDatasetCache())
    monkeypatch.setattr(dataset_service, "get_dataset_record", lambda dataset_id: {
        "name": "test bundle", "npz_path": str(npz_path),
    })
    original_load = dataset_service.load_dataset
    calls = []

    def counted_load(path, validate=True):
        assert validate is True
        calls.append(Path(path))
        return original_load(path, validate=validate)

    monkeypatch.setattr(dataset_service, "load_dataset", counted_load)
    return npz_path, meta_path, calls


def test_frame_inspection_loads_once_and_returns_independent_responses(frame_dataset):
    _, _, calls = frame_dataset
    first = dataset_service.get_dataset_frame_view("test", 1)
    original_sample = first["branches"]["A"]["normalized"]["i"][0]
    first["frame_record"]["notes"]["values"][0] = 999
    first["branches"]["A"]["normalized"]["i"][0] = 999

    other_frame = dataset_service.get_dataset_frame_view("test", 2)
    again = dataset_service.get_dataset_frame_view("test", 1)
    assert len(calls) == 1
    assert other_frame["frame_id"] == 2
    assert again["frame_record"]["notes"]["values"] == [1]
    assert again["branches"]["A"]["normalized"]["i"][0] == original_sample


@pytest.mark.parametrize("changed_file", ["npz", "metadata"])
def test_frame_cache_invalidates_for_changes_to_either_bundle_file(frame_dataset, changed_file):
    npz_path, meta_path, calls = frame_dataset
    first = dataset_service.get_dataset_frame_view("test", 1)
    if changed_file == "npz":
        with np.load(npz_path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        data["A"][0, 0, 0] += 0.25
        np.savez_compressed(npz_path, **data)
        changed_path = npz_path
    else:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata["frame_records"][0]["notes"]["values"] = [42]
        meta_path.write_text(json.dumps(metadata), encoding="utf-8")
        changed_path = meta_path
    stat = changed_path.stat()
    os.utime(changed_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    updated = dataset_service.get_dataset_frame_view("test", 1)
    assert len(calls) == 2
    if changed_file == "npz":
        assert updated["branches"]["A"]["normalized"]["i"][0] == pytest.approx(
            first["branches"]["A"]["normalized"]["i"][0] + 0.25,
        )
    else:
        assert updated["frame_record"]["notes"]["values"] == [42]


def test_frame_cache_does_not_serve_deleted_metadata(frame_dataset):
    _, meta_path, _ = frame_dataset
    dataset_service.get_dataset_frame_view("test", 1)
    meta_path.unlink()
    with pytest.raises(FileNotFoundError):
        dataset_service.get_dataset_frame_view("test", 1)


def test_frame_cache_revalidates_changed_arrays(frame_dataset):
    npz_path, _, calls = frame_dataset
    dataset_service.get_dataset_frame_view("test", 1)
    with np.load(npz_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    data["A"][0, 0, 0] = np.nan
    np.savez_compressed(npz_path, **data)
    with pytest.raises(ValueError):
        dataset_service.get_dataset_frame_view("test", 1)
    assert len(calls) == 2


def test_frame_cache_does_not_retain_oversized_bundles(frame_dataset, monkeypatch):
    _, _, calls = frame_dataset
    monkeypatch.setattr(dataset_service, "_FRAME_DATASET_CACHE", dataset_service._FrameDatasetCache(max_bytes=1))
    dataset_service.get_dataset_frame_view("test", 1)
    dataset_service.get_dataset_frame_view("test", 2)
    assert len(calls) == 2


def test_frame_cache_evicts_old_bundles_at_entry_limit(frame_dataset, tmp_path, monkeypatch):
    npz_path, meta_path, calls = frame_dataset
    other_npz = tmp_path / "other.npz"
    shutil.copyfile(npz_path, other_npz)
    shutil.copyfile(meta_path, tmp_path / "other_meta.json")
    monkeypatch.setattr(dataset_service, "_FRAME_DATASET_CACHE", dataset_service._FrameDatasetCache(max_entries=1))
    monkeypatch.setattr(dataset_service, "get_dataset_record", lambda dataset_id: {
        "name": dataset_id, "npz_path": str(other_npz if dataset_id == "other" else npz_path),
    })
    dataset_service.get_dataset_frame_view("test", 1)
    dataset_service.get_dataset_frame_view("other", 1)
    dataset_service.get_dataset_frame_view("test", 1)
    assert len(calls) == 3


def test_concurrent_frame_inspection_only_loads_one_bundle(frame_dataset, monkeypatch):
    _, _, calls = frame_dataset
    counted_load = dataset_service.load_dataset

    def slow_load(*args, **kwargs):
        time.sleep(0.02)
        return counted_load(*args, **kwargs)

    monkeypatch.setattr(dataset_service, "load_dataset", slow_load)
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda frame_id: dataset_service.get_dataset_frame_view("test", frame_id), range(1, 9)))
    assert len(calls) == 1
    assert [view["frame_id"] for view in responses] == list(range(1, 9))


def test_web_training_reuses_one_validated_bundle_across_branches(frame_dataset, tmp_path, monkeypatch):
    import Cnn.data as cnn_data
    from Web.backend.adapters import cnn_adapter
    from Web.backend.adapters.cnn_contract import DatasetManifest, TrainConfig

    npz_path, _, _ = frame_dataset
    original_load = cnn_adapter.load_cnn_bundle
    original_datasets = cnn_adapter.get_cnn_datasets
    bundles = []
    branch_bundles = []

    def initial_load(*args, **kwargs):
        bundle = original_load(*args, **kwargs)
        bundles.append(bundle)
        return bundle

    def no_reload(*args, **kwargs):
        pytest.fail("A branch must reuse the initial validated dataset bundle")

    def branch_datasets(*args, **kwargs):
        branch_bundles.append(kwargs.get("bundle"))
        return original_datasets(*args, **kwargs)

    monkeypatch.setattr(cnn_adapter, "load_cnn_bundle", initial_load)
    monkeypatch.setattr(cnn_data, "load_cnn_bundle", no_reload)
    monkeypatch.setattr(cnn_adapter, "get_cnn_datasets", branch_datasets)
    monkeypatch.setattr(cnn_adapter, "train_single_branch", lambda **kwargs: {
        "branch": kwargs["branch"], "status": "success",
    })
    monkeypatch.setattr(cnn_adapter, "evaluate_run_directory", lambda **kwargs: {})
    manifest = DatasetManifest("test", "", "1.0.0", ["QPSK", "16QAM", "64QAM"],
                               {"QPSK": 0, "16QAM": 1, "64QAM": 2})
    result = cnn_adapter.PyTorchTrainerAdapter().train(
        manifest, TrainConfig(branch="ALL", epochs=1, device="cpu"),
        output_dir=tmp_path / "training", data_path=npz_path,
    )
    assert result["status"] == "succeeded"
    assert len(result["branch_results"]) == 3
    assert len(bundles) == 1
    assert len(branch_bundles) == 3
    assert all(bundle is bundles[0] for bundle in branch_bundles)
