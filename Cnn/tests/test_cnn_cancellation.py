"""Cancellation must preserve completed work and stop later branches and seeds."""
from __future__ import annotations

import json
from ofdm.project_paths import resolve_project_path, stored_project_path
from pathlib import Path

import numpy as np
import pytest
import torch

from Cnn.config import TrainConfig
from Cnn.data import OFDMDataset
from Cnn.model import CNN1D
import Cnn.train as training
from ofdm.config import OFDMConfig
from ofdm.dataset import generate_dataset


@pytest.mark.parametrize("losses,best_epoch", [
    ([1.0], 1),
    ([1.0, 0.5], 2),
    ([0.5, 1.0], 1),
    ([1.0, 0.99995], 2),
    ([1.0, 1.0, 1.0], 1),
])
def test_cancellation_preserves_true_best_completed_epoch(tmp_path, monkeypatch, losses, best_epoch):
    config = TrainConfig(max_epochs=4, patience=2, device="cpu",
                         conv1_channels=2, conv2_channels=3, fc1_units=4)
    names = ["QPSK", "16QAM", "64QAM"]
    tensors = np.ones((6, 2, 16), dtype=np.float32)
    labels = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    train_ds = OFDMDataset(tensors, labels, np.arange(6), np.zeros(6), ["awgn"] * 6, "A", names)
    val_ds = OFDMDataset(tensors, labels, np.arange(100, 106), np.zeros(6), ["awgn"] * 6, "A", names)
    initial = CNN1D(architecture="multiscale_rescnn1d", conv1_channels=2, conv2_channels=3, fc1_units=4).state_dict()
    completed_epochs = []
    remaining_losses = iter(losses)

    def controlled_train(model, *args):
        completed_epochs.append(len(completed_epochs) + 1)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(float(completed_epochs[-1]))
        return 1.0, 0.5

    monkeypatch.setattr(training, "train_one_epoch", controlled_train)
    monkeypatch.setattr(training, "evaluate_split", lambda *args: (next(remaining_losses), 0.5))
    result = training.train_single_branch(
        "A", 2026, config, train_ds, val_ds, names, initial, tmp_path, torch.device("cpu"), {},
        progress_callback=lambda info: info["epoch"] < len(losses),
    )

    assert completed_epochs == list(range(1, len(losses) + 1))
    assert result["total_epochs"] == len(losses)
    checkpoint_path = Path(result["checkpoint_path"])
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    assert checkpoint["best_epoch"] == best_epoch
    assert checkpoint["best_val_loss"] == min(losses)
    assert torch.all(checkpoint["state_dict"]["conv1.weight"] == float(best_epoch))
    assert result["status"] == "cancelled"
    history = json.loads(checkpoint_path.with_name("history.json").read_text(encoding="utf-8"))
    assert [record["val_loss"] for record in history] == losses
    metadata = json.loads(checkpoint_path.with_name("run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "cancelled"


@pytest.mark.parametrize("cancel_at", [
    ("A", 2026, 1),
    ("B", 2026, 2),
    ("A", 2027, 1),
    ("C", 2027, 2),
    None,
])
def test_pipeline_stops_all_remaining_work_on_cancellation(tmp_path, monkeypatch, cancel_at):
    generate_dataset(
        OFDMConfig(channel_types=["awgn"]), num_frames_per_condition=6,
        snr_list=[10.0], output_dir=tmp_path / "data", dataset_name="bundle",
    )
    config = TrainConfig(max_epochs=2, training_seeds=[2026, 2027], device="cpu",
                         conv1_channels=2, conv2_channels=3, fc1_units=4)
    monkeypatch.setattr(training, "train_one_epoch", lambda *args: (1.0, 0.5))
    monkeypatch.setattr(training, "evaluate_split", lambda *args: (1.0, 0.5))
    callbacks = []

    def callback(info):
        completed = (info["branch"], info["seed"], info["epoch"])
        callbacks.append(completed)
        return completed != cancel_at

    output = tmp_path / "run"
    result = training.train_pipeline(tmp_path / "data" / "bundle.npz", config, output, callback)
    expected_callbacks = [
        (branch, seed, epoch)
        for seed in config.training_seeds for branch in config.branches
        for epoch in range(1, config.max_epochs + 1)
    ]
    if cancel_at is not None:
        expected_callbacks = expected_callbacks[:expected_callbacks.index(cancel_at) + 1]
    assert callbacks == expected_callbacks
    assert result["status"] == ("cancelled" if cancel_at is not None else "success")
    expected_runs = list(dict.fromkeys((branch, seed) for branch, seed, _ in expected_callbacks))
    assert [(item["branch"], item["seed"]) for item in result["results"]] == expected_runs
    assert len(list(output.rglob("best.pt"))) == len(expected_runs)
    assert result["results"][-1]["status"] == result["status"]
    assert all(item["status"] == "success" for item in result["results"][:-1])
    summary = json.loads((output / "training_summary.json").read_text(encoding="utf-8"))
    assert summary == [{**item, "checkpoint_path": stored_project_path(item["checkpoint_path"])}
                       for item in result["results"]]
