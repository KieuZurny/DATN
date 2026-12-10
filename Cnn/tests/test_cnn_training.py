"""
Tests for Training Logic, Seed Control, Independent Weight Updates, and Early Stopping.

References:
- Cnn/cnn_build_prompt.md (Section 5, 8)
"""

from __future__ import annotations

import copy
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

from Cnn.config import TrainConfig
from Cnn.data import OFDMDataset
from Cnn.model import CNN1D
from Cnn.train import (
    evaluate_split,
    set_seed,
    train_single_branch,
)


def test_seed_initialization_equivalence():
    """Verify that models initialized under the same seed have identical initial weights."""
    seed = 2026

    # Model 1
    _ = set_seed(seed)
    m1 = CNN1D(architecture="multiscale_rescnn1d", num_classes=3)

    # Model 2
    _ = set_seed(seed)
    m2 = CNN1D(architecture="multiscale_rescnn1d", num_classes=3)

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.all(torch.eq(p1, p2)), "Initial weights differ under the same seed!"


def test_weighted_epoch_loss_aggregation():
    """Verify that epoch loss is weighted by actual sample counts, not unweighted average."""
    # Create two batches with different sizes: batch 1 has size 2, batch 2 has size 10
    # Batch 1 loss = 1.0, Batch 2 loss = 2.0
    # Weighted average = (1.0*2 + 2.0*10) / 12 = 22 / 12 = 1.8333
    # Unweighted average = (1.0 + 2.0) / 2 = 1.5000

    class MockModel(nn.Module):
        def forward(self, x):
            return x

    class MockCriterion(nn.Module):
        def forward(self, logits, y):
            # Return predetermined loss based on batch size
            return torch.tensor(1.0 if logits.shape[0] == 2 else 2.0)

    class MockLoader:
        def __iter__(self):
            yield {"x": torch.zeros(2, 3), "y": torch.zeros(2, dtype=torch.long)}
            yield {"x": torch.zeros(10, 3), "y": torch.zeros(10, dtype=torch.long)}

    model = MockModel()
    crit = MockCriterion()
    device = torch.device("cpu")

    loss, acc = evaluate_split(model, MockLoader(), crit, device)
    expected_weighted_loss = (1.0 * 2 + 2.0 * 10) / 12.0
    assert np.isclose(loss, expected_weighted_loss, atol=1e-5)


def test_independent_training_branches(tmp_path: Path):
    """Verify that branches trained independently from the same initial weights diverge."""
    # Synthetic small dataset
    torch.manual_seed(42)
    train_tensors_A = torch.randn(20, 2, 128)
    train_tensors_B = torch.randn(20, 2, 128) + 1.0  # distinct input distribution
    labels = torch.randint(0, 3, (20,))

    train_ds_A = OFDMDataset(train_tensors_A, labels, np.arange(20), np.zeros(20), ["awgn"] * 20, "A", ["C0", "C1", "C2"])
    train_ds_B = OFDMDataset(train_tensors_B, labels, np.arange(20), np.zeros(20), ["awgn"] * 20, "B", ["C0", "C1", "C2"])

    val_tensors = torch.randn(10, 2, 128)
    val_labels = torch.randint(0, 3, (10,))
    val_ds_A = OFDMDataset(val_tensors, val_labels, np.arange(100, 110), np.zeros(10), ["awgn"] * 10, "A", ["C0", "C1", "C2"])
    val_ds_B = OFDMDataset(val_tensors, val_labels, np.arange(100, 110), np.zeros(10), ["awgn"] * 10, "B", ["C0", "C1", "C2"])

    _ = set_seed(2026)
    init_model = CNN1D(architecture="multiscale_rescnn1d", num_classes=3)
    shared_initial_state = copy.deepcopy(init_model.state_dict())

    cfg = TrainConfig(
        max_epochs=2,
        batch_size=10,
        learning_rate=1e-2,
        branches=["A", "B"],
        training_seeds=[2026],
        device="cpu",
    )

    meta_info = {"npz_sha256": "fake", "json_sha256": "fake"}

    res_A = train_single_branch("A", 2026, cfg, train_ds_A, val_ds_A, ["C0", "C1", "C2"], shared_initial_state, tmp_path, torch.device("cpu"), meta_info)
    res_B = train_single_branch("B", 2026, cfg, train_ds_B, val_ds_B, ["C0", "C1", "C2"], shared_initial_state, tmp_path, torch.device("cpu"), meta_info)

    # Load weights
    ckpt_A = torch.load(res_A["checkpoint_path"], weights_only=False)
    ckpt_B = torch.load(res_B["checkpoint_path"], weights_only=False)

    w_A = ckpt_A["state_dict"]["conv1.weight"]
    w_B = ckpt_B["state_dict"]["conv1.weight"]

    # Ensure branches diverged
    assert not torch.allclose(w_A, w_B, atol=1e-4), "Branch A and Branch B weights did not diverge!"


@pytest.mark.parametrize("overrides", [
    {"branches": ["A", "A"]},
    {"training_seeds": [2026, 2026]},
    {"training_seeds": [-1]},
    {"training_seeds": [2**32]},
    {"learning_rate": True},
    {"weight_decay": False},
    {"min_delta": True},
    {"dropout_rate": False},
    {"conv1_kernel": 4},
    {"conv2_kernel": 2},
])
def test_training_config_rejects_unusable_or_duplicate_runs(overrides):
    with pytest.raises(ValueError):
        TrainConfig(**overrides)


def _small_training_case():
    cfg = TrainConfig(max_epochs=3, patience=2, min_delta=1e-4, device="cpu",
                      conv1_channels=4, conv2_channels=8, fc1_units=4)
    names = ["QPSK", "16QAM", "64QAM"]
    x = np.ones((6, 2, 16), dtype=np.float32)
    y = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    train_ds = OFDMDataset(x, y, np.arange(6), np.zeros(6), ["awgn"] * 6, "A", names)
    val_ds = OFDMDataset(x, y, np.arange(100, 106), np.zeros(6), ["awgn"] * 6, "A", names)
    model = CNN1D(architecture="multiscale_rescnn1d", conv1_channels=4, conv2_channels=8, fc1_units=4)
    return cfg, names, train_ds, val_ds, copy.deepcopy(model.state_dict())


def test_checkpoint_tracks_true_minimum_below_early_stopping_delta(tmp_path, monkeypatch):
    import Cnn.train as training
    cfg, names, train_ds, val_ds, initial = _small_training_case()
    original = copy.deepcopy(initial)
    losses = iter([1.0, 0.99995, 1.1])
    epochs = []

    def controlled_train(model, *args):
        epochs.append(len(epochs) + 1)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(float(epochs[-1]))
        return 1.0, 0.5

    monkeypatch.setattr(training, "train_one_epoch", controlled_train)
    monkeypatch.setattr(training, "evaluate_split", lambda *args: (next(losses), 0.5))
    result = training.train_single_branch(
        "A", 2026, cfg, train_ds, val_ds, names, initial, tmp_path, torch.device("cpu"),
        {"npz_sha256": "a" * 64, "json_sha256": "b" * 64, "norm_epsilon": 1e-8},
    )
    assert result["best_epoch"] == 2
    assert result["total_epochs"] == 3
    checkpoint = torch.load(result["checkpoint_path"], weights_only=True)
    assert checkpoint["best_val_loss"] == pytest.approx(0.99995)
    assert torch.all(checkpoint["state_dict"]["conv1.weight"] == 2.0)
    assert checkpoint["dataset_fingerprint"]["npz_sha256"] == "a" * 64
    assert checkpoint["norm_info"]["epsilon"] == 1e-8
    assert type(checkpoint["library_versions"]["torch"]) is str
    for key in initial:
        torch.testing.assert_close(initial[key], original[key])
    with pytest.raises(FileExistsError, match="already contains"):
        training.train_single_branch("A", 2026, cfg, train_ds, val_ds, names, initial,
                                     tmp_path, torch.device("cpu"), {})


def test_training_rejects_cross_branch_validation_and_overlapping_frames(tmp_path):
    cfg, names, train_ds, val_ds, initial = _small_training_case()
    val_ds.branch = "B"
    with pytest.raises(ValueError, match="Validation dataset branch"):
        train_single_branch("A", 2026, cfg, train_ds, val_ds, names, initial,
                            tmp_path, torch.device("cpu"), {})
    val_ds.branch = "A"
    val_ds.frame_ids[0] = train_ds.frame_ids[0]
    with pytest.raises(ValueError, match="frame IDs overlap"):
        train_single_branch("A", 2026, cfg, train_ds, val_ds, names, initial,
                            tmp_path, torch.device("cpu"), {})


def test_empty_epoch_does_not_report_perfect_validation_loss():
    model = CNN1D(architecture="multiscale_rescnn1d")
    with pytest.raises(ValueError, match="no samples"):
        evaluate_split(model, [], nn.CrossEntropyLoss(), torch.device("cpu"))


def test_interleaving_and_checkpoint_worst_macro_f1(tmp_path, monkeypatch):
    import Cnn.train as training

    cfg, names, first_train, first_val, initial = _small_training_case()
    cfg.batch_size = 3
    cfg.max_epochs = 5
    cfg.patience = 2
    cfg.min_delta = 1e-3
    scenario_splits = {"TH1": (first_train, first_val)}
    for name, length, count in (("TH2", 24, 9), ("TH5", 32, 5)):
        def dataset(size, start):
            return OFDMDataset(np.zeros((size, 2, length), dtype=np.float32), np.arange(size) % 3,
                               np.arange(start, start + size), np.zeros(size), ["awgn"] * size, "A", names)
        scenario_splits[name] = (dataset(count, 0), dataset(3, 100))

    # Epoch 1: worst=0.55; Epoch 2: worst=0.70; Epoch 3: worst=0.70 (tie-break mean +0.01 > min_delta);
    # Epoch 4: tiny +1e-5 jitter (< min_delta, saves best.pt but counts toward patience);
    # Epoch 5: drops to worst=0.69 -> early stopping triggers after epoch 5 (patience=2).
    scores = iter([
        0.9, 0.88, 0.55,
        0.85, 0.84, 0.70,
        0.87, 0.85, 0.70,
        0.87003, 0.85, 0.70001,
        0.86, 0.84, 0.69,
    ])
    optimizer_seen = []

    def controlled_train(model, batches, criterion, optimizer, device):
        materialized = list(batches)
        assert [batch["x"].shape[-1] for batch in materialized] == [16, 24, 32] * 3
        # Non-divisible smaller dataset TH5 (5 samples, bs=3) still yields uniform batch_size=3
        assert [batch["x"].shape[0] for batch in materialized] == [3] * 9
        optimizer_seen.append(optimizer)
        with torch.no_grad():
            model.conv1.weight.fill_(len(optimizer_seen))
        return 0.5, 0.5

    monkeypatch.setattr(training, "train_one_epoch", controlled_train)
    monkeypatch.setattr(training, "_validation_metrics",
                        lambda *args: {"loss": 0.5, "accuracy": 0.5, "macro_f1": next(scores)})
    result = train_single_branch(
        "A", 2026, cfg, first_train, first_val, names, initial, tmp_path, torch.device("cpu"),
        {"scenario_datasets": {}}, scenario_splits=scenario_splits,
    )
    checkpoint = torch.load(result["checkpoint_path"], weights_only=True)
    assert len(optimizer_seen) == 5 and all(item is optimizer_seen[0] for item in optimizer_seen)
    assert result["total_epochs"] == 5
    assert checkpoint["best_epoch"] == 4
    assert checkpoint["best_val_macro_f1_worst"] == pytest.approx(0.70001)
    assert checkpoint["native_batches_per_scenario"] == {"TH1": 2, "TH2": 3, "TH5": 2}
    assert checkpoint["train_batches_per_scenario"] == {"TH1": 3, "TH2": 3, "TH5": 3}
    assert torch.all(checkpoint["state_dict"]["conv1.weight"] == 4)


def test_pipeline_does_not_overwrite_existing_results(tmp_path):
    from Cnn.train import train_pipeline
    marker = tmp_path / "effective_config.json"
    marker.write_text('{"original": true}', encoding="utf-8")
    with pytest.raises(FileExistsError, match="already contains"):
        train_pipeline(tmp_path / "unused.npz", TrainConfig(), tmp_path)
    assert marker.read_text(encoding="utf-8") == '{"original": true}'


def test_cli_reports_invalid_config_without_traceback(tmp_path, capsys):
    from Cnn.__main__ import main
    config_path = tmp_path / "invalid.json"
    config_path.write_text('{"training_seeds": [-1]}', encoding="utf-8")
    assert main(["train", "--config", str(config_path), "--data", "unused.npz"]) == 1
    assert "training seed" in capsys.readouterr().err
