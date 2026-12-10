"""
Tests for 1D CNN Architecture, Forward/Backward Passes, Shapes, and Inference API.

References:
- Cnn/cnn_build_prompt.md (Section 4, 8)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from Cnn.model import CNN1D, benchmark_latency, normalize_raw_iq, predict


def test_cnn_forward_shapes_and_lengths():
    """Verify forward pass output shape (N_b, K) for various batch sizes and lengths L."""
    num_classes = 3
    model = CNN1D(num_classes=num_classes, in_channels=2)
    assert model.architecture == "se_rescnn1d"
    model.eval()

    # Test batch_size=1 and batch_size=16 with baseline L=128
    for bs in [1, 16]:
        x = torch.randn(bs, 2, 128, dtype=torch.float32)
        logits = model(x)
        assert logits.shape == (bs, num_classes)
        assert torch.all(torch.isfinite(logits))

    # Test alternative sequence lengths (L=64 and L=256) without modifying Linear layer
    for seq_len in [64, 256]:
        x = torch.randn(4, 2, seq_len, dtype=torch.float32)
        logits = model(x)
        assert logits.shape == (4, num_classes)
        assert torch.all(torch.isfinite(logits))


def test_cnn_channel_orientation():
    """Verify that channel 0 (I) and channel 1 (Q) are distinct and not swapped."""
    model = CNN1D(num_classes=3, in_channels=2)
    model.eval()

    # Create input where channel 0 (I) is non-zero, channel 1 (Q) is zero
    x1 = torch.zeros(1, 2, 128, dtype=torch.float32)
    x1[:, 0, :] = 1.0

    # Create input where channel 0 (I) is zero, channel 1 (Q) is non-zero
    x2 = torch.zeros(1, 2, 128, dtype=torch.float32)
    x2[:, 1, :] = 1.0

    # The logits should differ because conv1 weights for channel 0 and channel 1 are independent
    logits1 = model(x1)
    logits2 = model(x2)
    assert not torch.allclose(logits1, logits2, atol=1e-5)


def test_cnn_backward_weight_update():
    """Verify backward pass: finite gradients and actual weight changes on optimizer step."""
    torch.manual_seed(42)
    model = CNN1D(num_classes=3, in_channels=2)
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(8, 2, 128, dtype=torch.float32)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)

    # Clone initial weights of conv1
    initial_conv1_weight = model.conv1.weight.clone().detach()

    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)

    assert torch.isfinite(loss)
    loss.backward()

    # Check finite gradients
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has no gradient"
            assert torch.all(torch.isfinite(param.grad)), f"Gradient for {name} contains NaN or Inf"

    optimizer.step()

    # Verify at least one weight actually changed
    updated_conv1_weight = model.conv1.weight.detach()
    diff = torch.abs(updated_conv1_weight - initial_conv1_weight)
    assert torch.max(diff) > 1e-6, "Weights did not update after optimizer step!"


def test_cnn_inference_api():
    """Test predict() on single sample and batch, checking Softmax probability sum."""
    model = CNN1D(num_classes=3, in_channels=2)
    classes = ["QPSK", "16QAM", "64QAM"]

    # Single sample (2, 128)
    single_x = np.random.randn(2, 128).astype(np.float32)
    res_single = predict(model, single_x, class_names=classes)
    assert "predicted_index" in res_single
    assert res_single["predicted_class"] in classes
    assert len(res_single["probabilities"]) == 3
    assert np.isclose(np.sum(res_single["probabilities"]), 1.0, atol=1e-5)

    # Batch (4, 2, 128)
    batch_x = np.random.randn(4, 2, 128).astype(np.float32)
    res_batch = predict(model, batch_x, class_names=classes)
    assert len(res_batch["predicted_indices"]) == 4
    assert len(res_batch["predicted_classes"]) == 4
    assert res_batch["probabilities"].shape == (4, 3)
    row_sums = np.sum(res_batch["probabilities"], axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-5)


def test_normalize_raw_iq():
    """Verify raw I/Q normalization brings mean power to 1.0."""
    # 1D Complex array
    z_complex = (np.random.randn(128) + 1j * np.random.randn(128)).astype(np.complex64)
    norm_tensor = normalize_raw_iq(z_complex)
    assert norm_tensor.shape == (2, 128)
    power = np.mean(norm_tensor[0] ** 2 + norm_tensor[1] ** 2)
    assert np.isclose(power, 1.0, atol=1e-5)

    # 2D Real I/Q array (2, 128)
    raw_real = (np.random.randn(2, 128) * 10.0).astype(np.float32)
    norm_real = normalize_raw_iq(raw_real)
    assert norm_real.shape == (2, 128)
    power_real = np.mean(norm_real[0] ** 2 + norm_real[1] ** 2)
    assert np.isclose(power_real, 1.0, atol=1e-5)


def test_benchmark_latency():
    """Verify latency benchmark function executes and returns valid metrics."""
    model = CNN1D(num_classes=3, in_channels=2)
    bench = benchmark_latency(model, input_shape=(2, 128), batch_size=1, device="cpu", num_warmup=2, num_runs=5)
    assert bench["batch_size"] == 1
    assert bench["num_params"] > 0
    assert bench["latency_mean_ms"] > 0
    assert "scope_note" in bench


def test_predict_rejects_complex_nonfinite_and_incorrect_class_mapping():
    model = CNN1D()
    with pytest.raises(ValueError, match="two real I/Q"):
        predict(model, np.ones((2, 128), dtype=np.complex64))
    with pytest.raises(ValueError, match="finite"):
        predict(model, np.full((2, 128), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="class_names"):
        predict(model, np.ones((2, 128), dtype=np.float32), class_names=["QPSK"])


def test_predict_preserves_mode_and_traces_model_dtype():
    model = CNN1D().double().train()
    shapes = model.get_layer_shapes(batch_size=2, seq_len=16)
    assert shapes[-1] == ("logits", (2, 3))
    result1 = predict(model, torch.ones(2, 16, dtype=torch.float32))
    result2 = predict(model, torch.ones(2, 16, dtype=torch.float32))
    assert model.training
    np.testing.assert_array_equal(result1["probabilities"], result2["probabilities"])


def test_normalization_promotes_quantized_iq_before_squaring():
    raw = np.full((2, 128), 30000, dtype=np.int16)
    normalized = normalize_raw_iq(raw)
    assert np.isfinite(normalized).all()
    np.testing.assert_allclose(np.mean(normalized[0]**2 + normalized[1]**2), 1.0, atol=1e-6)


@pytest.mark.parametrize("epsilon", [0.0, -1.0, float("nan"), True])
def test_normalization_rejects_invalid_epsilon(epsilon):
    with pytest.raises(ValueError, match="norm_epsilon"):
        normalize_raw_iq(np.ones((2, 128)), epsilon)


def test_even_kernels_and_zero_benchmark_runs_are_rejected():
    with pytest.raises(ValueError, match="odd"):
        CNN1D(conv1_kernel=2)
    with pytest.raises(ValueError, match="num_runs"):
        benchmark_latency(CNN1D(), num_runs=0)


def test_benchmark_honors_model_dtype_and_restores_training_state():
    model = CNN1D().double().train()
    original_device = next(model.parameters()).device
    result = benchmark_latency(model, input_shape=(2, 16), num_warmup=0, num_runs=1)
    assert result["latency_mean_ms"] > 0
    assert model.training
    assert next(model.parameters()).device == original_device
    with pytest.raises(ValueError, match="Input tensor"):
        benchmark_latency(model, input_shape=(3, 16), num_warmup=0, num_runs=1)
    assert model.training
    assert next(model.parameters()).device == original_device


def test_legacy_and_multiscale_checkpoint_compatibility(tmp_path):
    """Ensure both legacy_cnn1d and multiscale_rescnn1d load accurately via load_model_checkpoint."""
    from Cnn.evaluate import load_model_checkpoint

    x = torch.randn(2, 2, 128, dtype=torch.float32)
    for arch, include_arch_key in [
        ("legacy_cnn1d", False),
        ("legacy_cnn1d", True),
        ("multiscale_rescnn1d", True),
        ("multiscale_rescnn1d", False),
    ]:
        model = CNN1D(num_classes=3, architecture=arch).eval()
        m_cfg = {
            "num_classes": 3,
            "in_channels": 2,
            "conv1_channels": 64,
            "conv1_kernel": 7,
            "conv2_channels": 128,
            "conv2_kernel": 5,
            "fc1_units": 64,
            "dropout_rate": 0.3,
        }
        if include_arch_key:
            m_cfg["architecture"] = arch
        ckpt_path = tmp_path / f"ckpt_{arch}_{int(include_arch_key)}.pt"
        torch.save({"model_config": m_cfg, "state_dict": model.state_dict()}, ckpt_path)

        loaded, _ = load_model_checkpoint(ckpt_path, torch.device("cpu"))
        assert loaded.architecture == arch
        with torch.inference_mode():
            np.testing.assert_allclose(model(x).numpy(), loaded(x).numpy(), rtol=1e-6, atol=1e-7)
