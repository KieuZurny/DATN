"""
Unit Tests for Dataset Generation, Normalization, Splitting, and Persistence.

Covers:
- Requirement 6.h: Synchronized A, B, C representations from the SAME frame,
  correct shapes (N, 2, 128), float32 dtype, no NaN/Inf, unit RMS power.
  Frame-level train/val/test split disjointness.
- Requirement 6.i: Seed reproducibility, seed sensitivity, save/load persistence.
"""

from pathlib import Path
import numpy as np
import pytest

from ofdm.config import OFDMConfig
from ofdm.dataset import (
    generate_dataset,
    load_dataset,
    normalize_window_rms,
    simulate_single_frame,
)


def test_rms_normalization_properties():
    """Verify that RMS normalization scales I and Q together and produces unit RMS power."""
    # Arbitrary complex array
    z = np.array([3.0 + 4.0j, -1.0 + 2.0j, 0.5 - 0.5j], dtype=np.complex128)
    tensor, rms = normalize_window_rms(z)

    # Tensor shape must be (2, len(z)), dtype float32
    assert tensor.shape == (2, len(z))
    assert tensor.dtype == np.float32

    # Verify unit power: mean(I^2 + Q^2) == 1.0
    p_norm = np.mean(tensor[0, :] ** 2 + tensor[1, :] ** 2)
    assert np.isclose(p_norm, 1.0, atol=1e-5)

    # Verify ratio of I to Q at each sample is preserved
    ratio_orig = z.imag / z.real
    ratio_norm = tensor[1, :] / tensor[0, :]
    np.testing.assert_allclose(ratio_norm, ratio_orig, rtol=1e-5)

    # Safe handling of zero power window
    z_zero = np.zeros(128, dtype=np.complex128)
    tensor_zero, rms_zero = normalize_window_rms(z_zero, norm_epsilon=1e-12)
    assert np.all(np.isfinite(tensor_zero))
    assert rms_zero == 0.0


def test_dataset_synchronized_branches_and_shapes():
    """Test requirement 6.h: A, B, C extracted from same frame, correct shapes, no NaN/Inf."""
    config = OFDMConfig(
        nfft=64,
        cp_length=16,
        num_payload_symbols=2,
        seed=2026,
    )

    data_dict, metadata = generate_dataset(
        config=config,
        num_frames_per_condition=5,
        snr_list=[10.0],
        channel_types=["rayleigh"],
    )

    N = 3 * 1 * 1 * 5  # 3 mods * 1 chan * 1 snr * 5 frames = 15 samples
    L = 128

    assert data_dict["A"].shape == (N, 2, L)
    assert data_dict["B"].shape == (N, 2, L)
    assert data_dict["C"].shape == (N, 2, L)
    assert data_dict["labels"].shape == (N,)
    assert data_dict["snrs"].shape == (N,)
    assert data_dict["frame_ids"].shape == (N,)
    assert data_dict["splits"].shape == (N,)

    for branch_name in ["A", "B", "C"]:
        tensor = data_dict[branch_name]
        assert tensor.dtype == np.float32
        assert np.all(np.isfinite(tensor)), f"Branch {branch_name} contains NaN or Inf"
        # Check that RMS is approximately 1.0 for each sample
        sample_powers = np.mean(tensor[:, 0, :] ** 2 + tensor[:, 1, :] ** 2, axis=1)
        np.testing.assert_allclose(
            sample_powers, 1.0, atol=1e-5,
            err_msg=f"Branch {branch_name} sample RMS deviated from 1.0"
        )


def test_train_val_test_split_disjointness():
    """Test requirement 6.h: Frame-level splitting ensures no data leakage between splits."""
    config = OFDMConfig(
        nfft=64,
        cp_length=16,
        seed=2026,
        split_ratios={"train": 0.70, "val": 0.15, "test": 0.15},
    )

    data_dict, metadata = generate_dataset(
        config=config,
        num_frames_per_condition=20,
        snr_list=[0.0, 10.0],
        channel_types=["awgn", "rayleigh"],
    )

    frame_ids = data_dict["frame_ids"]
    splits = data_dict["splits"]

    train_ids = set(frame_ids[splits == 0])
    val_ids = set(frame_ids[splits == 1])
    test_ids = set(frame_ids[splits == 2])

    assert len(train_ids) > 0
    assert len(val_ids) > 0
    assert len(test_ids) > 0

    # Ensure strictly mutually disjoint sets
    assert len(train_ids & val_ids) == 0, "Train and Val frame IDs overlap!"
    assert len(train_ids & test_ids) == 0, "Train and Test frame IDs overlap!"
    assert len(val_ids & test_ids) == 0, "Val and Test frame IDs overlap!"


def test_seed_reproducibility():
    """Test requirement 6.i: Same config and seed yield bit-for-bit identical dataset; changing seed changes data."""
    config1 = OFDMConfig(seed=2026)
    config2 = OFDMConfig(seed=2026)
    config3 = OFDMConfig(seed=9999)

    d1, _ = generate_dataset(config1, num_frames_per_condition=3, snr_list=[10.0], channel_types=["awgn"])
    d2, _ = generate_dataset(config2, num_frames_per_condition=3, snr_list=[10.0], channel_types=["awgn"])
    d3, _ = generate_dataset(config3, num_frames_per_condition=3, snr_list=[10.0], channel_types=["awgn"])

    # d1 and d2 must be bit-for-bit identical
    np.testing.assert_array_equal(d1["A"], d2["A"])
    np.testing.assert_array_equal(d1["B"], d2["B"])
    np.testing.assert_array_equal(d1["C"], d2["C"])
    np.testing.assert_array_equal(d1["labels"], d2["labels"])

    # d1 and d3 must differ
    assert not np.array_equal(d1["A"], d3["A"])


def test_save_and_load_roundtrip(tmp_path: Path):
    """Test requirement 6.i: Save to .npz + JSON and load back without data loss."""
    config = OFDMConfig(seed=2026)
    out_dir = tmp_path / "test_dataset"

    data_saved, meta_saved = generate_dataset(
        config=config,
        num_frames_per_condition=4,
        snr_list=[10.0],
        channel_types=["rayleigh"],
        output_dir=out_dir,
        dataset_name="roundtrip_test",
    )

    npz_file = out_dir / "roundtrip_test.npz"
    data_loaded, meta_loaded = load_dataset(npz_file)

    # Check arrays
    for key in ["A", "B", "C", "labels", "snrs", "frame_ids", "splits"]:
        np.testing.assert_array_equal(
            data_loaded[key],
            data_saved[key],
            err_msg=f"Mismatch in loaded array '{key}'",
        )

    # Check metadata
    assert meta_loaded["total_samples"] == meta_saved["total_samples"]
    assert meta_loaded["schema_version"] == meta_saved["schema_version"]
    assert meta_loaded["modulations"] == meta_saved["modulations"]
    assert len(meta_loaded["frame_records"]) == len(meta_saved["frame_records"])


def test_collect_diagnostics_does_not_alter_simulation_or_rng():
    """Verify collect_diagnostics=True returns intermediate traces without changing A/B/C or RNG state."""
    config = OFDMConfig(seed=2026)

    # Run 2 consecutive frames with collect_diagnostics=False
    s1 = np.random.SeedSequence(config.seed).spawn(3)
    bit_rng_1, chan_rng_1, noise_rng_1 = [np.random.default_rng(s) for s in s1]
    res_f1_no_diag = simulate_single_frame(
        "16QAM", "rayleigh", 12.0, 1, config, bit_rng_1, chan_rng_1, noise_rng_1, collect_diagnostics=False
    )
    res_f2_no_diag = simulate_single_frame(
        "64QAM", "rayleigh", 12.0, 2, config, bit_rng_1, chan_rng_1, noise_rng_1, collect_diagnostics=False
    )
    assert "diagnostics" not in res_f1_no_diag

    # Run 2 consecutive frames with collect_diagnostics=True using identical seed
    s2 = np.random.SeedSequence(config.seed).spawn(3)
    bit_rng_2, chan_rng_2, noise_rng_2 = [np.random.default_rng(s) for s in s2]
    res_f1_diag = simulate_single_frame(
        "16QAM", "rayleigh", 12.0, 1, config, bit_rng_2, chan_rng_2, noise_rng_2, collect_diagnostics=True
    )
    res_f2_diag = simulate_single_frame(
        "64QAM", "rayleigh", 12.0, 2, config, bit_rng_2, chan_rng_2, noise_rng_2, collect_diagnostics=True
    )

    for key in ["A", "B", "C", "raw_A", "raw_B", "raw_C"]:
        np.testing.assert_array_equal(res_f1_no_diag[key], res_f1_diag[key])
        np.testing.assert_array_equal(res_f2_no_diag[key], res_f2_diag[key])

    diag = res_f1_diag["diagnostics"]
    for req_diag_key in [
        "tx_bits",
        "tx_bits_grid",
        "tx_payload_freq",
        "known_preamble_freq",
        "preamble_time_no_cp",
        "preamble_time_with_cp",
        "payload_time_no_cp_symbols",
        "payload_time_with_cp_symbols",
        "tx_signal",
        "rx_signal",
        "h_taps",
        "h_true",
        "h_hat",
    ]:
        assert req_diag_key in diag
    assert diag["tx_payload_freq"].shape == (config.num_payload_symbols, config.nfft)
    assert len(diag["tx_signal"]) == config.total_frame_samples


def test_partition_splits_edge_cases_and_invalid_ratios():
    """Regression test: partition_frame_splits sums strictly to N even on small counts like N=3."""
    from ofdm.dataset import partition_frame_splits

    rng = np.random.default_rng(2026)
    splits = partition_frame_splits(3, {"train": 0.5, "val": 0.5, "test": 0.0}, rng)
    assert len(splits) == 3
    assert set(splits.tolist()).issubset({0, 1})

    with pytest.raises(ValueError, match="split_ratios"):
        OFDMConfig(split_ratios={"train": 1.2, "val": -0.2, "test": 0.0})

    with pytest.raises(ValueError, match="positive integer"):
        partition_frame_splits(0, {"train": 0.7, "val": 0.15, "test": 0.15}, rng)


def test_load_dataset_rejects_corrupted_bundle(tmp_path: Path):
    """Verify load_dataset validates schema and rejects mismatched or missing data."""
    bad_npz = tmp_path / "bad.npz"
    bad_meta = tmp_path / "bad_meta.json"
    np.savez(bad_npz, A=np.zeros((2, 2, 128), dtype=np.float32))
    bad_meta.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required arrays"):
        load_dataset(bad_npz, validate=True)

