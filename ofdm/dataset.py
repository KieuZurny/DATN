"""
OFDM Dataset Generation and Management Module.

This module provides:
- Window RMS normalization: z / sqrt(mean(|z|^2) + eps).
- 2xL tensor conversion (row 0: Real/I, row 1: Imag/Q) with float32 precision.
- Single frame end-to-end simulation yielding synchronized A, B, and C representations.
- Dataset generation with strictly isolated frame-level train/validation/test splitting.
- Storage in .npz format accompanied by JSON metadata with schema validation.

References:
- docs/specifications/ofdm_build_prompt.md (Section 3, 4, 6).
- docs/thesis/text/1_1.md (Section 1.2.3, 1.2.4).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple
import numpy as np

from ofdm.config import OFDMConfig
from ofdm.modulation import (
    calculate_ber,
    calculate_evm,
    demodulate_symbols,
    get_bits_per_symbol,
)
from ofdm.transmitter import generate_preamble, generate_tx_frame
from ofdm.channel import apply_channel
from ofdm.receiver import (
    compute_channel_nmse,
    compute_true_channel_response,
    process_rx_frame,
)


def normalize_window_rms(
    z_complex: np.ndarray,
    norm_epsilon: float = 1e-12,
) -> Tuple[np.ndarray, float]:
    """Normalize a complex window to unit RMS energy and convert to (2, L) float32 tensor.

    Formula:
    P = mean(|z|^2)
    z_norm = z / sqrt(P + norm_epsilon)
    tensor[0, :] = Real(z_norm)
    tensor[1, :] = Imag(z_norm)

    CRITICAL DSP & ML RULES:
    1. The scalar RMS factor scales both Real (I) and Imag (Q) components equally;
       I and Q are NOT normalized separately to preserve constellation geometry and phase.
    2. Zero or near-zero power windows are handled safely without division by zero.
    3. Output is guaranteed to be float32 without NaN or Inf.

    Args:
        z_complex: 1D complex array of length L.
        norm_epsilon: Small constant to avoid division by zero.

    Returns:
        Tuple of:
        - tensor: 2D np.ndarray of float32, shape (2, L).
        - rms_power: Measured scalar RMS power sqrt(P) before normalization.
    """
    z_complex = np.asarray(z_complex)
    if z_complex.ndim != 1:
        raise ValueError(f"Expected 1D complex array, got shape {z_complex.shape}")

    power = np.mean(np.abs(z_complex) ** 2)
    scale = np.sqrt(power + norm_epsilon)

    z_norm = z_complex / scale

    # Validate numerical sanity
    if not np.all(np.isfinite(z_norm)):
        raise FloatingPointError("Normalized tensor contains non-finite values (NaN or Inf)")

    tensor = np.empty((2, len(z_complex)), dtype=np.float32)
    tensor[0, :] = np.real(z_norm).astype(np.float32)
    tensor[1, :] = np.imag(z_norm).astype(np.float32)

    return tensor, float(np.sqrt(power))


def complex_to_iq_tensor(z_complex: np.ndarray) -> np.ndarray:
    """Convert unnormalized complex array of length L to raw (2, L) float32 tensor."""
    z_complex = np.asarray(z_complex)
    tensor = np.empty((2, len(z_complex)), dtype=np.float32)
    tensor[0, :] = np.real(z_complex).astype(np.float32)
    tensor[1, :] = np.imag(z_complex).astype(np.float32)
    return tensor


def simulate_single_frame(
    mod_type: str,
    channel_type: str,
    snr_db: float,
    frame_id: int,
    config: OFDMConfig,
    bit_rng: np.random.Generator,
    chan_rng: np.random.Generator,
    noise_rng: np.random.Generator,
    collect_diagnostics: bool = False,
) -> Dict:
    """Simulate transmission of a single frame and extract all 3 branches synchronously.

    All branches A, B, and C are derived from the EXACT SAME frame realization,
    under the exact same channel fading and noise realization.
    Enabling collect_diagnostics does NOT invoke any extra RNG calls or alter A/B/C.

    Args:
        mod_type: Modulation type ('QPSK', '16QAM', '64QAM').
        channel_type: Channel model ('awgn', 'rayleigh').
        snr_db: Signal-to-Noise Ratio in dB.
        frame_id: Unique integer identifier for this frame.
        config: Simulation configuration.
        bit_rng: RNG for generating data bits.
        chan_rng: RNG for generating channel taps.
        noise_rng: RNG for generating noise samples.
        collect_diagnostics: If True, includes intermediate transmitter/channel/receiver
            arrays from this exact simulation run under the 'diagnostics' key.

    Returns:
        Dictionary containing:
        - 'A': (2, L) float32 normalized tensor for Branch A
        - 'B': (2, L) float32 normalized tensor for Branch B
        - 'C': (2, L) float32 normalized tensor for Branch C
        - 'raw_A': (L,) complex128 raw samples
        - 'raw_B': (L,) complex128 raw samples
        - 'raw_C': (L,) complex128 raw samples
        - 'meta': Diagnostic metadata dictionary (SNR, NMSE, EVM, BER, frame_id, mod_type)
        - 'diagnostics' (optional, when collect_diagnostics=True): Intermediate arrays
    """
    nfft = config.nfft
    cp_length = config.cp_length
    num_payload_symbols = config.num_payload_symbols
    known_preamble = generate_preamble(nfft, seed=config.preamble_seed)

    # 1. Transmitter
    tx_signal, tx_bits, tx_payload_freq, tx_payload_time_no_cp = generate_tx_frame(
        mod_type=mod_type,
        nfft=nfft,
        cp_length=cp_length,
        num_payload_symbols=num_payload_symbols,
        rng=bit_rng,
        preamble_seed=config.preamble_seed,
        norm=config.fft_norm,
    )

    # 2. Channel propagation
    rx_signal, h_taps, chan_info = apply_channel(
        tx_signal=tx_signal,
        channel_type=channel_type,
        snr_db=snr_db,
        num_taps=config.num_taps,
        pdp=config.pdp,
        chan_rng=chan_rng,
        noise_rng=noise_rng,
    )

    # 3. Receiver processing
    raw_A, raw_B, raw_C, h_hat = process_rx_frame(
        rx_signal=rx_signal,
        known_preamble_freq=known_preamble,
        nfft=nfft,
        cp_length=cp_length,
        num_payload_symbols=num_payload_symbols,
        zf_epsilon=config.zf_epsilon,
        norm=config.fft_norm,
    )

    # 4. RMS normalization for CNN input tensors
    tensor_A, rms_A = normalize_window_rms(raw_A, norm_epsilon=config.norm_epsilon)
    tensor_B, rms_B = normalize_window_rms(raw_B, norm_epsilon=config.norm_epsilon)
    tensor_C, rms_C = normalize_window_rms(raw_C, norm_epsilon=config.norm_epsilon)

    # 5. Oracle diagnostics (used only for evaluation, never fed to CNN)
    h_true = compute_true_channel_response(h_taps, nfft=nfft)
    nmse = compute_channel_nmse(h_hat, h_true)

    tx_payload_freq_flat = tx_payload_freq.reshape(-1)
    evm_B = calculate_evm(tx_payload_freq_flat, raw_B)
    evm_C = calculate_evm(tx_payload_freq_flat, raw_C)

    # Hard-decision demapping on equalized branch C to evaluate oracle BER
    rx_bits_C = demodulate_symbols(raw_C, mod_type)
    ber_C = calculate_ber(tx_bits, rx_bits_C)

    mod_to_idx = {name: idx for idx, name in enumerate(config.modulations)}
    mod_label = int(mod_to_idx.get(mod_type, -1))

    meta = {
        "frame_id": int(frame_id),
        "mod_type": mod_type,
        "mod_label": mod_label,
        "channel_type": channel_type,
        "snr_nominal_db": float(snr_db),
        "snr_measured_db": float(chan_info["snr_measured_db"]),
        "noise_variance": float(chan_info["noise_variance"]),
        "instantaneous_channel_power": float(chan_info["instantaneous_channel_power"]),
        "channel_nmse": float(nmse),
        "evm_B": float(evm_B),
        "evm_C": float(evm_C),
        "ber_C": float(ber_C),
        "rms_A": float(rms_A),
        "rms_B": float(rms_B),
        "rms_C": float(rms_C),
    }

    result = {
        "A": tensor_A,
        "B": tensor_B,
        "C": tensor_C,
        "raw_A": raw_A,
        "raw_B": raw_B,
        "raw_C": raw_C,
        "meta": meta,
    }

    if collect_diagnostics:
        bps = get_bits_per_symbol(mod_type)
        sym_len = cp_length + nfft
        preamble_time_with_cp = tx_signal[:sym_len].copy()
        preamble_time_no_cp = tx_signal[cp_length:sym_len].copy()
        payload_time_with_cp_symbols = tx_signal[sym_len : (1 + num_payload_symbols) * sym_len].reshape(
            num_payload_symbols, sym_len
        ).copy()
        payload_time_no_cp_symbols = tx_payload_time_no_cp.reshape(num_payload_symbols, nfft).copy()

        rx_preamble_time_no_cp = rx_signal[cp_length:sym_len].copy()
        rx_preamble_freq = np.fft.fft(rx_preamble_time_no_cp, norm=config.fft_norm)

        result["diagnostics"] = {
            "tx_bits": tx_bits.copy(),
            "tx_bits_grid": tx_bits.reshape(num_payload_symbols, nfft, bps).copy(),
            "rx_bits_C": rx_bits_C.copy(),
            "rx_bits_C_grid": rx_bits_C.reshape(num_payload_symbols, nfft, bps).copy(),
            "tx_payload_freq": tx_payload_freq.copy(),
            "known_preamble_freq": known_preamble.copy(),
            "preamble_time_no_cp": preamble_time_no_cp,
            "preamble_time_with_cp": preamble_time_with_cp,
            "payload_time_no_cp_symbols": payload_time_no_cp_symbols,
            "payload_time_with_cp_symbols": payload_time_with_cp_symbols,
            "tx_payload_time_no_cp": tx_payload_time_no_cp.copy(),
            "tx_signal": tx_signal.copy(),
            "rx_signal": rx_signal.copy(),
            "rx_preamble_time_no_cp": rx_preamble_time_no_cp,
            "rx_preamble_freq": rx_preamble_freq,
            "rx_payload_time_symbols": raw_A.reshape(num_payload_symbols, nfft).copy(),
            "rx_payload_freq_symbols": raw_B.reshape(num_payload_symbols, nfft).copy(),
            "equalized_payload_freq_symbols": raw_C.reshape(num_payload_symbols, nfft).copy(),
            "h_taps": h_taps.copy(),
            "h_true": h_true.copy(),
            "h_hat": h_hat.copy(),
            "bit_errors": int(np.sum(tx_bits != rx_bits_C)),
            "total_bits": int(len(tx_bits)),
        }

    return result


def partition_frame_splits(
    num_frames_per_condition: int,
    split_ratios: Dict[str, float],
    split_rng: np.random.Generator,
) -> np.ndarray:
    """Assign frame indices within a condition to train/val/test splits.

    Uses the Largest Remainder Method (Hamilton method) so that counts are
    always non-negative integers and sum strictly to num_frames_per_condition.
    Tie-breaking order for equal fractional remainders: 'train', 'val', 'test'.

    Args:
        num_frames_per_condition: Total frames for a given (mod, chan, snr) condition.
        split_ratios: Dictionary with 'train', 'val', 'test' proportions.
        split_rng: Random generator for shuffle.

    Returns:
        1D np.ndarray of split IDs (0=train, 1=val, 2=test) of length num_frames_per_condition.
    """
    if (
        isinstance(num_frames_per_condition, bool)
        or not isinstance(num_frames_per_condition, int)
        or num_frames_per_condition <= 0
    ):
        raise ValueError(f"num_frames_per_condition must be a positive integer, got {num_frames_per_condition}")

    keys = ["train", "val", "test"]
    if not isinstance(split_ratios, dict) or set(split_ratios.keys()) != set(keys):
        raise ValueError(f"split_ratios must have keys {keys}")

    for k in keys:
        val = split_ratios[k]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0 or float(val) > 1.0:
            raise ValueError(f"split_ratios['{k}'] must be a finite number in [0.0, 1.0], got {val}")

    total_ratio = sum(float(split_ratios[k]) for k in keys)
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"split_ratios must sum to 1.0, got {total_ratio}")

    exact = {k: num_frames_per_condition * float(split_ratios[k]) for k in keys}
    floors = {k: int(math.floor(exact[k] + 1e-12)) for k in keys}
    rem = num_frames_per_condition - sum(floors.values())

    if rem > 0:
        order = sorted(keys, key=lambda k: (exact[k] - floors[k]), reverse=True)
        for i in range(rem):
            floors[order[i]] += 1
    elif rem < 0:
        # Guard against floating point edge case
        order = sorted(keys, key=lambda k: floors[k], reverse=True)
        for i in range(-rem):
            floors[order[i]] -= 1

    n_train, n_val, n_test = floors["train"], floors["val"], floors["test"]
    splits = np.array([0] * n_train + [1] * n_val + [2] * n_test, dtype=np.int32)
    split_rng.shuffle(splits)
    return splits


def generate_dataset(
    config: OFDMConfig,
    num_frames_per_condition: int = 10,
    snr_list: Sequence[float] | None = None,
    channel_types: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
    dataset_name: str = "ofdm_dataset",
    progress_callback: Callable[[int, int], bool | None] | None = None,
) -> Tuple[Dict[str, np.ndarray], Dict]:
    """Generate a complete multi-branch OFDM dataset with synchronized A, B, C tensors.

    Args:
        config: Configuration instance.
        num_frames_per_condition: Number of frames per (mod_type, channel_type, snr).
        snr_list: Optional override of SNR values (defaults to config.demo_snr_db).
        channel_types: Optional override of channel types (defaults to config.channel_types).
        output_dir: Directory path to save .npz and JSON metadata files.
        dataset_name: Base filename prefix.
        progress_callback: Optional callable(completed_samples, total_samples).
            If it returns False, generation raises RuntimeError("Dataset generation cancelled").

    Returns:
        Tuple of:
        - data_dict: Dictionary containing numpy arrays:
            'A': (N, 2, L) float32
            'B': (N, 2, L) float32
            'C': (N, 2, L) float32
            'labels': (N,) int64
            'snrs': (N,) float32
            'frame_ids': (N,) int64
            'splits': (N,) int32 (0=train, 1=val, 2=test)
        - metadata: Dictionary containing global metadata and per-frame diagnostics.
    """
    config.validate()
    if (
        isinstance(num_frames_per_condition, bool)
        or not isinstance(num_frames_per_condition, int)
        or num_frames_per_condition <= 0
    ):
        raise ValueError(f"num_frames_per_condition must be a positive integer, got {num_frames_per_condition}")

    if snr_list is None:
        snr_list = list(config.demo_snr_db)
    else:
        snr_list = [float(x) for x in snr_list]
        if len(snr_list) == 0 or not all(math.isfinite(x) for x in snr_list):
            raise ValueError("snr_list must be a non-empty list of finite numbers")

    if channel_types is None:
        channel_types = list(config.channel_types)
    else:
        channel_types = list(channel_types)
        if len(channel_types) == 0 or not all(ch in {"awgn", "rayleigh"} for ch in channel_types):
            raise ValueError(f"Invalid channel_types: {channel_types}")

    # Independent RNG streams derived deterministically from config.seed
    seed_seq = np.random.SeedSequence(config.seed)
    bit_seed, chan_seed, noise_seed, split_seed = seed_seq.spawn(4)

    bit_rng = np.random.default_rng(bit_seed)
    chan_rng = np.random.default_rng(chan_seed)
    noise_rng = np.random.default_rng(noise_seed)
    split_rng = np.random.default_rng(split_seed)

    total_conditions = len(config.modulations) * len(channel_types) * len(snr_list)
    total_samples = total_conditions * num_frames_per_condition

    L = config.payload_window_length

    # Preallocate output arrays
    A_all = np.empty((total_samples, 2, L), dtype=np.float32)
    B_all = np.empty((total_samples, 2, L), dtype=np.float32)
    C_all = np.empty((total_samples, 2, L), dtype=np.float32)
    labels = np.empty((total_samples,), dtype=np.int64)
    snrs = np.empty((total_samples,), dtype=np.float32)
    frame_ids = np.empty((total_samples,), dtype=np.int64)
    splits = np.empty((total_samples,), dtype=np.int32)

    frame_metadata_list: List[Dict] = []
    sample_idx = 0
    global_frame_id = 0

    for ch_type in channel_types:
        for snr_val in snr_list:
            for mod in config.modulations:
                # Group-level frame split assignments
                cond_splits = partition_frame_splits(
                    num_frames_per_condition=num_frames_per_condition,
                    split_ratios=config.split_ratios,
                    split_rng=split_rng,
                )

                for frame_in_cond in range(num_frames_per_condition):
                    global_frame_id += 1
                    split_val = cond_splits[frame_in_cond]

                    res = simulate_single_frame(
                        mod_type=mod,
                        channel_type=ch_type,
                        snr_db=float(snr_val),
                        frame_id=global_frame_id,
                        config=config,
                        bit_rng=bit_rng,
                        chan_rng=chan_rng,
                        noise_rng=noise_rng,
                    )

                    A_all[sample_idx] = res["A"]
                    B_all[sample_idx] = res["B"]
                    C_all[sample_idx] = res["C"]
                    labels[sample_idx] = res["meta"]["mod_label"]
                    snrs[sample_idx] = float(snr_val)
                    frame_ids[sample_idx] = global_frame_id
                    splits[sample_idx] = split_val

                    res["meta"]["split"] = int(split_val)
                    frame_metadata_list.append(res["meta"])

                    sample_idx += 1
                    if progress_callback is not None:
                        should_continue = progress_callback(sample_idx, total_samples)
                        if should_continue is False:
                            raise RuntimeError("Dataset generation cancelled by caller")

    data_dict = {
        "A": A_all,
        "B": B_all,
        "C": C_all,
        "labels": labels,
        "snrs": snrs,
        "frame_ids": frame_ids,
        "splits": splits,
    }

    effective_config = config.to_dict()
    full_metadata = {
        "schema_version": config.schema_version,
        "dataset_name": dataset_name,
        "total_samples": total_samples,
        "num_frames_per_condition": num_frames_per_condition,
        "effective_snr_list": [float(x) for x in snr_list],
        "effective_channel_types": list(channel_types),
        "window_length": L,
        "modulations": list(config.modulations),
        "split_mapping": {"0": "train", "1": "val", "2": "test"},
        "split_rounding_rule": "largest_remainder_hamilton_per_condition",
        "config": effective_config,
        "frame_records": frame_metadata_list,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        npz_file = out_path / f"{dataset_name}.npz"
        json_file = out_path / f"{dataset_name}_meta.json"

        # Save CNN arrays to .npz
        np.savez_compressed(
            npz_file,
            A=A_all,
            B=B_all,
            C=C_all,
            labels=labels,
            snrs=snrs,
            frame_ids=frame_ids,
            splits=splits,
        )

        # Save diagnostic metadata to JSON
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(full_metadata, f, indent=2)

    return data_dict, full_metadata


def validate_dataset_bundle(data_dict: Dict[str, np.ndarray], metadata: Dict) -> Dict:
    """Validate loaded dataset arrays and metadata against the data contract.

    Checks required keys, shapes, dtypes, finite values, class mapping,
    split values, frame_id uniqueness, group split isolation, and metadata 1-to-1 matching.

    Args:
        data_dict: Dictionary of numpy arrays from .npz.
        metadata: Dictionary parsed from accompanying _meta.json.

    Returns:
        Summary dictionary of validated dataset properties.

    Raises:
        ValueError: If any validation check fails.
    """
    required_arrays = {"A", "B", "C", "labels", "snrs", "frame_ids", "splits"}
    missing = required_arrays - set(data_dict.keys())
    if missing:
        raise ValueError(f"Dataset .npz is missing required arrays: {sorted(missing)}")

    A = np.asarray(data_dict["A"])
    B = np.asarray(data_dict["B"])
    C = np.asarray(data_dict["C"])
    labels = np.asarray(data_dict["labels"])
    snrs = np.asarray(data_dict["snrs"])
    frame_ids = np.asarray(data_dict["frame_ids"])
    splits = np.asarray(data_dict["splits"])

    if A.ndim != 3 or A.shape[1] != 2 or A.shape[0] <= 0 or A.shape[2] <= 0:
        raise ValueError(f"Branch A must have shape (N, 2, L) with N>0, L>0; got {A.shape}")
    N, _, L = A.shape

    for name, arr in [("A", A), ("B", B), ("C", C)]:
        if arr.shape != (N, 2, L):
            raise ValueError(f"Branch {name} shape {arr.shape} does not match expected {(N, 2, L)}")
        if arr.dtype != np.float32:
            raise ValueError(f"Branch {name} dtype must be float32, got {arr.dtype}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Branch {name} contains non-finite values (NaN or Inf)")

    for name, vec in [("labels", labels), ("snrs", snrs), ("frame_ids", frame_ids), ("splits", splits)]:
        if vec.ndim != 1 or len(vec) != N:
            raise ValueError(f"Array '{name}' must be 1D of length {N}, got shape {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Array '{name}' contains non-finite values")

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Array 'labels' must have integer dtype, got {labels.dtype}")
    if not np.issubdtype(frame_ids.dtype, np.integer):
        raise ValueError(f"Array 'frame_ids' must have integer dtype, got {frame_ids.dtype}")
    if not np.issubdtype(splits.dtype, np.integer):
        raise ValueError(f"Array 'splits' must have integer dtype, got {splits.dtype}")

    valid_splits = {0, 1, 2}
    unique_splits = set(int(x) for x in np.unique(splits))
    if not unique_splits.issubset(valid_splits):
        raise ValueError(f"Array 'splits' contains invalid values outside {{0, 1, 2}}: {sorted(unique_splits - valid_splits)}")

    if len(np.unique(frame_ids)) != N:
        raise ValueError("Array 'frame_ids' contains duplicate IDs within the dataset")

    # Verify split disjointness at frame_id level
    train_ids = set(frame_ids[splits == 0].tolist())
    val_ids = set(frame_ids[splits == 1].tolist())
    test_ids = set(frame_ids[splits == 2].tolist())
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise ValueError("Data leakage detected: frame_ids overlap across train/val/test splits")

    if not isinstance(metadata, dict) or len(metadata) == 0:
        raise ValueError("Dataset metadata JSON is missing or empty")

    for req_meta_key in ["schema_version", "total_samples", "window_length", "modulations", "frame_records"]:
        if req_meta_key not in metadata:
            raise ValueError(f"Dataset metadata is missing required key: '{req_meta_key}'")

    if int(metadata["total_samples"]) != N:
        raise ValueError(f"Metadata total_samples ({metadata['total_samples']}) != array length N ({N})")
    if int(metadata["window_length"]) != L:
        raise ValueError(f"Metadata window_length ({metadata['window_length']}) != array L ({L})")

    mods = metadata["modulations"]
    if not isinstance(mods, list) or len(mods) == 0:
        raise ValueError("Metadata 'modulations' must be a non-empty list")
    unique_labels = set(int(x) for x in np.unique(labels))
    expected_label_range = set(range(len(mods)))
    if not unique_labels.issubset(expected_label_range):
        raise ValueError(f"Labels {sorted(unique_labels)} exceed modulation list range {sorted(expected_label_range)}")

    frame_records = metadata["frame_records"]
    if not isinstance(frame_records, list) or len(frame_records) != N:
        raise ValueError(
            f"Metadata 'frame_records' length ({len(frame_records) if isinstance(frame_records, list) else 'invalid'}) != N ({N})"
        )

    # Check 1-to-1 correspondence and parent_frame_id group split isolation
    parent_split_map: Dict[int, int] = {}
    for idx, rec in enumerate(frame_records):
        if not isinstance(rec, dict) or "frame_id" not in rec:
            raise ValueError(f"frame_records[{idx}] is invalid or missing 'frame_id'")
        rec_fid = int(rec["frame_id"])
        if rec_fid != int(frame_ids[idx]):
            raise ValueError(
                f"1-to-1 mismatch at index {idx}: frame_records.frame_id={rec_fid} vs frame_ids={int(frame_ids[idx])}"
            )
        if "mod_label" in rec and int(rec["mod_label"]) != int(labels[idx]):
            raise ValueError(
                f"Label mismatch at frame_id={rec_fid}: metadata mod_label={rec['mod_label']} vs labels={int(labels[idx])}"
            )
        if "split" in rec and int(rec["split"]) != int(splits[idx]):
            raise ValueError(
                f"Split mismatch at frame_id={rec_fid}: metadata split={rec['split']} vs splits={int(splits[idx])}"
            )
        parent_fid = int(rec.get("parent_frame_id", rec_fid))
        cur_split = int(splits[idx])
        if parent_fid in parent_split_map and parent_split_map[parent_fid] != cur_split:
            raise ValueError(
                f"Group split leakage detected: parent_frame_id={parent_fid} spans multiple splits"
            )
        parent_split_map[parent_fid] = cur_split

    return {
        "valid": True,
        "total_samples": N,
        "window_length": L,
        "modulations": mods,
        "split_counts": {
            "train": int(np.sum(splits == 0)),
            "val": int(np.sum(splits == 1)),
            "test": int(np.sum(splits == 2)),
        },
    }


def load_dataset(
    npz_path: str | Path,
    validate: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict]:
    """Load dataset from .npz file and accompanying JSON metadata file.

    Args:
        npz_path: Path to the saved .npz dataset file.
        validate: If True, validates arrays and metadata against the data contract.

    Returns:
        Tuple of (data_dict, metadata_dict).
    """
    npz_p = Path(npz_path)
    if not npz_p.exists():
        raise FileNotFoundError(f"Dataset file not found: {npz_p}")

    json_p = npz_p.with_name(f"{npz_p.stem}_meta.json")
    if not json_p.exists():
        if validate:
            raise FileNotFoundError(f"Dataset metadata file not found: {json_p}")
        metadata = {}
    else:
        with open(json_p, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    with np.load(npz_p, allow_pickle=False) as npz:
        data_dict = {k: npz[k] for k in npz.files}

    if validate:
        validate_dataset_bundle(data_dict, metadata)

    return data_dict, metadata

