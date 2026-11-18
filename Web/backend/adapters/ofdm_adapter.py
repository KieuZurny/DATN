"""
Adapter layer bridging the FastAPI web backend with `ofdm`.

Strictly reuses `ofdm` functions without re-implementing DSP in JavaScript or duplicating code.
Enforces all physical and configuration constraints from Section 5 & Section 8.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from Web.backend.paths import BASELINE_CONFIG_PATH
from Web.backend.repositories.db import sanitize_json_value

from ofdm.config import OFDMConfig
from ofdm.modulation import get_bits_per_symbol, get_constellation
from ofdm.dataset import simulate_single_frame


def load_baseline_config_dict() -> Dict[str, Any]:
    """Load the repository baseline configuration JSON."""
    if BASELINE_CONFIG_PATH.exists():
        cfg = OFDMConfig.from_json(BASELINE_CONFIG_PATH, strict=True)
        return cfg.to_dict()
    return OFDMConfig().to_dict()


def compute_derived_parameters(cfg: OFDMConfig) -> Dict[str, Any]:
    """Compute derived physical parameters from a validated OFDMConfig."""
    max_delay = (cfg.num_taps - 1) if "rayleigh" in cfg.channel_types else 0
    cp_margin = cfg.cp_length - max_delay
    isi_free = cfg.cp_length >= max_delay
    bits_per_frame = {
        mod: int(cfg.nfft * cfg.num_payload_symbols * get_bits_per_symbol(mod))
        for mod in cfg.modulations
    }
    label_mapping = {mod: idx for idx, mod in enumerate(cfg.modulations)}
    return {
        "num_preamble_symbols": 1,
        "samples_per_symbol": int(cfg.samples_per_symbol),
        "preamble_samples_with_cp": int(cfg.samples_per_symbol),
        "payload_samples_with_cp": int(cfg.num_payload_symbols * cfg.samples_per_symbol),
        "total_frame_samples": int(cfg.total_frame_samples),
        "payload_window_length": int(cfg.payload_window_length),
        "max_channel_delay_samples": int(max_delay),
        "cp_margin_samples": int(cp_margin),
        "isi_free": bool(isi_free),
        "expected_tap_power_uniform": float(1.0 / cfg.num_taps) if cfg.num_taps > 0 else 1.0,
        "reference_tx_power": 1.0,
        "bits_per_frame_by_modulation": bits_per_frame,
        "label_mapping": label_mapping,
    }


def validate_and_derive_config(raw_data: Any) -> Tuple[bool, Optional[OFDMConfig], Dict[str, Any], List[Dict[str, str]]]:
    """Validate user configuration dictionary and return structured field-level errors in Vietnamese.

    Never silently falls back to defaults when invalid fields or unknown keys are provided.
    """
    errors: List[Dict[str, str]] = []
    if not isinstance(raw_data, dict):
        errors.append({
            "field": "_root",
            "reason": "Dữ liệu cấu hình phải là một đối tượng JSON (object).",
            "suggestion": "Kiểm tra cú pháp JSON và đảm bảo gốc tài liệu là {...}.",
        })
        return False, None, {}, errors

    valid_fields = set(OFDMConfig.__dataclass_fields__.keys())
    unknown_keys = sorted(set(raw_data.keys()) - valid_fields)
    for uk in unknown_keys:
        errors.append({
            "field": uk,
            "reason": f"Trường cấu hình lạ '{uk}' không thuộc schema OFDMConfig.",
            "suggestion": f"Xóa trường '{uk}' hoặc kiểm tra lỗi chính tả. Các trường hợp lệ: {', '.join(sorted(valid_fields))}.",
        })

    # Merge with defaults only for missing optional keys, unless caller omitted required structure
    merged = load_baseline_config_dict()
    for k, v in raw_data.items():
        if k in valid_fields:
            merged[k] = v

    # Auto-synchronize payload_window_length ONLY if caller did not explicitly supply a mismatched one
    nfft_val = merged.get("nfft")
    num_pay_val = merged.get("num_payload_symbols")
    if (
        "payload_window_length" not in raw_data
        and isinstance(nfft_val, int)
        and not isinstance(nfft_val, bool)
        and isinstance(num_pay_val, int)
        and not isinstance(num_pay_val, bool)
    ):
        merged["payload_window_length"] = nfft_val * num_pay_val

    # Detailed field checks for clear user feedback
    if isinstance(nfft_val, bool) or not isinstance(nfft_val, int) or nfft_val <= 0 or (nfft_val & (nfft_val - 1)) != 0:
        errors.append({
            "field": "nfft",
            "reason": f"nfft ({nfft_val}) phải là số nguyên dương và là lũy thừa của 2 (ví dụ 64, 128).",
            "suggestion": "Đặt nfft = 64 cho cấu hình baseline.",
        })

    cp_val = merged.get("cp_length")
    if isinstance(cp_val, bool) or not isinstance(cp_val, int) or cp_val < 0:
        errors.append({
            "field": "cp_length",
            "reason": f"cp_length ({cp_val}) phải là số nguyên không âm.",
            "suggestion": "Đặt cp_length trong khoảng từ 0 đến nfft (mặc định 16).",
        })
    elif isinstance(nfft_val, int) and not isinstance(nfft_val, bool) and cp_val > nfft_val:
        errors.append({
            "field": "cp_length",
            "reason": f"Độ dài CP ({cp_val}) lớn hơn kích thước FFT ({nfft_val}), làm sai lệch chiều dài ký hiệu phát.",
            "suggestion": f"Giảm cp_length xuống <= {nfft_val} (mặc định 16).",
        })

    if isinstance(num_pay_val, bool) or not isinstance(num_pay_val, int) or num_pay_val <= 0:
        errors.append({
            "field": "num_payload_symbols",
            "reason": f"num_payload_symbols ({num_pay_val}) phải là số nguyên dương.",
            "suggestion": "Đặt num_payload_symbols = 2 cho baseline.",
        })

    if (
        isinstance(nfft_val, int)
        and not isinstance(nfft_val, bool)
        and isinstance(num_pay_val, int)
        and not isinstance(num_pay_val, bool)
        and nfft_val > 0
        and num_pay_val > 0
    ):
        expected_L = nfft_val * num_pay_val
        pwl = merged.get("payload_window_length")
        if isinstance(pwl, bool) or not isinstance(pwl, int) or pwl != expected_L:
            errors.append({
                "field": "payload_window_length",
                "reason": f"payload_window_length ({pwl}) không khớp với nfft × num_payload_symbols ({expected_L}).",
                "suggestion": f"Cập nhật payload_window_length = {expected_L}.",
            })

    fft_norm = merged.get("fft_norm")
    if fft_norm != "ortho":
        errors.append({
            "field": "fft_norm",
            "reason": f"fft_norm = '{fft_norm}' không được phép trong chế độ baseline vì làm thay đổi công suất phát tham chiếu P_tx = 1.0.",
            "suggestion": "Giữ fft_norm = 'ortho' để bảo toàn năng lượng trực chuẩn và quan hệ Y = H_true × X.",
        })

    mods = merged.get("modulations")
    valid_mods = {"QPSK", "16QAM", "64QAM"}
    if not isinstance(mods, list) or len(mods) == 0:
        errors.append({
            "field": "modulations",
            "reason": "Danh sách điều chế (modulations) phải là mảng không rỗng.",
            "suggestion": "Chọn ít nhất một trong ['QPSK', '16QAM', '64QAM'].",
        })
    else:
        bad_mods = [m for m in mods if m not in valid_mods]
        if bad_mods:
            errors.append({
                "field": "modulations",
                "reason": f"Kiểu điều chế không hỗ trợ: {bad_mods}.",
                "suggestion": "Chỉ sử dụng 'QPSK', '16QAM', '64QAM'.",
            })
        if len(set(mods)) != len(mods):
            errors.append({
                "field": "modulations",
                "reason": "Danh sách modulations có phần tử trùng lặp.",
                "suggestion": "Mỗi kiểu điều chế chỉ liệt kê một lần.",
            })

    chans = merged.get("channel_types")
    valid_chans = {"awgn", "rayleigh"}
    if not isinstance(chans, list) or len(chans) == 0:
        errors.append({
            "field": "channel_types",
            "reason": "channel_types phải là danh sách không rỗng.",
            "suggestion": "Chọn ['awgn'], ['rayleigh'] hoặc cả hai.",
        })
    else:
        bad_chans = [c for c in chans if c not in valid_chans]
        if bad_chans:
            errors.append({
                "field": "channel_types",
                "reason": f"Mô hình kênh không hỗ trợ: {bad_chans}.",
                "suggestion": "Chỉ sử dụng 'awgn' và 'rayleigh'.",
            })

    num_taps = merged.get("num_taps")
    if isinstance(num_taps, bool) or not isinstance(num_taps, int) or num_taps <= 0:
        errors.append({
            "field": "num_taps",
            "reason": f"num_taps ({num_taps}) phải là số nguyên dương.",
            "suggestion": "Đặt num_taps = 8 cho kênh Rayleigh baseline.",
        })
    elif (
        isinstance(chans, list)
        and "rayleigh" in chans
        and isinstance(cp_val, int)
        and not isinstance(cp_val, bool)
        and cp_val >= 0
    ):
        max_delay = num_taps - 1
        allow_isi = bool(merged.get("allow_isi", False))
        if cp_val < max_delay and not allow_isi:
            errors.append({
                "field": "cp_length",
                "reason": f"CP ({cp_val} mẫu) ngắn hơn độ trễ cực đại của kênh Rayleigh {num_taps} tap ({max_delay} mẫu) khi allow_isi=False.",
                "suggestion": f"Tăng cp_length >= {max_delay} (ví dụ 16) hoặc bật allow_isi=True nếu chủ đích nghiên cứu ISI.",
            })

    splits = merged.get("split_ratios")
    if not isinstance(splits, dict) or set(splits.keys()) != {"train", "val", "test"}:
        errors.append({
            "field": "split_ratios",
            "reason": "split_ratios phải có đủ 3 khóa 'train', 'val', 'test'.",
            "suggestion": "Đặt {'train': 0.70, 'val': 0.15, 'test': 0.15}.",
        })
    else:
        bad_split_vals = False
        for k, v in splits.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0 or float(v) > 1.0:
                bad_split_vals = True
                errors.append({
                    "field": f"split_ratios.{k}",
                    "reason": f"Tỷ lệ split '{k}' ({v}) phải là số thực hữu hạn trong đoạn [0, 1].",
                    "suggestion": "Nhập giá trị từ 0.0 đến 1.0 và đảm bảo tổng 3 tập bằng 1.0.",
                })
        if not bad_split_vals:
            s_tot = sum(float(v) for v in splits.values())
            if abs(s_tot - 1.0) > 1e-6:
                errors.append({
                    "field": "split_ratios",
                    "reason": f"Tổng tỷ lệ train + val + test bằng {s_tot:.6f}, khác 1.0.",
                    "suggestion": "Điều chỉnh 3 tỷ lệ sao cho tổng đúng bằng 1.0 (ví dụ 0.70, 0.15, 0.15).",
                })

    if errors:
        return False, None, {}, errors

    try:
        cfg = OFDMConfig.from_dict(merged, strict=True)
        derived = compute_derived_parameters(cfg)
        return True, cfg, derived, []
    except Exception as exc:
        errors.append({
            "field": "_config",
            "reason": str(exc),
            "suggestion": "Kiểm tra lại các thông số theo quy tắc vật lý OFDM baseline.",
        })
        return False, None, {}, errors


def encode_complex_1d(arr: np.ndarray) -> Dict[str, Any]:
    """Encode a 1D complex NumPy array into explicit I/Q/magnitude/phase JSON lists."""
    a = np.asarray(arr)
    finite_mask = np.isfinite(a.real) & np.isfinite(a.imag)
    non_finite_count = int(np.sum(~finite_mask))

    real_list = [float(x) if math.isfinite(float(x)) else None for x in a.real]
    imag_list = [float(x) if math.isfinite(float(x)) else None for x in a.imag]
    mag = np.abs(a)
    phase_rad = np.angle(a)
    phase_deg = np.degrees(phase_rad)

    mag_list = [float(x) if math.isfinite(float(x)) else None for x in mag]
    phase_rad_list = [float(x) if math.isfinite(float(x)) else None for x in phase_rad]
    phase_deg_list = [float(x) if math.isfinite(float(x)) else None for x in phase_deg]

    return {
        "length": int(len(a)),
        "i": real_list,
        "q": imag_list,
        "mag": mag_list,
        "phase_rad": phase_rad_list,
        "phase_deg": phase_deg_list,
        "non_finite_count": non_finite_count,
        "non_finite_reason": "Có giá trị NaN/Infinity trong mảng" if non_finite_count > 0 else None,
    }


def simulate_frame_with_full_diagnostics(
    config: OFDMConfig,
    mod_type: str,
    channel_type: str,
    snr_db: float,
    frame_id: int = 1,
    seed_override: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run a single OFDM frame simulation once and build the synchronized multi-tab inspection payload.

    All views (subcarrier grid, IFFT & CP waveform, A/B/C raw & normalized, channel H_true & H_hat)
    are extracted from the exact same simulation call without re-running RNG or DSP.
    """
    if mod_type not in config.modulations:
        raise ValueError(f"Kiểu điều chế '{mod_type}' không nằm trong config.modulations ({config.modulations}).")
    if channel_type not in config.channel_types:
        raise ValueError(f"Kênh '{channel_type}' không nằm trong config.channel_types ({config.channel_types}).")
    if not math.isfinite(float(snr_db)):
        raise ValueError(f"Giá trị SNR ({snr_db}) phải là số thực hữu hạn.")

    active_seed = int(seed_override) if seed_override is not None else int(config.seed)
    seed_seq = np.random.SeedSequence(active_seed)
    bit_seed, chan_seed, noise_seed, _ = seed_seq.spawn(4)
    bit_rng = np.random.default_rng(bit_seed)
    chan_rng = np.random.default_rng(chan_seed)
    noise_rng = np.random.default_rng(noise_seed)

    # Advance RNG deterministically if frame_id > 1 is requested
    target_fid = max(1, int(frame_id))
    res = None
    for fid in range(1, target_fid + 1):
        res = simulate_single_frame(
            mod_type=mod_type,
            channel_type=channel_type,
            snr_db=float(snr_db),
            frame_id=fid,
            config=config,
            bit_rng=bit_rng,
            chan_rng=chan_rng,
            noise_rng=noise_rng,
            collect_diagnostics=(fid == target_fid),
        )

    assert res is not None
    diag = res["diagnostics"]
    meta = res["meta"]
    nfft = config.nfft
    cp_len = config.cp_length
    num_sym = config.num_payload_symbols
    sym_len = nfft + cp_len
    bps = get_bits_per_symbol(mod_type)

    # 1. Subcarrier grid: transposed to rows k (0..nfft-1) x columns m (0..num_payload_symbols-1)
    # Internal array is X[m, k] with shape (num_payload_symbols, nfft)
    tx_grid_mk = diag["tx_payload_freq"]  # (M, Nfft)
    rx_b_mk = diag["rx_payload_freq_symbols"]  # (M, Nfft)
    rx_c_mk = diag["equalized_payload_freq_symbols"]  # (M, Nfft)
    tx_bits_mk = diag["tx_bits_grid"]  # (M, Nfft, bps)
    rx_bits_c_mk = diag["rx_bits_C_grid"]  # (M, Nfft, bps)
    preamble_k = diag["known_preamble_freq"]  # (Nfft,)

    grid_rows_k: List[Dict[str, Any]] = []
    for k in range(nfft):
        cells_m = []
        for m in range(num_sym):
            tx_val = tx_grid_mk[m, k]
            b_val = rx_b_mk[m, k]
            c_val = rx_c_mk[m, k]
            tb = "".join(str(int(b)) for b in tx_bits_mk[m, k])
            rb = "".join(str(int(b)) for b in rx_bits_c_mk[m, k])
            bit_errs = int(np.sum(tx_bits_mk[m, k] != rx_bits_c_mk[m, k]))
            cells_m.append({
                "m": m,
                "k": k,
                "flat_index": m * nfft + k,
                "tx_i": float(tx_val.real),
                "tx_q": float(tx_val.imag),
                "tx_mag": float(np.abs(tx_val)),
                "tx_phase_deg": float(np.degrees(np.angle(tx_val))),
                "tx_bits": tb,
                "rx_b_i": float(b_val.real),
                "rx_b_q": float(b_val.imag),
                "rx_c_i": float(c_val.real),
                "rx_c_q": float(c_val.imag),
                "rx_bits_c": rb,
                "bit_errors": bit_errs,
            })
        grid_rows_k.append({
            "k": k,
            "is_dc_bin": (k == 0),
            "preamble_bpsk": float(preamble_k[k].real),
            "columns": cells_m,
        })

    # 2. Time-domain IFFT & CP structure per symbol + full frame segments
    # Symbol 0 is Preamble, Symbol 1..M are Payload 0..M-1
    ofdm_symbols_detail: List[Dict[str, Any]] = []
    # Preamble symbol
    ofdm_symbols_detail.append({
        "symbol_Order": 0,
        "symbol_type": "preamble",
        "label": "Preamble BPSK cố định (Ký hiệu OFDM 0)",
        "freq_bins": encode_complex_1d(preamble_k),
        "ifft_no_cp": encode_complex_1d(diag["preamble_time_no_cp"]),
        "with_cp": encode_complex_1d(diag["preamble_time_with_cp"]),
        "cp_length": cp_len,
        "nfft": nfft,
        "cp_source_range_in_ifft": [nfft - cp_len, nfft - 1] if cp_len > 0 else [],
        "cp_target_range_in_with_cp": [0, cp_len - 1] if cp_len > 0 else [],
        "useful_range_in_with_cp": [cp_len, sym_len - 1],
        "frame_sample_range": [0, sym_len - 1],
    })
    for m in range(num_sym):
        frame_start = (m + 1) * sym_len
        ofdm_symbols_detail.append({
            "symbol_order": m + 1,
            "payload_index": m,
            "symbol_type": "payload",
            "label": f"Payload {m + 1} (Cột m = {m}, Ký hiệu OFDM {m + 1})",
            "freq_bins": encode_complex_1d(tx_grid_mk[m]),
            "ifft_no_cp": encode_complex_1d(diag["payload_time_no_cp_symbols"][m]),
            "with_cp": encode_complex_1d(diag["payload_time_with_cp_symbols"][m]),
            "cp_length": cp_len,
            "nfft": nfft,
            "cp_source_range_in_ifft": [nfft - cp_len, nfft - 1] if cp_len > 0 else [],
            "cp_target_range_in_with_cp": [0, cp_len - 1] if cp_len > 0 else [],
            "useful_range_in_with_cp": [cp_len, sym_len - 1],
            "frame_sample_range": [frame_start, frame_start + sym_len - 1],
        })

    frame_segments = []
    for s_idx in range(1 + num_sym):
        base = s_idx * sym_len
        is_pre = s_idx == 0
        prefix_title = "Preamble" if is_pre else f"Payload {s_idx}"
        if cp_len > 0:
            frame_segments.append({
                "segment_id": f"sym_{s_idx}_cp",
                "label": f"CP {prefix_title}",
                "kind": "cp",
                "symbol_index": s_idx,
                "start_sample": base,
                "end_sample": base + cp_len - 1,
                "length": cp_len,
                "copied_from_sample_range": [base + sym_len - cp_len, base + sym_len - 1],
            })
        frame_segments.append({
            "segment_id": f"sym_{s_idx}_body",
            "label": f"{prefix_title} ({nfft} mẫu IFFT)",
            "kind": "preamble" if is_pre else "payload",
            "symbol_index": s_idx,
            "start_sample": base + cp_len,
            "end_sample": base + sym_len - 1,
            "length": nfft,
            "in_classification_window": not is_pre,
        })

    # 3. Branches A, B, C (both raw and normalized + reference constellation in both coordinate systems)
    const_ref = get_constellation(mod_type)
    raw_A = res["raw_A"]
    raw_B = res["raw_B"]
    raw_C = res["raw_C"]
    norm_A_complex = res["A"][0] + 1j * res["A"][1]
    norm_B_complex = res["B"][0] + 1j * res["B"][1]
    norm_C_complex = res["C"][0] + 1j * res["C"][1]

    rms_A = float(meta["rms_A"])
    rms_B = float(meta["rms_B"])
    rms_C = float(meta["rms_C"])
    scale_A = math.sqrt(rms_A ** 2 + config.norm_epsilon)
    scale_B = math.sqrt(rms_B ** 2 + config.norm_epsilon)
    scale_C = math.sqrt(rms_C ** 2 + config.norm_epsilon)

    # Reference constellation has theoretical unit energy E[|s|^2] = 1.0
    # In normalized coordinates of branch X, the reference constellation scaled by the same factor is const_ref / scale_X
    branches_payload = {
        "window_length": int(config.payload_window_length),
        "nfft": nfft,
        "num_payload_symbols": num_sym,
        "norm_epsilon": float(config.norm_epsilon),
        "reference_constellation_unit": encode_complex_1d(const_ref),
        "A": {
            "branch": "A",
            "name": "Nhánh A (Miền thời gian sau bỏ CP, trước FFT)",
            "scatter_label": "Phân bố mẫu thời gian I/Q (Không phải chòm sao QAM trực tiếp)",
            "rms_before_norm": rms_A,
            "norm_scale_factor": scale_A,
            "power_before_norm": float(np.mean(np.abs(raw_A) ** 2)),
            "power_after_norm": float(np.mean(np.abs(norm_A_complex) ** 2)),
            "raw": encode_complex_1d(raw_A),
            "normalized": encode_complex_1d(norm_A_complex),
        },
        "B": {
            "branch": "B",
            "name": "Nhánh B (Miền tần số sau FFT, trước cân bằng)",
            "scatter_label": "Chòm sao thu trước cân bằng Y[m,k]",
            "rms_before_norm": rms_B,
            "norm_scale_factor": scale_B,
            "power_before_norm": float(np.mean(np.abs(raw_B) ** 2)),
            "power_after_norm": float(np.mean(np.abs(norm_B_complex) ** 2)),
            "evm_rms": float(meta["evm_B"]),
            "raw": encode_complex_1d(raw_B),
            "normalized": encode_complex_1d(norm_B_complex),
            "reference_in_normalized_coords": encode_complex_1d(const_ref / scale_B),
        },
        "C": {
            "branch": "C",
            "name": "Nhánh C (Sau ước lượng LS từ preamble & cân bằng ZF có điều hòa)",
            "scatter_label": "Chòm sao sau cân bằng ZF X_hat[m,k]",
            "rms_before_norm": rms_C,
            "norm_scale_factor": scale_C,
            "power_before_norm": float(np.mean(np.abs(raw_C) ** 2)),
            "power_after_norm": float(np.mean(np.abs(norm_C_complex) ** 2)),
            "evm_rms": float(meta["evm_C"]),
            "ber_oracle": float(meta["ber_C"]),
            "bit_errors": int(diag["bit_errors"]),
            "total_bits": int(diag["total_bits"]),
            "raw": encode_complex_1d(raw_C),
            "normalized": encode_complex_1d(norm_C_complex),
            "reference_in_normalized_coords": encode_complex_1d(const_ref / scale_C),
        },
    }

    # 4. Channel impulse & frequency response diagnostics
    h_taps = diag["h_taps"]
    h_true = diag["h_true"]
    h_hat = diag["h_hat"]
    expected_tap_p = (1.0 / config.num_taps) if channel_type == "rayleigh" else 1.0
    taps_list = [
        {
            "tap_index": idx,
            "delay_samples": idx,
            "i": float(val.real),
            "q": float(val.imag),
            "magnitude": float(np.abs(val)),
            "power": float(np.abs(val) ** 2),
            "phase_deg": float(np.degrees(np.angle(val))),
            "expected_pdp_power": float(expected_tap_p),
        }
        for idx, val in enumerate(h_taps)
    ]

    h_true_mag_db = [float(20.0 * np.log10(max(float(np.abs(v)), 1e-12))) for v in h_true]
    h_hat_mag_db = [float(20.0 * np.log10(max(float(np.abs(v)), 1e-12))) for v in h_hat]
    est_err_sq = [float(np.abs(h_hat[k] - h_true[k]) ** 2) for k in range(nfft)]

    channel_payload = {
        "channel_type": channel_type,
        "num_taps": int(len(h_taps)),
        "pdp": config.pdp if channel_type == "rayleigh" else "single_path_awgn",
        "instantaneous_power": float(meta["instantaneous_channel_power"]),
        "snr_nominal_db": float(meta["snr_nominal_db"]),
        "snr_measured_db": float(meta["snr_measured_db"]),
        "noise_variance": float(meta["noise_variance"]),
        "nmse": float(meta["channel_nmse"]),
        "zf_epsilon": float(config.zf_epsilon),
        "taps": taps_list,
        "h_true": {
            **encode_complex_1d(h_true),
            "mag_db": h_true_mag_db,
            "note": "Thông tin kiểm chứng (Oracle H_true = FFT không chuẩn hóa của h_taps). Không dùng để tạo nhánh C.",
        },
        "h_hat": {
            **encode_complex_1d(h_hat),
            "mag_db": h_hat_mag_db,
            "error_power_per_bin": est_err_sq,
            "note": "Ước lượng kênh LS từ preamble thu: H_hat[k] = Y_preamble[k] / X_preamble[k].",
        },
    }

    response_payload = {
        "frame_id": int(meta["frame_id"]),
        "seed_used": active_seed,
        "mod_type": mod_type,
        "mod_label": int(meta["mod_label"]),
        "bits_per_symbol": bps,
        "channel_type": channel_type,
        "has_diagnostics": True,
        "config": config.to_dict(),
        "derived": compute_derived_parameters(config),
        "meta": sanitize_json_value(meta),
        "subcarrier_grid": {
            "nfft": nfft,
            "num_payload_symbols": num_sym,
            "orientation_note": "Mảng nội bộ X[m,k] có shape (num_payload_symbols, nfft). Bảng hiển thị chuyển vị thành hàng k (0..63) × cột m (0..1); phép IFFT chạy dọc theo từng cột m.",
            "rows": grid_rows_k,
        },
        "time_domain": {
            "total_tx_samples": int(len(diag["tx_signal"])),
            "total_rx_samples": int(len(diag["rx_signal"])),
            "axis_unit": "Chỉ số mẫu n (Sample index — chưa quy đổi giây vì không giả định tần số lấy mẫu Fs)",
            "tx_signal": encode_complex_1d(diag["tx_signal"]),
            "rx_signal": encode_complex_1d(diag["rx_signal"][: len(diag["tx_signal"])]),
            "rx_full_convolved_length": int(len(diag["rx_signal"])),
            "segments": frame_segments,
            "symbols": ofdm_symbols_detail,
        },
        "branches": branches_payload,
        "channel": channel_payload,
    }

    raw_arrays_for_npz = {
        "A": res["A"],
        "B": res["B"],
        "C": res["C"],
        "raw_A": res["raw_A"],
        "raw_B": res["raw_B"],
        "raw_C": res["raw_C"],
        "tx_payload_freq": diag["tx_payload_freq"],
        "tx_signal": diag["tx_signal"],
        "rx_signal": diag["rx_signal"],
        "h_taps": diag["h_taps"],
        "h_true": diag["h_true"],
        "h_hat": diag["h_hat"],
        "tx_bits": diag["tx_bits"],
        "rx_bits_C": diag["rx_bits_C"],
    }

    return sanitize_json_value(response_payload), raw_arrays_for_npz


def execute_snr_sweep(
    config: OFDMConfig,
    snr_list: Sequence[float],
    modulations: Sequence[str],
    channel_type: str,
    num_frames_per_point: int,
    progress_callback: Optional[Callable[[int, int, str], bool]] = None,
) -> Dict[str, Any]:
    """Run Monte Carlo SNR sweep across specified modulations and SNR points.

    Aggregates BER as (total_bit_errors / total_bits_compared), plus mean EVM_B, EVM_C, and NMSE.
    """
    config.validate()
    if num_frames_per_point <= 0:
        raise ValueError("num_frames_per_point phải là số nguyên dương.")
    if channel_type not in config.channel_types:
        raise ValueError(f"channel_type '{channel_type}' không nằm trong cấu hình.")
    for m in modulations:
        if m not in config.modulations:
            raise ValueError(f"Kiểu điều chế '{m}' không nằm trong cấu hình.")

    snr_sorted = [float(x) for x in snr_list]
    if len(snr_sorted) == 0 or not all(math.isfinite(x) for x in snr_sorted):
        raise ValueError("Danh sách SNR phải chứa ít nhất một số thực hữu hạn.")

    seed_seq = np.random.SeedSequence(config.seed)
    bit_seed, chan_seed, noise_seed, _ = seed_seq.spawn(4)
    bit_rng = np.random.default_rng(bit_seed)
    chan_rng = np.random.default_rng(chan_seed)
    noise_rng = np.random.default_rng(noise_seed)

    total_steps = len(snr_sorted) * len(modulations) * num_frames_per_point
    completed_steps = 0

    curves_by_mod: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modulations}
    nmse_curve: List[Dict[str, Any]] = []
    flat_rows: List[Dict[str, Any]] = []

    frame_counter = 0
    for snr_db in snr_sorted:
        nmse_accum: List[float] = []
        snr_meas_accum: List[float] = []

        for mod in modulations:
            bps = get_bits_per_symbol(mod)
            bits_per_frame = config.nfft * config.num_payload_symbols * bps
            total_bit_errors = 0
            total_bits = 0
            evm_b_vals: List[float] = []
            evm_c_vals: List[float] = []
            nmse_mod_vals: List[float] = []
            snr_meas_mod_vals: List[float] = []

            for _ in range(num_frames_per_point):
                frame_counter += 1
                res = simulate_single_frame(
                    mod_type=mod,
                    channel_type=channel_type,
                    snr_db=snr_db,
                    frame_id=frame_counter,
                    config=config,
                    bit_rng=bit_rng,
                    chan_rng=chan_rng,
                    noise_rng=noise_rng,
                    collect_diagnostics=False,
                )
                meta = res["meta"]
                frame_bit_errors = int(round(meta["ber_C"] * bits_per_frame))
                total_bit_errors += frame_bit_errors
                total_bits += bits_per_frame
                evm_b_vals.append(float(meta["evm_B"]))
                evm_c_vals.append(float(meta["evm_C"]))
                nmse_mod_vals.append(float(meta["channel_nmse"]))
                nmse_accum.append(float(meta["channel_nmse"]))
                snr_meas_mod_vals.append(float(meta["snr_measured_db"]))
                snr_meas_accum.append(float(meta["snr_measured_db"]))

                completed_steps += 1
                if progress_callback is not None and (completed_steps % 5 == 0 or completed_steps == total_steps):
                    ok = progress_callback(
                        completed_steps,
                        total_steps,
                        f"Đang quét SNR = {snr_db} dB ({mod}, khung {completed_steps}/{total_steps})",
                    )
                    if ok is False:
                        raise RuntimeError("Tác vụ quét SNR đã bị hủy theo yêu cầu.")

            ber_agg = float(total_bit_errors / total_bits) if total_bits > 0 else 0.0
            point_record = {
                "snr_nominal_db": snr_db,
                "snr_measured_mean_db": float(np.mean(snr_meas_mod_vals)),
                "modulation": mod,
                "channel_type": channel_type,
                "num_frames": num_frames_per_point,
                "total_bits_compared": total_bits,
                "total_bit_errors": total_bit_errors,
                "ber_c": ber_agg,
                "evm_b_mean": float(np.mean(evm_b_vals)),
                "evm_c_mean": float(np.mean(evm_c_vals)),
                "channel_nmse_mean": float(np.mean(nmse_mod_vals)),
            }
            curves_by_mod[mod].append(point_record)
            flat_rows.append(point_record)

        nmse_curve.append({
            "snr_nominal_db": snr_db,
            "snr_measured_mean_db": float(np.mean(snr_meas_accum)),
            "channel_nmse_mean": float(np.mean(nmse_accum)),
            "num_frames_aggregated": int(len(nmse_accum)),
        })

    return sanitize_json_value({
        "channel_type": channel_type,
        "snr_list": snr_sorted,
        "modulations": list(modulations),
        "num_frames_per_point": num_frames_per_point,
        "total_frames_simulated": total_steps,
        "seed": config.seed,
        "aggregation_definitions": {
            "ber_c": "Tổng số bit sai trên nhánh C chia cho tổng số bit được so sánh tại mỗi điểm (mod, SNR).",
            "evm_b_mean": "Trung bình cộng EVM_RMS trên nhánh B (trước cân bằng) qua các khung tại mỗi điểm.",
            "evm_c_mean": "Trung bình cộng EVM_RMS trên nhánh C (sau cân bằng ZF) qua các khung tại mỗi điểm.",
            "channel_nmse_mean": "Trung bình cộng NMSE = sum(|H_hat - H_true|^2) / sum(|H_true|^2) của ước lượng LS trên preamble.",
            "note": "Đây là các chỉ số giải điều chế/ước lượng của bộ thu lớp vật lý OFDM, KHÔNG phải accuracy phân loại của CNN.",
        },
        "curves_by_modulation": curves_by_mod,
        "nmse_curve": nmse_curve,
        "table_rows": flat_rows,
    })
