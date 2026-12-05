"""
Run Artifact Generation, Scientific Figure Export (PNG & SVG), CSV/JSON Export,
and Multi-Run Comparison Service (Section 6.6 & Section 10).
"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, List

import numpy as np

from Web.backend.paths import REPO_ROOT, get_runs_dir
from Web.backend.repositories.db import (
    get_run,
    json_dumps_safe,
    register_artifact,
    sanitize_json_value,
    utc_now_iso,
)

# Reuse existing matplotlib cache directory at REPO_ROOT/.tmp/matplotlib so font cache is never rebuilt
_mpl_cache = REPO_ROOT / ".tmp" / "matplotlib"
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache.resolve()))


def _get_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def write_single_frame_artifacts(
    run_id: str,
    frame_payload: Dict[str, Any],
    raw_arrays: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """Save JSON, CSV, NPZ trace, and scientific PNG + SVG figures for a single-frame simulation run."""
    art_dir = get_runs_dir() / "artifacts" / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    registered: List[Dict[str, Any]] = []

    # 1. Full JSON inspection payload
    json_path = art_dir / "single_frame_inspection.json"
    json_path.write_text(json_dumps_safe(frame_payload), encoding="utf-8")
    registered.append(
        register_artifact(
            artifact_id=f"art_{run_id}_json",
            name="single_frame_inspection.json",
            kind="json",
            mime_type="application/json",
            file_path=json_path,
            run_id=run_id,
        )
    )

    # 2. NPZ diagnostic trace
    npz_path = art_dir / "single_frame_trace.npz"
    np.savez_compressed(npz_path, **raw_arrays)
    registered.append(
        register_artifact(
            artifact_id=f"art_{run_id}_npz",
            name="single_frame_trace.npz",
            kind="npz",
            mime_type="application/octet-stream",
            file_path=npz_path,
            run_id=run_id,
        )
    )

    # 3. CSV of subcarrier grid and A/B/C samples
    csv_path = art_dir / "single_frame_subcarriers.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "subcarrier_k",
            "payload_symbol_m",
            "flat_index",
            "preamble_bpsk",
            "tx_bits",
            "tx_i",
            "tx_q",
            "rx_B_raw_i",
            "rx_B_raw_q",
            "rx_C_raw_i",
            "rx_C_raw_q",
            "rx_bits_C",
            "bit_errors",
        ])
        for row_k in frame_payload["subcarrier_grid"]["rows"]:
            k = row_k["k"]
            pre_val = row_k["preamble_bpsk"]
            for cell in row_k["columns"]:
                writer.writerow([
                    k,
                    cell["m"],
                    cell["flat_index"],
                    pre_val,
                    cell["tx_bits"],
                    cell["tx_i"],
                    cell["tx_q"],
                    cell["rx_b_i"],
                    cell["rx_b_q"],
                    cell["rx_c_i"],
                    cell["rx_c_q"],
                    cell["rx_bits_c"],
                    cell["bit_errors"],
                ])
    registered.append(
        register_artifact(
            artifact_id=f"art_{run_id}_csv",
            name="single_frame_subcarriers.csv",
            kind="csv",
            mime_type="text/csv",
            file_path=csv_path,
            run_id=run_id,
        )
    )

    # 4. Scientific figure (PNG & SVG): Branch A waveform + Branch B/C constellations + Channel response
    plt = _get_plt()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax_a, ax_ch = axes[0, 0], axes[0, 1]
    ax_b, ax_c = axes[1, 0], axes[1, 1]

    a_norm = frame_payload["branches"]["A"]["normalized"]
    n_idx = list(range(a_norm["length"]))
    ax_a.plot(n_idx, a_norm["i"], color="#2563eb", lw=1.2, label="I (Normalized)")
    ax_a.plot(n_idx, a_norm["q"], color="#0891b2", lw=1.2, alpha=0.85, label="Q (Normalized)")
    ax_a.set_title("Nhánh A: Mẫu thời gian sau bỏ CP (Chuẩn hóa RMS)")
    ax_a.set_xlabel("Chỉ số mẫu n (L=128)")
    ax_a.set_ylabel("Biên độ chuẩn hóa")
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="upper right")

    k_bins = list(range(frame_payload["subcarrier_grid"]["nfft"]))
    ax_ch.plot(k_bins, frame_payload["channel"]["h_true"]["mag_db"], color="#1e293b", lw=1.8, label="|H_true[k]| (dB) - Kiểm chứng")
    ax_ch.plot(k_bins, frame_payload["channel"]["h_hat"]["mag_db"], color="#7c3aed", lw=1.4, ls="--", label="|H_hat[k]| (dB) - Ước lượng LS")
    ax_ch.set_title(f"Đáp ứng tần số kênh ({frame_payload['channel_type'].upper()}, NMSE={frame_payload['meta']['channel_nmse']:.3e})")
    ax_ch.set_xlabel("Chỉ số sóng mang con k (Bin)")
    ax_ch.set_ylabel("Biên độ (dB)")
    ax_ch.grid(True, alpha=0.3)
    ax_ch.legend(loc="lower right")

    b_raw = frame_payload["branches"]["B"]["raw"]
    c_raw = frame_payload["branches"]["C"]["raw"]
    ref = frame_payload["branches"]["reference_constellation_unit"]

    ax_b.scatter(b_raw["i"], b_raw["q"], color="#ea580c", alpha=0.75, s=28, label="Nhánh B (Raw)")
    ax_b.scatter(ref["i"], ref["q"], color="#0f172a", marker="+", s=70, lw=1.5, label="Tham chiếu")
    ax_b.set_title(f"Nhánh B: Sau FFT, trước cân bằng (EVM={frame_payload['meta']['evm_B']:.3f})")
    ax_b.set_xlabel("In-phase (I)")
    ax_b.set_ylabel("Quadrature (Q)")
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(loc="upper right")

    ax_c.scatter(c_raw["i"], c_raw["q"], color="#7c3aed", alpha=0.75, s=28, label="Nhánh C (Raw)")
    ax_c.scatter(ref["i"], ref["q"], color="#0f172a", marker="+", s=70, lw=1.5, label="Tham chiếu")
    ax_c.set_title(f"Nhánh C: Sau cân bằng ZF (EVM={frame_payload['meta']['evm_C']:.3f}, BER={frame_payload['meta']['ber_C']:.4f})")
    ax_c.set_xlabel("In-phase (I)")
    ax_c.set_ylabel("Quadrature (Q)")
    ax_c.set_aspect("equal", adjustable="box")
    ax_c.grid(True, alpha=0.3)
    ax_c.legend(loc="upper right")

    fig.suptitle(
        f"OFDM Single-Frame Report | Run: {run_id} | {frame_payload['mod_type']} | "
        f"Kênh: {frame_payload['channel_type']} | SNR: {frame_payload['meta']['snr_nominal_db']} dB | Seed: {frame_payload['seed_used']}",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()

    png_path = art_dir / "single_frame_Diagnostic.png"
    svg_path = art_dir / "single_frame_diagnostic.svg"
    fig.savefig(png_path, dpi=150)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)

    registered.append(
        register_artifact(
            artifact_id=f"art_{run_id}_png",
            name="single_frame_diagnostic.png",
            kind="png",
            mime_type="image/png",
            file_path=png_path,
            run_id=run_id,
        )
    )
    registered.append(
        register_artifact(
            artifact_id=f"art_{run_id}_svg",
            name="single_frame_diagnostic.svg",
            kind="svg",
            mime_type="image/svg+xml",
            file_path=svg_path,
            run_id=run_id,
        )
    )
    return registered


def write_snr_sweep_artifacts(run_id: str, sweep_result: Dict[str, Any], config_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Save JSON, CSV table, and PNG/SVG scientific plots for an SNR sweep run."""
    art_dir = get_runs_dir() / "artifacts" / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    registered: List[Dict[str, Any]] = []

    # 1. JSON
    json_path = art_dir / "snr_sweep_results.json"
    json_path.write_text(json_dumps_safe({"run_id": run_id, "config": config_dict, "sweep": sweep_result}), encoding="utf-8")
    registered.append(
        register_artifact(
            artifact_id=f"art_{run_id}_json",
            name="snr_sweep_results.json",
            kind="json",
            mime_type="application/json",
            file_path=json_path,
            run_id=run_id,
        )
    )

    # 2. CSV
    csv_path = art_dir / "snr_sweep_table.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "modulation",
            "channel_type",
            "snr_nominal_db",
            "snr_measured_mean_db",
            "num_frames",
            "total_bits_compared",
            "total_bit_errors",
            "ber_c",
            "evm_b_mean",
            "evm_c_mean",
            "channel_nmse_mean",
        ])
        for row in sweep_result.get("table_rows", []):
            writer.writerow([
                row["modulation"],
                row["channel_type"],
                row["snr_nominal_db"],
                row["snr_measured_mean_db"],
                row["num_frames"],
                row["total_bits_compared"],
                row["total_bit_errors"],
                row["ber_c"],
                row["evm_b_mean"],
                row["evm_c_mean"],
                row["channel_nmse_mean"],
            ])
    registered.append(
        register_artifact(
            artifact_id=f"art_{run_id}_csv",
            name="snr_sweep_table.csv",
            kind="csv",
            mime_type="text/csv",
            file_path=csv_path,
            run_id=run_id,
        )
    )

    # 3. Scientific figure (PNG & SVG)
    plt = _get_plt()
    fig, (ax_ber, ax_nmse) = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"QPSK": "#2563eb", "16QAM": "#ea580c", "64QAM": "#7c3aed"}

    for mod, pts in sweep_result.get("curves_by_modulation", {}).items():
        snrs = [p["snr_nominal_db"] for p in pts]
        bers = [max(float(p["ber_c"]), 1e-6) for p in pts]
        ax_ber.semilogy(snrs, bers, marker="o", lw=2.0, color=colors.get(mod, "#334155"), label=f"{mod} (BER nhánh C)")

    ax_ber.set_title(f"BER Bộ thu Vật lý theo SNR ({sweep_result['channel_type'].upper()})")
    ax_ber.set_xlabel("SNR danh định (dB)")
    ax_ber.set_ylabel("Bit Error Rate (BER - trục log, sàn hiển thị 1e-6)")
    ax_ber.grid(True, which="both", alpha=0.3)
    ax_ber.legend()

    nmse_pts = sweep_result.get("nmse_curve", [])
    snrs_n = [p["snr_nominal_db"] for p in nmse_pts]
    nmses = [max(float(p["channel_nmse_mean"]), 1e-12) for p in nmse_pts]
    ax_nmse.semilogy(snrs_n, nmses, marker="s", lw=2.0, color="#0d9488", label="NMSE ước lượng kênh LS")
    ax_nmse.set_title("NMSE Ước lượng kênh LS từ Preamble theo SNR")
    ax_nmse.set_xlabel("SNR danh định (dB)")
    ax_nmse.set_ylabel("Channel NMSE")
    ax_nmse.grid(True, which="both", alpha=0.3)
    ax_nmse.legend()

    fig.suptitle(
        f"OFDM SNR Sweep | Run: {run_id} | {sweep_result['num_frames_per_point']} khung/điểm | Seed: {sweep_result['seed']}",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()

    png_path = art_dir / "snr_sweep_curves.png"
    svg_path = art_dir / "snr_sweep_curves.svg"
    fig.savefig(png_path, dpi=150)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)

    registered.append(
        register_artifact(
            artifact_id=f"art_{run_id}_png",
            name="snr_sweep_curves.png",
            kind="png",
            mime_type="image/png",
            file_path=png_path,
            run_id=run_id,
        )
    )
    registered.append(
        register_artifact(
            artifact_id=f"art_{run_id}_svg",
            name="snr_sweep_curves.svg",
            kind="svg",
            mime_type="image/svg+xml",
            file_path=svg_path,
            run_id=run_id,
        )
    )
    return registered


def compare_runs_service(run_ids: List[str]) -> Dict[str, Any]:
    """Compare 2 to 4 runs, building a configuration diff table, compatibility notices, and aligned plot series."""
    if len(run_ids) < 2 or len(run_ids) > 4:
        raise ValueError("Vui lòng chọn từ 2 đến 4 lần chạy (run) để so sánh.")

    runs: List[Dict[str, Any]] = []
    for rid in run_ids:
        r = get_run(rid)
        if not r:
            raise ValueError(f"Không tìm thấy run với ID '{rid}'.")
        runs.append(r)

    # 1. Build configuration difference table
    all_cfg_keys = sorted({k for r in runs for k in (r.get("config") or {}).keys()})
    config_diff: List[Dict[str, Any]] = []
    for key in all_cfg_keys:
        vals = [r.get("config", {}).get(key) for r in runs]
        serialized = [json_dumps_safe(v) for v in vals]
        is_diff = len(set(serialized)) > 1
        config_diff.append({
            "parameter": key,
            "values_by_run": {r["run_id"]: vals[i] for i, r in enumerate(runs)},
            "is_different": is_diff,
        })

    # 2. Compatibility warnings (Section 6.6)
    warnings: List[str] = []
    run_types = {r["run_type"] for r in runs}
    if len(run_types) > 1:
        warnings.append(
            f"Các lần chạy đang chọn thuộc các loại tác vụ khác nhau ({sorted(run_types)}). "
            "Chỉ số vật lý OFDM (BER, EVM, NMSE) và chỉ số phân loại CNN (Accuracy, F1) có bản chất khác nhau, không thể so sánh trực tiếp trên cùng một cột."
        )
    channels = {r.get("channel_type") for r in runs if r.get("channel_type")}
    if len(channels) > 1:
        warnings.append(
            f"Các lần chạy sử dụng mô hình kênh khác nhau ({sorted(channels)}). "
            "Chênh lệch BER/EVM/NMSE phản ánh đặc tính vật lý của kênh truyền."
        )
    datasets = {r.get("dataset_id") for r in runs if r.get("dataset_id")}
    if len(datasets) > 1:
        warnings.append(
            f"Các lần chạy tham chiếu tới các dataset khác nhau ({sorted(datasets)}). "
            "Cần kiểm tra quy mô mẫu và phân bố split trước khi diễn giải chênh lệch."
        )
    seeds = {r.get("seed") for r in runs if r.get("seed") is not None}
    if len(seeds) > 1:
        warnings.append(f"Các lần chạy dùng seed ngẫu nhiên khác nhau ({sorted(seeds)}).")

    # 3. Separate OFDM physical metrics vs CNN classification metrics (never mix BER and Accuracy in one column)
    ofdm_metrics_table = []
    cnn_metrics_table = []
    for r in runs:
        m = r.get("metrics") or {}
        if r["run_type"] in {"single_frame", "snr_sweep", "test_suite", "dataset_generate"}:
            ofdm_metrics_table.append({
                "run_id": r["run_id"],
                "title": r["title"],
                "run_type": r["run_type"],
                "channel_type": r.get("channel_type"),
                "seed": r.get("seed"),
                "ber_c": m.get("ber_c", m.get("mean_ber_c")),
                "evm_b": m.get("evm_b", m.get("mean_evm_b")),
                "evm_c": m.get("evm_c", m.get("mean_evm_c")),
                "channel_nmse": m.get("channel_nmse", m.get("mean_channel_nmse")),
                "snr_nominal_db": m.get("snr_nominal_db"),
                "passed_tests": m.get("passed"),
                "total_tests": m.get("total"),
                "total_samples": m.get("total_samples"),
            })
        elif r["run_type"] in {"cnn_train", "cnn_evaluate"}:
            branch_acc: Dict[str, Any] = {"A": None, "B": None, "C": None}
            branch_f1: Dict[str, Any] = {"A": None, "B": None, "C": None}
            for b_key in ("A", "B", "C"):
                acc_val = m.get(f"test_accuracy_{b_key}", m.get(f"acc_{b_key}"))
                f1_val = m.get(f"macro_f1_{b_key}", m.get(f"f1_{b_key}"))
                if acc_val is None:
                    scen_accs = [
                        float(m[f"{b_key}_{sc}_accuracy"])
                        for sc in ("TH1", "TH2", "TH5")
                        if isinstance(m.get(f"{b_key}_{sc}_accuracy"), (int, float))
                    ]
                    if scen_accs:
                        acc_val = sum(scen_accs) / len(scen_accs)
                if f1_val is None:
                    scen_f1s = [
                        float(m[f"{b_key}_{sc}_macro_f1"])
                        for sc in ("TH1", "TH2", "TH5")
                        if isinstance(m.get(f"{b_key}_{sc}_macro_f1"), (int, float))
                    ]
                    if scen_f1s:
                        f1_val = sum(scen_f1s) / len(scen_f1s)
                if acc_val is not None:
                    branch_acc[b_key] = float(acc_val)
                if f1_val is not None:
                    branch_f1[b_key] = float(f1_val)
            # Support legacy cnn_evaluate records storing nested {A_seed2026: {...}} dicts
            for entry in m.values():
                if isinstance(entry, dict) and entry.get("branch") in {"A", "B", "C"}:
                    b_key = entry["branch"]
                    if branch_acc[b_key] is None and entry.get("overall_accuracy") is not None:
                        branch_acc[b_key] = float(entry["overall_accuracy"])
                    if branch_f1[b_key] is None and entry.get("macro_f1") is not None:
                        branch_f1[b_key] = float(entry["macro_f1"])
            valid_accs = [v for v in branch_acc.values() if isinstance(v, (int, float))]
            valid_f1s = [v for v in branch_f1.values() if isinstance(v, (int, float))]
            best_acc = m.get("accuracy") if m.get("accuracy") is not None else (max(valid_accs) if valid_accs else None)
            best_f1 = m.get("macro_f1") if m.get("macro_f1") is not None else (max(valid_f1s) if valid_f1s else None)
            cnn_metrics_table.append({
                "run_id": r["run_id"],
                "title": r["title"],
                "run_type": r["run_type"],
                "branch": r.get("branch"),
                "dataset_id": r.get("dataset_id"),
                "acc_A": branch_acc["A"],
                "acc_B": branch_acc["B"],
                "acc_C": branch_acc["C"],
                "f1_A": branch_f1["A"],
                "f1_B": branch_f1["B"],
                "f1_C": branch_f1["C"],
                "accuracy": best_acc,
                "macro_f1": best_f1,
            })

    return sanitize_json_value({
        "compared_at": utc_now_iso(),
        "run_ids": run_ids,
        "runs": runs,
        "config_diff": config_diff,
        "warnings": warnings,
        "ofdm_physical_metrics": ofdm_metrics_table,
        "cnn_classification_metrics": cnn_metrics_table,
        "metric_separation_note": (
            "Chỉ số giải điều chế vật lý OFDM (BER, EVM, NMSE) và chỉ số nhận dạng điều chế CNN (Accuracy, Macro-F1) "
            "được tách riêng bảng theo chuẩn mực khoa học."
        ),
    })
