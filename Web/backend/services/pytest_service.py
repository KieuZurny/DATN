"""
Pytest Execution & Structured JUnit XML Parser Service (Section 6.3).

Executes the repository's real `Test/test_ofdm_*.py` suite using a deterministic
Python interpreter and argument list (never `shell=True`), captures stdout/stderr,
exit code, duration, and parses the generated JUnit XML report to extract actual
test case counts and statuses (never hardcoding 54 or guessing from log strings).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from Web.backend.paths import REPO_ROOT, get_runs_dir


TEST_GROUPS: Dict[str, Dict[str, Any]] = {
    "all": {
        "group_id": "all",
        "name": "Toàn bộ bộ kiểm thử vật lý & dữ liệu OFDM",
        "description": "Chạy toàn bộ các tệp kiểm thử tự động trong thư mục Test/ của repository.",
        "targets": ["Test"],
    },
    "modulation": {
        "group_id": "modulation",
        "name": "1. Điều chế & Giải điều chế (QPSK/16QAM/64QAM/BPSK)",
        "description": "Kiểm tra năng lượng trung bình lý thuyết E[|s|^2]=1.0, ánh xạ/giải ánh xạ khép vòng mọi điểm chòm sao, tương đương Slicing vs ML và từ chối bit ngoài {0,1}.",
        "targets": ["Test/test_ofdm_modulation.py"],
    },
    "fft_frame": {
        "group_id": "fft_frame",
        "name": "2. FFT/IFFT & Cấu trúc khung OFDM",
        "description": "Kiểm tra vòng lặp phát–thu lý tưởng (BER=0, EVM < 1e-12), bảo toàn tổng số mẫu khung (1 preamble + N payload) và từ chối tham số sai.",
        "targets": [
            "Test/test_ofdm_chain.py::test_ideal_loopback_ber_zero",
            "Test/test_ofdm_chain.py::test_total_frame_sample_count",
            "Test/test_ofdm_chain.py::test_invalid_parameters_rejected",
        ],
    },
    "cp": {
        "group_id": "cp",
        "name": "3. Tiền tố vòng (CP) & Ràng buộc chống ISI",
        "description": "Kiểm tra xử lý an toàn CP=0 (không nhân đôi khối do lỗi cắt lát [-0:]), từ chối CP > Nfft và từ chối CP < max_delay khi không cho phép ISI.",
        "targets": [
            "Test/test_ofdm_chain.py::test_cp_zero_does_not_slice_whole_array",
            "Test/test_ofdm_channel.py::test_cp_too_short_raises_error",
        ],
    },
    "channel_noise": {
        "group_id": "channel_noise",
        "name": "4. Kênh FIR Rayleigh & Nhiễu AWGN",
        "description": "Kiểm chứng hệ thức Y[k] = H_true[k] * X[k] khi không nhiễu, phương sai nhiễu I/Q đối xứng trên complex64/complex128, và kỳ vọng PDP đồng đều của Rayleigh 8 tap.",
        "targets": ["Test/test_ofdm_channel.py"],
    },
    "ls_zf": {
        "group_id": "ls_zf",
        "name": "5. Ước lượng kênh LS từ Preamble & Cân bằng ZF",
        "description": "Kiểm tra ước lượng LS khôi phục H_true (NMSE < 1e-14 khi không nhiễu), cân bằng ZF giảm EVM ở SNR trung bình, và đảm bảo bộ thu không rò rỉ nhãn hay H_true.",
        "targets": ["Test/test_ofdm_estimation.py"],
    },
    "dataset_repro": {
        "group_id": "dataset_repro",
        "name": "6. Dữ liệu A/B/C, Chuẩn hóa RMS & Tái lập Seed",
        "description": "Kiểm tra đồng bộ 3 nhánh A/B/C từ cùng khung, chuẩn hóa RMS đưa công suất về 1.0, cô lập frame_id giữa train/val/test, tái lập theo seed và kiểm tra dữ liệu trung gian.",
        "targets": ["Test/test_ofdm_dataset.py"],
    },
}


# Metadata explaining physical test conditions and tolerances per test function name
TEST_FUNCTION_METADATA: Dict[str, Dict[str, str]] = {
    "test_constellation_theoretical_energy": {
        "title": "Chuẩn hóa năng lượng trung bình lý thuyết chòm sao",
        "condition": "Trung bình |s|^2 trên toàn bộ 2^b điểm chòm sao chuẩn ETSI TS 138 211",
        "tolerance": "|E[|s|^2] - 1.0| <= 1e-12",
        "group": "modulation",
    },
    "test_all_constellation_points_roundtrip": {
        "title": "Ánh xạ và giải ánh xạ khép vòng mọi điểm chòm sao (Slicing & ML)",
        "condition": "Khôi phục chính xác 100% chuỗi bit gốc cho mọi tổ hợp bit 0..2^b - 1",
        "tolerance": "Sai số bit = 0 (khớp tuyệt đối giữa Slicing và ML)",
        "group": "modulation",
    },
    "test_qpsk_exact_points": {
        "title": "Tọa độ và góc pha QPSK theo chuẩn ETSI TS 138 211",
        "condition": "00 -> (+1+1j)/sqrt(2), 01 -> (+1-1j)/sqrt(2), 10 -> (-1+1j)/sqrt(2), 11 -> (-1-1j)/sqrt(2)",
        "tolerance": "atol <= 1e-14",
        "group": "modulation",
    },
    "test_invalid_bit_length_raises": {
        "title": "Từ chối độ dài mảng bit không chia hết cho số bit/ký hiệu",
        "condition": "Truyền mảng bit lẻ vào bộ điều chế",
        "tolerance": "Ném ngoại lệ ValueError rõ ràng",
        "group": "modulation",
    },
    "test_non_binary_bits_rejected": {
        "title": "Từ chối giá trị bit ngoài {0, 1} (âm, >1, thập phân, NaN)",
        "condition": "Truyền mảng chứa -1, 2, 0.5 hoặc NaN vào modulate_bits",
        "tolerance": "Ném ngoại lệ ValueError",
        "group": "modulation",
    },
    "test_ber_and_evm_metrics": {
        "title": "Độ chính xác hàm tính BER và EVM_RMS",
        "condition": "Kiểm tra tỷ lệ lỗi bit và EVM trên tín hiệu mẫu xác định",
        "tolerance": "atol <= 1e-12",
        "group": "modulation",
    },
    "test_ideal_loopback_ber_zero": {
        "title": "Khép vòng phát–thu lý tưởng không kênh/nhiễu (IFFT -> CP -> Bỏ CP -> FFT)",
        "condition": "Quét QPSK/16QAM/64QAM × CP in {0,8,16} × N_sym in {1,2,4}",
        "tolerance": "BER = 0.0, EVM < 1e-12, sai số mẫu thời gian < 1e-14",
        "group": "fft_frame",
    },
    "test_cp_zero_does_not_slice_whole_array": {
        "title": "An toàn khi CP = 0 (tránh lỗi cắt lát [-0:] nhân đôi ký hiệu)",
        "condition": "ofdm_modulate_symbol với cp_length = 0",
        "tolerance": "Chiều dài ký hiệu đúng bằng Nfft (64 mẫu)",
        "group": "cp",
    },
    "test_total_frame_sample_count": {
        "title": "Bảo toàn kích thước khung phát và tách khung thu đầy đủ",
        "condition": "Khung gồm 1 preamble + N_payload ký hiệu, không mất ký hiệu cuối",
        "tolerance": "Chiều dài = (1 + N_payload) * (Nfft + CP)",
        "group": "fft_frame",
    },
    "test_invalid_parameters_rejected": {
        "title": "Từ chối tham số cấu hình và DSP không hợp lệ (CP > Nfft, FFT norm != ortho, khóa lạ)",
        "condition": "Kiểm tra biên Nfft <= 0, CP < 0, CP > Nfft, khóa lạ trong JSON",
        "tolerance": "Ném ngoại lệ ValueError cụ thể",
        "group": "fft_frame",
    },
    "test_fir_y_equals_h_times_x_deterministic": {
        "title": "Quan hệ vật lý miền tần số Y[k] = H_true[k] * X[k] qua kênh FIR đa đường",
        "condition": "Tích chập tuyến tính không nhiễu với CP=16 >= max_delay=7, H_true là FFT không chuẩn hóa của h",
        "tolerance": "max_k |Y[k] - H_true[k]*X[k]| < 1e-12",
        "group": "channel_noise",
    },
    "test_cp_too_short_raises_error": {
        "title": "Kiểm tra điều kiện CP >= num_taps - 1 khi không cho phép ISI",
        "condition": "Kênh Rayleigh 8 tap (max_delay=7) với CP=6 và allow_isi=False",
        "tolerance": "Từ chối cấu hình với ValueError",
        "group": "cp",
    },
    "test_awgn_noise_variance_and_snr": {
        "title": "Phương sai nhiễu AWGN đối xứng I/Q và SNR thực đo (complex64 & complex128)",
        "condition": "200.000 mẫu tại SNR danh định 10 dB (var(I) = var(Q) = 0.05)",
        "tolerance": "Sai số tương đối phương sai <= 3%, |SNR_measured - SNR_nominal| <= 0.1 dB",
        "group": "channel_noise",
    },
    "test_rayleigh_pdp_and_block_fading": {
        "title": "Phân bố công suất trễ (PDP) đồng đều và tính chất Block Fading của kênh Rayleigh",
        "condition": "3.000 hiện thực kênh 8 tap độc lập; E[|h_l|^2] = 1/8 = 0.125",
        "tolerance": "Sai số PDP mỗi tap <= 6%, tổng công suất kỳ vọng 1.0 ± 3%",
        "group": "channel_noise",
    },
    "test_noiseless_ls_estimation_and_equalization": {
        "title": "Ước lượng kênh LS từ preamble và cân bằng ZF khi không nhiễu",
        "condition": "H_hat = Y_preamble / X_preamble trên kênh Rayleigh 8 tap không nhiễu",
        "tolerance": "NMSE < 1e-14, BER_C = 0.0, EVM_C < 1e-12",
        "group": "ls_zf",
    },
    "test_receiver_api_has_no_label_or_oracle_leakage": {
        "title": "Độc lập thông tin tại máy thu (không nhận nhãn điều chế, bit phát hay H_true)",
        "condition": "Kiểm tra chữ ký hàm process_rx_frame và estimate_channel_ls",
        "tolerance": "Không có bất kỳ tham số oracle nào trong chữ ký bộ thu",
        "group": "ls_zf",
    },
    "test_equalization_reduces_dispersion_in_moderate_snr": {
        "title": "Cân bằng ZF cải thiện chất lượng chòm sao tại SNR trung bình (15 dB Rayleigh)",
        "condition": "So sánh EVM nhánh C (sau cân bằng) với EVM nhánh B (trước cân bằng)",
        "tolerance": "EVM_C < EVM_B",
        "group": "ls_zf",
    },
    "test_rms_normalization_properties": {
        "title": "Chuẩn hóa cửa sổ RMS bảo toàn tỷ lệ hình học I/Q và an toàn với cửa sổ 0",
        "condition": "z_norm = z / sqrt(mean(|z|^2) + eps), chia I và Q cho cùng hệ số vô hướng",
        "tolerance": "|mean(I^2 + Q^2) - 1.0| <= 1e-5, không sinh NaN/Inf khi z = 0",
        "group": "dataset_repro",
    },
    "test_dataset_synchronized_branches_and_shapes": {
        "title": "Đồng bộ 3 nhánh A/B/C, kích thước (N, 2, 128) và kiểu float32",
        "condition": "Kiểm tra toàn bộ mẫu sinh ra có công suất chuẩn hóa bằng 1.0 và hữu hạn",
        "tolerance": "Shape (N, 2, 128), dtype float32, RMS = 1.0 ± 1e-5",
        "group": "dataset_repro",
    },
    "test_train_val_test_split_disjointness": {
        "title": "Cô lập hoàn toàn tập Train / Validation / Test ở cấp độ frame_id",
        "condition": "Giao của các tập frame_id giữa train, val, test phải rỗng",
        "tolerance": "|Train ∩ Val| = |Train ∩ Test| = |Val ∩ Test| = 0",
        "group": "dataset_repro",
    },
    "test_seed_reproducibility": {
        "title": "Tính tái lập tuyệt đối theo Seed và độ nhạy khi đổi Seed",
        "condition": "Cùng seed = 2026 cho dữ liệu giống hệt từng bit; seed = 9999 cho dữ liệu khác",
        "tolerance": "Khớp bit-for-bit 100% khi cùng seed",
        "group": "dataset_repro",
    },
    "test_save_and_load_roundtrip": {
        "title": "Lưu và nạp lại dataset (.npz + _meta.json) bảo toàn toàn bộ mảng và metadata",
        "condition": "Kiểm tra roundtrip generate_dataset -> load_dataset",
        "tolerance": "Khớp 100% mọi mảng và metadata",
        "group": "dataset_repro",
    },
    "test_collect_diagnostics_does_not_alter_simulation_or_rng": {
        "title": "Thu thập dữ liệu chẩn đoán trung gian không làm đổi A/B/C hay luồng RNG",
        "condition": "So sánh 2 khung liên tiếp khi collect_diagnostics=False và True",
        "tolerance": "A, B, C, raw_A, raw_B, raw_C giống nhau từng bit ở cả 2 khung",
        "group": "dataset_repro",
    },
    "test_partition_splits_edge_cases_and_invalid_ratios": {
        "title": "Phân bổ số lượng mẫu split tổng đúng N và từ chối tỷ lệ không hợp lệ",
        "condition": "Kiểm tra quy tắc phần dư lớn nhất (Hamilton) với N nhỏ (N=3) và tỷ lệ âm",
        "tolerance": "Tổng số mẫu 3 split đúng bằng N, không có split âm",
        "group": "dataset_repro",
    },
    "test_load_dataset_rejects_corrupted_bundle": {
        "title": "Bộ nạp dataset từ chối tệp thiếu mảng hoặc sai schema",
        "condition": "Nạp tệp .npz không đủ khóa bắt buộc",
        "tolerance": "Ném ngoại lệ ValueError rõ ràng",
        "group": "dataset_repro",
    },
}


def list_test_groups_metadata() -> List[Dict[str, Any]]:
    """Return available test suite groups for UI selection."""
    return list(TEST_GROUPS.values())


def parse_junit_xml(xml_path: Path, group_id: str) -> Dict[str, Any]:
    """Parse JUnit XML generated by pytest into structured test case results."""
    if not xml_path.exists():
        return {
            "group_id": group_id,
            "total": 0,
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "duration_sec": 0.0,
            "cases": [],
        }

    tree = ET.parse(xml_path)
    root = tree.getroot()
    suites = root.findall("testsuite") if root.tag == "testsuites" else [root]

    cases: List[Dict[str, Any]] = []
    total = 0
    passed = 0
    failed = 0
    errors = 0
    skipped = 0
    total_time = 0.0

    for suite in suites:
        total_time += float(suite.attrib.get("time", 0.0))
        for tc in suite.findall("testcase"):
            total += 1
            raw_name = tc.attrib.get("name", "")
            classname = tc.attrib.get("classname", "")
            tc_time = float(tc.attrib.get("time", 0.0))
            base_func = raw_name.split("[")[0]
            param_part = raw_name[len(base_func) :] if "[" in raw_name else ""

            meta_info = TEST_FUNCTION_METADATA.get(
                base_func,
                {
                    "title": base_func,
                    "condition": f"Kiểm thử hàm {base_func} trong {classname}",
                    "tolerance": "Theo assert trong bài kiểm thử",
                    "group": group_id,
                },
            )

            failure_el = tc.find("failure")
            error_el = tc.find("error")
            skipped_el = tc.find("skipped")

            if failure_el is not None:
                status = "failed"
                failed += 1
                detail = (failure_el.attrib.get("message", "") + "\n" + (failure_el.text or "")).strip()
            elif error_el is not None:
                status = "error"
                errors += 1
                detail = (error_el.attrib.get("message", "") + "\n" + (error_el.text or "")).strip()
            elif skipped_el is not None:
                status = "skipped"
                skipped += 1
                detail = (skipped_el.attrib.get("message", "") or (skipped_el.text or "")).strip()
            else:
                status = "passed"
                passed += 1
                detail = None

            readable_title = meta_info["title"]
            if param_part:
                readable_title = f"{readable_title} {param_part}"

            cases.append({
                "test_id": f"{classname}::{raw_name}",
                "name": raw_name,
                "base_function": base_func,
                "parameters": param_part,
                "classname": classname,
                "group": meta_info["group"],
                "title": readable_title,
                "condition": meta_info["condition"],
                "tolerance": meta_info["tolerance"],
                "duration_sec": tc_time,
                "status": status,
                "error_detail": detail,
            })

    return {
        "group_id": group_id,
        "group_name": TEST_GROUPS.get(group_id, {}).get("name", group_id),
        "total": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "duration_sec": round(total_time, 4),
        "all_passed": (total > 0 and failed == 0 and errors == 0),
        "note": "Bộ kiểm thử tự động chạy bằng pytest trên các fixture xác định trong thư mục Test/, độc lập với cấu hình đang chỉnh tạm trên form Phòng thí nghiệm.",
        "cases": cases,
    }


def run_pytest_suite(
    group_id: str,
    artifact_dir: Path,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Execute pytest for the selected group, write JUnit XML & log artifacts, and return parsed report."""
    if group_id not in TEST_GROUPS:
        raise ValueError(f"Nhóm kiểm thử '{group_id}' không hợp lệ. Các nhóm hỗ trợ: {list(TEST_GROUPS.keys())}")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    junit_xml_path = artifact_dir / "junit_report.xml"
    stdout_log_path = artifact_dir / "pytest_output.log"

    runs_tmp = get_runs_dir() / "tmp"
    cache_dir = runs_tmp / "pytest_cache"
    basetemp_dir = runs_tmp / f"pytest_temp_{int(time.time() * 1000)}"

    targets = TEST_GROUPS[group_id]["targets"]
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        *targets,
        "-v",
        f"--junitxml={junit_xml_path}",
        "-o",
        f"cache_dir={cache_dir}",
        f"--basetemp={basetemp_dir}",
    ]

    env = os.environ.copy()
    existing_py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_py_path}" if existing_py_path else str(REPO_ROOT)

    start_t = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    output_lines: List[str] = []
    try:
        while True:
            if cancel_check is not None and cancel_check():
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise RuntimeError("Đã hủy chạy bộ kiểm thử pytest theo yêu cầu.")

            line = proc.stdout.readline() if proc.stdout else ""
            if line:
                output_lines.append(line)
            elif proc.poll() is not None:
                break
            else:
                time.sleep(0.05)

        if proc.stdout:
            rest = proc.stdout.read()
            if rest:
                output_lines.append(rest)
    finally:
        if proc.stdout:
            proc.stdout.close()

    elapsed = time.perf_counter() - start_t
    full_log = "".join(output_lines)
    stdout_log_path.write_text(full_log, encoding="utf-8")

    parsed = parse_junit_xml(junit_xml_path, group_id=group_id)
    parsed["exit_code"] = int(proc.returncode or 0)
    parsed["wall_time_sec"] = round(elapsed, 4)
    parsed["command_executed"] = cmd
    parsed["stdout_log"] = full_log
    parsed["junit_xml_path"] = str(junit_xml_path)
    parsed["stdout_log_path"] = str(stdout_log_path)

    return parsed
