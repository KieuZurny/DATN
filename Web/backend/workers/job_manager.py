"""
Bounded Background Job Worker & Lifecycle Manager (Section 4 & Section 7).

Executes heavy simulation, test suite, SNR sweep, and dataset generation tasks
in a bounded worker thread/process without blocking HTTP requests.
Supports real unit-based progress callbacks (never fake timers), safe cancellation,
and incomplete artifact marking on failure/cancellation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import json
import time
import traceback
from typing import Any, Dict
import uuid

from Web.backend.adapters.ofdm_adapter import (
    execute_snr_sweep,
    simulate_frame_with_full_diagnostics,
    validate_and_derive_config,
)
from Web.backend.paths import get_environment_info, get_runs_dir, get_cnn_runs_dir
from ofdm.project_paths import resolve_project_path, stored_project_path
from Web.backend.repositories.db import (
    get_connection,
    get_job,
    get_run,
    insert_job,
    insert_run,
    register_artifact,
    update_job,
    update_run,
    utc_now_iso,
)
from Web.backend.services.dataset_service import (
    generate_and_register_dataset,
    resolve_effective_snr_list,
    validate_and_import_dataset_from_path,
)
from Web.backend.services.pytest_service import run_pytest_suite
from Web.backend.services.run_service import (
    write_single_frame_artifacts,
    write_snr_sweep_artifacts,
)


SUPPORTED_JOB_TYPES = {
    "single_frame",
    "test_suite",
    "snr_sweep",
    "dataset_generate",
    "dataset_validate",
    "cnn_train",
    "cnn_evaluate",
    "cnn_benchmark",
}

class JobManager:
    """Manages job queueing, bounded worker execution, progress reporting, and cancellation."""

    def __init__(self, max_workers: int = 1) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ofdm_lab_worker")
        self._lock = threading.Lock()
        self._cancel_flags: Dict[str, threading.Event] = {}

    def is_cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            return bool(ev and ev.is_set())

    def request_cancel(self, job_id: str) -> Dict[str, Any]:
        """Request cancellation of a queued or running job."""
        job = get_job(job_id)
        if not job:
            raise ValueError(f"Không tìm thấy job với ID '{job_id}'.")

        status = job["status"]
        if status in {"succeeded", "failed", "cancelled", "interrupted"}:
            return job

        with self._lock:
            has_active_worker = job_id in self._cancel_flags
            if not has_active_worker:
                self._cancel_flags[job_id] = threading.Event()
            self._cancel_flags[job_id].set()

        if status == "queued" or not has_active_worker:
            now_str = utc_now_iso()
            update_job(
                job_id,
                {
                    "status": "cancelled",
                    "current_step": "Đã hủy theo yêu cầu người dùng.",
                    "finished_at": now_str,
                },
            )
            update_run(
                job["run_id"],
                {
                    "status": "cancelled",
                    "finished_at": now_str,
                },
            )
        else:
            update_job(
                job_id,
                {
                    "status": "cancelling",
                    "current_step": "Đang yêu cầu dừng tại ranh giới an toàn...",
                },
            )
            update_run(job["run_id"], {"status": "cancelling"})
        return get_job(job_id) or job

    def submit_job(self, job_type: str, request_payload: Dict[str, Any], sync: bool = False) -> Dict[str, Any]:
        """Validate job request, create `run` + `job` records in SQLite, and dispatch to worker."""
        if job_type not in SUPPORTED_JOB_TYPES:
            raise ValueError(
                f"Loại job '{job_type}' không hợp lệ. Các loại được hỗ trợ: {sorted(SUPPORTED_JOB_TYPES)}"
            )

        if job_type == 'cnn_train' and 'training_mode' not in request_payload and not any(
            key in request_payload for key in ('dataset_id', 'data_path', 'scenario_dataset_ids')
        ):
            request_payload = {**request_payload, 'training_mode':'dynamic'}
        if job_type == 'cnn_train' and request_payload.get('training_mode') == 'dynamic':
            from Cnn.ram_benchmark import request_config
            request_config(request_payload)

        # Pre-validate config if job requires OFDMConfig
        raw_cfg = request_payload.get("config")
        cfg_obj = None
        if job_type in {"single_frame", "snr_sweep", "dataset_generate"}:
            from Web.backend.services.test_npz_generator import validate_test_npz_config
            validator = validate_test_npz_config if job_type == 'dataset_generate' and request_payload.get('test_generator') else validate_and_derive_config
            ok, cfg_obj, _, errs = validator(raw_cfg or {})
            if not ok or cfg_obj is None:
                first_err = errs[0] if errs else {"field": "config", "reason": "Cấu hình không hợp lệ"}
                raise ValueError(f"Lỗi cấu hình tại '{first_err['field']}': {first_err['reason']}")

        job_id = f"job_{uuid.uuid4().hex[:10]}"
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        env_info = get_environment_info()

        title = self._build_run_title(job_type, request_payload, cfg_obj)
        eff_snrs = self._extract_effective_snrs(job_type, request_payload, cfg_obj)
        ch_type = request_payload.get("channel_type") or (
            cfg_obj.channel_types[0] if cfg_obj and cfg_obj.channel_types else None
        )

        run_record = {
            "run_id": run_id,
            "job_id": job_id,
            "run_type": job_type,
            "title": title,
            "status": "queued",
            "created_at": now,
            "config": cfg_obj.to_dict() if cfg_obj else (raw_cfg or {}),
            "effective_snr_list": eff_snrs,
            "seed": request_payload.get("seed_override") or (cfg_obj.seed if cfg_obj else None),
            "channel_type": ch_type,
            "modulations": request_payload.get("modulations") or (cfg_obj.modulations if cfg_obj else []),
            "branch": request_payload.get("branch"),
            "dataset_id": request_payload.get("dataset_id"),
            "code_version": env_info["code_version"],
            "environment": env_info,
            "metrics": {},
            "summary": {},
            "logs_text": f"[{now}] Đã tạo tác vụ {job_type} (run_id={run_id}, job_id={job_id}).\n",
        }
        insert_run(run_record)

        job_record = {
            "job_id": job_id,
            "run_id": run_id,
            "job_type": job_type,
            "status": "queued",
            "current_step": "Đang chờ worker xử lý...",
            "completed_units": None,
            "total_units": None,
            "progress_ratio": None,
            "request": request_payload,
            "created_at": now,
        }
        insert_job(job_record)

        with self._lock:
            self._cancel_flags[job_id] = threading.Event()

        if sync:
            self._execute_job_worker(job_id, run_id, job_type, request_payload)
        else:
            self._executor.submit(self._execute_job_worker, job_id, run_id, job_type, request_payload)

        return get_job(job_id) or job_record

    def _build_run_title(self, job_type: str, req: Dict[str, Any], cfg_obj: Any) -> str:
        if job_type == "single_frame":
            mod = req.get("mod_type", "16QAM")
            ch = req.get("channel_type", "rayleigh")
            snr = req.get("snr_db", 15.0)
            return f"Mô phỏng 1 khung: {mod} | {ch.upper()} | SNR={snr} dB"
        elif job_type == "test_suite":
            grp = req.get("group_id", "all")
            return f"Kiểm thử Pytest OFDM ({grp})"
        elif job_type == "snr_sweep":
            ch = req.get("channel_type", "rayleigh")
            nf = req.get("num_frames_per_point", 20)
            return f"Quét SNR ({ch.upper()}, {nf} khung/điểm)"
        elif job_type == "dataset_generate":
            name = req.get("dataset_name", "ofdm_dataset")
            mode = req.get("snr_mode", "demo")
            nf = req.get("num_frames_per_condition", 10)
            return f"Sinh Dataset '{name}' (SNR: {mode}, {nf} khung/tổ hợp)"
        elif job_type == "dataset_validate":
            return f"Kiểm định Dataset ({req.get('npz_path', 'dataset')})"
        elif job_type == "cnn_train":
            br = req.get("branches") or req.get("branch", "C")
            br_str = ", ".join(br) if isinstance(br, list) else str(br)
            return f"Huấn luyện CNN (Nhánh {br_str}, {req.get('epochs', 30)} vòng)"
        elif job_type == "cnn_evaluate":
            return f"Đánh giá CNN trên tập {req.get('split', 'test').upper()}"
        elif job_type == "cnn_benchmark":
            return "Đo độ trễ các checkpoint CNN trên CPU"
        return f"Tác vụ {job_type}"

    def _extract_effective_snrs(self, job_type: str, req: Dict[str, Any], cfg_obj: Any) -> list:
        if job_type == "single_frame":
            return [float(req.get("snr_db", 15.0))]
        elif job_type == "snr_sweep":
            return [float(x) for x in req.get("snr_list", cfg_obj.snr_db_range if cfg_obj else [0.0, 10.0, 20.0])]
        elif job_type == "dataset_generate" and cfg_obj is not None:
            mode = req.get("snr_mode", "demo")
            custom = req.get("custom_snr_list")
            try:
                return resolve_effective_snr_list(cfg_obj, snr_mode=mode, custom_snr_list=custom)
            except Exception:
                return []
        return []

    def _mark_artifacts_incomplete(self, run_id: str) -> None:
        with get_connection() as conn:
            conn.execute("UPDATE artifacts SET complete = 0 WHERE run_id = ?", (run_id,))
            conn.commit()

    def _execute_job_worker(self, job_id: str, run_id: str, job_type: str, req: Dict[str, Any]) -> None:
        started_iso = utc_now_iso()
        start_perf = time.perf_counter()

        if self.is_cancel_requested(job_id):
            self._finalize_cancelled(job_id, run_id, started_iso, start_perf, "Đã hủy trước khi bắt đầu.")
            return

        update_job(
            job_id,
            {
                "status": "running",
                "started_at": started_iso,
                "current_step": "Đang khởi chạy tác vụ...",
            },
        )
        update_run(run_id, {"status": "running", "started_at": started_iso})

        try:
            if job_type == "single_frame":
                self._run_single_frame_job(job_id, run_id, req)
            elif job_type == "test_suite":
                self._run_test_suite_job(job_id, run_id, req)
            elif job_type == "snr_sweep":
                self._run_snr_sweep_job(job_id, run_id, req)
            elif job_type == "dataset_generate":
                self._run_dataset_generate_job(job_id, run_id, req)
            elif job_type == "dataset_validate":
                self._run_dataset_validate_job(job_id, run_id, req)
            elif job_type == "cnn_train":
                self._run_cnn_train_job(job_id, run_id, req)
            elif job_type == "cnn_evaluate":
                self._run_cnn_evaluate_job(job_id, run_id, req)
            elif job_type == "cnn_benchmark":
                self._run_cnn_benchmark_job(job_id, run_id, req)

            if self.is_cancel_requested(job_id):
                self._finalize_cancelled(job_id, run_id, started_iso, start_perf, "Đã hủy tác vụ.")
                return

            finished_iso = utc_now_iso()
            duration = round(time.perf_counter() - start_perf, 4)
            # Only mark succeeded AFTER all artifacts and metadata are written (Section 7)
            update_run(
                run_id,
                {
                    "status": "succeeded",
                    "finished_at": finished_iso,
                    "duration_sec": duration,
                },
            )
            if job_type == "cnn_train" and (req.get("scenario_dataset_ids") or req.get('training_mode') == 'dynamic'):
                from Web.backend.services.cnn_records import refresh_best_cnn_runs
                refresh_best_cnn_runs()
            update_job(
                job_id,
                {
                    "status": "succeeded",
                    "current_step": "Hoàn tất thành công",
                    "finished_at": finished_iso,
                },
            )
        except Exception as exc:
            if self.is_cancel_requested(job_id) or "hủy" in str(exc).lower() or "cancelled" in str(exc).lower():
                self._finalize_cancelled(job_id, run_id, started_iso, start_perf, str(exc))
            else:
                finished_iso = utc_now_iso()
                duration = round(time.perf_counter() - start_perf, 4)
                err_msg = str(exc)
                tb_text = traceback.format_exc()
                self._mark_artifacts_incomplete(run_id)
                existing_run = get_run(run_id)
                prev_logs = existing_run["logs_text"] if existing_run else ""
                update_run(
                    run_id,
                    {
                        "status": "failed",
                        "finished_at": finished_iso,
                        "duration_sec": duration,
                        "error_text": err_msg,
                        "logs_text": f"{prev_logs}\n[{finished_iso}] LỖI: {err_msg}\n{tb_text}",
                    },
                )
                update_job(
                    job_id,
                    {
                        "status": "failed",
                        "current_step": "Thất bại",
                        "error_text": err_msg,
                        "finished_at": finished_iso,
                    },
                )
        finally:
            with self._lock:
                self._cancel_flags.pop(job_id, None)

    def _finalize_cancelled(
        self, job_id: str, run_id: str, started_iso: str, start_perf: float, reason: str
    ) -> None:
        finished_iso = utc_now_iso()
        duration = round(time.perf_counter() - start_perf, 4)
        self._mark_artifacts_incomplete(run_id)
        existing_run = get_run(run_id)
        prev_logs = existing_run["logs_text"] if existing_run else ""
        update_run(
            run_id,
            {
                "status": "cancelled",
                "finished_at": finished_iso,
                "duration_sec": duration,
                "error_text": reason,
                "logs_text": f"{prev_logs}\n[{finished_iso}] ĐÃ HỦY: {reason}\n",
            },
        )
        update_job(
            job_id,
            {
                "status": "cancelled",
                "current_step": "Đã hủy theo yêu cầu",
                "error_text": reason,
                "finished_at": finished_iso,
            },
        )

    def _run_single_frame_job(self, job_id: str, run_id: str, req: Dict[str, Any]) -> None:
        _, cfg_obj, _, _ = validate_and_derive_config(req.get("config", {}))
        assert cfg_obj is not None
        mod_type = req.get("mod_type", cfg_obj.modulations[0])
        channel_type = req.get("channel_type", cfg_obj.channel_types[0])
        snr_db = float(req.get("snr_db", 15.0))
        frame_id = int(req.get("frame_id", 1))
        seed_override = req.get("seed_override")

        update_job(
            job_id,
            {
                "current_step": f"Đang mô phỏng khung #{frame_id} ({mod_type}, {channel_type}, SNR={snr_db} dB)...",
                "completed_units": 0,
                "total_units": 1,
                "progress_ratio": 0.0,
            },
        )

        frame_payload, raw_arrays = simulate_frame_with_full_diagnostics(
            config=cfg_obj,
            mod_type=mod_type,
            channel_type=channel_type,
            snr_db=snr_db,
            frame_id=frame_id,
            seed_override=seed_override,
        )

        write_single_frame_artifacts(run_id, frame_payload, raw_arrays)

        meta = frame_payload["meta"]
        metrics = {
            "snr_nominal_db": meta["snr_nominal_db"],
            "snr_measured_db": meta["snr_measured_db"],
            "ber_c": meta["ber_C"],
            "evm_b": meta["evm_B"],
            "evm_c": meta["evm_C"],
            "channel_nmse": meta["channel_nmse"],
            "rms_a": meta["rms_A"],
            "rms_b": meta["rms_B"],
            "rms_c": meta["rms_C"],
            "bit_errors": frame_payload["branches"]["C"]["bit_errors"],
            "total_bits": frame_payload["branches"]["C"]["total_bits"],
            "total_frame_samples": frame_payload["time_domain"]["total_tx_samples"],
            "window_length": frame_payload["branches"]["window_length"],
        }
        log_msg = (
            f"Đã mô phỏng xong khung #{frame_id}: {mod_type}, kênh={channel_type}, SNR danh định={snr_db} dB, "
            f"SNR đo được={meta['snr_measured_db']:.2f} dB, NMSE={meta['channel_nmse']:.4e}, "
            f"EVM_B={meta['evm_B']:.4f}, EVM_C={meta['evm_C']:.4f}, BER_C={meta['ber_C']:.4f}."
        )
        update_run(
            run_id,
            {
                "metrics": metrics,
                "summary": frame_payload,
                "logs_text": log_msg,
            },
        )
        update_job(job_id, {"completed_units": 1, "total_units": 1, "progress_ratio": 1.0})

    def _run_test_suite_job(self, job_id: str, run_id: str, req: Dict[str, Any]) -> None:
        group_id = req.get("group_id", "all")
        # Per Section 7: pytest does not report per-test completion callbacks while running,
        # so progress_ratio stays None (indeterminate active status, no fake timer bar).
        update_job(
            job_id,
            {
                "current_step": f"Đang thực thi pytest cho nhóm '{group_id}' (xuất JUnit XML)...",
                "completed_units": None,
                "total_units": None,
                "progress_ratio": None,
            },
        )

        art_dir = get_runs_dir() / "artifacts" / run_id
        report = run_pytest_suite(
            group_id=group_id,
            artifact_dir=art_dir,
            cancel_check=lambda: self.is_cancel_requested(job_id),
        )

        xml_path = Path(report["junit_xml_path"])
        log_path = Path(report["stdout_log_path"])
        json_path = art_dir / "pytest_structured_report.json"
        from Web.backend.repositories.db import json_dumps_safe

        json_path.write_text(json_dumps_safe(report), encoding="utf-8")

        if xml_path.exists():
            register_artifact(
                artifact_id=f"art_{run_id}_xml",
                name="junit_report.xml",
                kind="xml",
                mime_type="application/xml",
                file_path=xml_path,
                run_id=run_id,
            )
        if log_path.exists():
            register_artifact(
                artifact_id=f"art_{run_id}_log",
                name="pytest_output.log",
                kind="log",
                mime_type="text/plain",
                file_path=log_path,
                run_id=run_id,
            )
        register_artifact(
            artifact_id=f"art_{run_id}_json",
            name="pytest_structured_report.json",
            kind="json",
            mime_type="application/json",
            file_path=json_path,
            run_id=run_id,
        )

        metrics = {
            "total": report["total"],
            "passed": report["passed"],
            "failed": report["failed"],
            "errors": report["errors"],
            "skipped": report["skipped"],
            "exit_code": report["exit_code"],
            "duration_sec": report["duration_sec"],
            "all_passed": report["all_passed"],
        }
        summary_without_huge_log = {k: v for k, v in report.items() if k != "stdout_log"}
        update_run(
            run_id,
            {
                "metrics": metrics,
                "summary": summary_without_huge_log,
                "logs_text": report.get("stdout_log", ""),
            },
        )
        update_job(
            job_id,
            {
                "completed_units": report["total"],
                "total_units": report["total"],
                "progress_ratio": 1.0,
            },
        )

    def _run_snr_sweep_job(self, job_id: str, run_id: str, req: Dict[str, Any]) -> None:
        _, cfg_obj, _, _ = validate_and_derive_config(req.get("config", {}))
        assert cfg_obj is not None
        snr_list = req.get("snr_list") or cfg_obj.snr_db_range
        modulations = req.get("modulations") or cfg_obj.modulations
        channel_type = req.get("channel_type") or cfg_obj.channel_types[0]
        num_frames = int(req.get("num_frames_per_point", 20))

        total_units = len(snr_list) * len(modulations) * num_frames
        update_job(
            job_id,
            {
                "current_step": f"Bắt đầu quét {len(snr_list)} mức SNR × {len(modulations)} điều chế × {num_frames} khung...",
                "completed_units": 0,
                "total_units": total_units,
                "progress_ratio": 0.0,
            },
        )

        def on_progress(done: int, total: int, step_msg: str) -> bool:
            if self.is_cancel_requested(job_id):
                return False
            update_job(
                job_id,
                {
                    "current_step": step_msg,
                    "completed_units": done,
                    "total_units": total,
                    "progress_ratio": round(done / total, 4) if total > 0 else 0.0,
                },
            )
            return True

        sweep_res = execute_snr_sweep(
            config=cfg_obj,
            snr_list=snr_list,
            modulations=modulations,
            channel_type=channel_type,
            num_frames_per_point=num_frames,
            progress_callback=on_progress,
        )

        write_snr_sweep_artifacts(run_id, sweep_res, cfg_obj.to_dict())

        rows = sweep_res.get("table_rows", [])
        metrics = {
            "total_frames_simulated": sweep_res["total_frames_simulated"],
            "num_frames_per_point": num_frames,
            "mean_ber_c": float(sum(r["ber_c"] for r in rows) / len(rows)) if rows else 0.0,
            "mean_evm_b": float(sum(r["evm_b_mean"] for r in rows) / len(rows)) if rows else 0.0,
            "mean_evm_c": float(sum(r["evm_c_mean"] for r in rows) / len(rows)) if rows else 0.0,
            "mean_channel_nmse": float(sum(r["channel_nmse_mean"] for r in rows) / len(rows)) if rows else 0.0,
        }
        log_lines = [
            f"Hoàn tất quét SNR trên kênh {channel_type.upper()} ({num_frames} khung/điểm, tổng {sweep_res['total_frames_simulated']} khung):",
        ]
        for r in rows:
            log_lines.append(
                f"  SNR={r['snr_nominal_db']:5.1f} dB | {r['modulation']:6s} | "
                f"BER_C={r['ber_c']:.5f} ({r['total_bit_errors']}/{r['total_bits_compared']} bit) | "
                f"EVM_B={r['evm_b_mean']:.4f} | EVM_C={r['evm_c_mean']:.4f} | NMSE={r['channel_nmse_mean']:.4e}"
            )
        update_run(
            run_id,
            {
                "metrics": metrics,
                "summary": sweep_res,
                "logs_text": "\n".join(log_lines),
            },
        )
        update_job(
            job_id,
            {
                "completed_units": total_units,
                "total_units": total_units,
                "progress_ratio": 1.0,
            },
        )

    def _run_dataset_generate_job(self, job_id: str, run_id: str, req: Dict[str, Any]) -> None:
        from Web.backend.services.test_npz_generator import validate_test_npz_config
        validator = validate_test_npz_config if req.get('test_generator') else validate_and_derive_config
        _, cfg_obj, _, _ = validator(req.get("config", {}))
        assert cfg_obj is not None
        dataset_name = req.get("dataset_name", "ofdm_dataset")
        num_frames = int(req.get("num_frames_per_condition", 10))
        snr_mode = req.get("snr_mode", "demo")
        custom_snrs = req.get("custom_snr_list")
        ch_types = req.get("channel_types") or cfg_obj.channel_types

        snr_list = resolve_effective_snr_list(cfg_obj, snr_mode=snr_mode, custom_snr_list=custom_snrs)
        total_samples = len(cfg_obj.modulations) * len(ch_types) * len(snr_list) * num_frames

        update_job(
            job_id,
            {
                "current_step": f"Đang sinh dataset '{dataset_name}' ({total_samples} khung)...",
                "completed_units": 0,
                "total_units": total_samples,
                "progress_ratio": 0.0,
            },
        )

        def on_ds_progress(done: int, total: int) -> bool:
            if self.is_cancel_requested(job_id):
                return False
            if done % 10 == 0 or done == total:
                update_job(
                    job_id,
                    {
                        "current_step": f"Đang sinh dữ liệu khung {done}/{total}...",
                        "completed_units": done,
                        "total_units": total,
                        "progress_ratio": round(done / total, 4) if total > 0 else 0.0,
                    },
                )
            return True

        ds_record = generate_and_register_dataset(
            config=cfg_obj,
            dataset_name=dataset_name,
            num_frames_per_condition=num_frames,
            snr_mode=snr_mode,
            custom_snr_list=custom_snrs,
            channel_types=ch_types,
            run_id=run_id,
            progress_callback=on_ds_progress,
        )

        summary = ds_record.get("summary", {})
        metrics = {
            "total_samples": ds_record["total_samples"],
            "window_length": ds_record["window_length"],
            "file_size_bytes": ds_record["file_size_bytes"],
            "mean_ber_c": summary.get("mean_ber_c"),
            "mean_channel_nmse": summary.get("mean_channel_nmse"),
            "train_samples": summary.get("split_counts", {}).get("train", 0),
            "val_samples": summary.get("split_counts", {}).get("val", 0),
            "test_samples": summary.get("split_counts", {}).get("test", 0),
        }
        update_run(
            run_id,
            {
                "dataset_id": ds_record["dataset_id"],
                "dataset_fingerprint": ds_record["fingerprint"],
                "effective_snr_list": snr_list,
                "metrics": metrics,
                "summary": ds_record,
                "logs_text": (
                    f"Đã sinh và xác thực thành công dataset '{ds_record['name']}' "
                    f"(ID: {ds_record['dataset_id']}, Fingerprint: {ds_record['fingerprint']}, "
                    f"Tổng mẫu N={ds_record['total_samples']})."
                ),
            },
        )
        update_job(
            job_id,
            {
                "completed_units": total_samples,
                "total_units": total_samples,
                "progress_ratio": 1.0,
            },
        )

    def _run_dataset_validate_job(self, job_id: str, run_id: str, req: Dict[str, Any]) -> None:
        npz_path = req.get("npz_path", "")
        name_override = req.get("dataset_name")
        update_job(
            job_id,
            {
                "current_step": f"Đang kiểm tra toàn vẹn dataset tại '{npz_path}'...",
                "completed_units": None,
                "total_units": None,
                "progress_ratio": None,
            },
        )
        ds_rec = validate_and_import_dataset_from_path(npz_path, name_override=name_override, run_id=run_id)
        update_run(
            run_id,
            {
                "dataset_id": ds_rec["dataset_id"],
                "dataset_fingerprint": ds_rec["fingerprint"],
                "metrics": {
                    "total_samples": ds_rec["total_samples"],
                    "window_length": ds_rec["window_length"],
                    "valid": True,
                },
                "summary": ds_rec,
                "logs_text": f"Dataset '{ds_rec['name']}' hợp lệ 100% theo hợp đồng dữ liệu.",
            },
        )

    def _run_cnn_train_job(self, job_id: str, run_id: str, req: Dict[str, Any]) -> None:
        if req.get('training_mode') == 'dynamic':
            self._run_cnn_ram_training(job_id, run_id, req)
            return
        if "scenario_dataset_ids" in req:
            self._run_cnn_scenario_training(job_id, run_id, req)
            return
        from Web.backend.adapters.cnn_adapter import PyTorchTrainerAdapter
        from Web.backend.adapters.cnn_contract import DatasetManifest, TrainConfig as WebTrainConfig
        from Web.backend.repositories.db import get_dataset_record, register_artifact
        from Web.backend.services.dataset_service import discover_repo_datasets
        from Web.backend.paths import REPO_ROOT

        dataset_id = req.get("dataset_id")
        npz_path = req.get("data_path")
        if not npz_path and dataset_id:
            ds_rec = get_dataset_record(dataset_id)
            if ds_rec:
                npz_path = ds_rec["npz_path"]
            else:
                raise ValueError(f"Dataset ID không tồn tại: {dataset_id}")

        if not npz_path:
            all_ds = discover_repo_datasets()
            if len(all_ds) == 1:
                npz_path = all_ds[0]["npz_path"]
                dataset_id = all_ds[0]["dataset_id"]
            elif all_ds:
                raise ValueError("Có nhiều bộ dữ liệu. Hãy chọn dataset_id cụ thể để huấn luyện CNN.")
            else:
                raise FileNotFoundError("Không tìm thấy bộ dữ liệu .npz nào để huấn luyện CNN.")
        npz_path = resolve_project_path(npz_path)

        raw_branches = req.get("branches")
        if not raw_branches:
            b_single = req.get("branch", "ALL")
            branches = ["A", "B", "C"] if b_single == "ALL" else [b_single]
        elif "ALL" in raw_branches:
            branches = ["A", "B", "C"]
        else:
            branches = list(raw_branches)

        epochs = int(req.get("epochs", 30))
        batch_size = int(req.get("batch_size", 64))
        lr = float(req.get("learning_rate", 0.001))
        weight_decay = float(req.get("weight_decay", 0.0))
        optimizer = str(req.get("optimizer", "adam"))
        device = str(req.get("device", "auto"))
        seed = int(req.get("seed", 2026))
        patience = int(req.get("patience", req.get("early_stopping_patience", 8)))

        train_cfg = WebTrainConfig(
            branch=branches[0] if len(branches) == 1 else "ALL",
            dataset_id=dataset_id or "",
            optimizer=optimizer,
            checkpoint_metric=str(req.get("checkpoint_metric", "val_loss")),
            learning_rate=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=epochs,
            seed=seed,
            device=device,
            early_stopping_patience=patience,
        )

        dummy_manifest = DatasetManifest(
            dataset_id=dataset_id or "dataset",
            fingerprint="",
            schema_version="1.0.0",
            modulations=["QPSK", "16QAM", "64QAM"],
            label_mapping={"QPSK": 0, "16QAM": 1, "64QAM": 2},
        )

        out_dir = get_cnn_runs_dir() / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        total_steps = len(branches) * epochs

        def on_progress(info: Dict[str, Any]) -> bool:
            if self.is_cancel_requested(job_id):
                return False
            br = info.get("branch", "")
            ep = info.get("epoch", 1)
            b_idx = branches.index(br) if br in branches else 0
            completed = b_idx * epochs + ep
            ratio = round(completed / max(1, total_steps), 4)
            tr_l = info.get("train_loss", 0.0)
            val_a = info.get("val_acc", 0.0) * 100.0
            update_job(
                job_id,
                {
                    "current_step": f"Nhánh {br} | Vòng lặp {ep}/{epochs} - Train Loss: {tr_l:.4f}, Val Acc: {val_a:.1f}%",
                    "completed_units": completed,
                    "total_units": total_steps,
                    "progress_ratio": ratio,
                },
            )
            return True

        update_job(
            job_id,
            {
                "current_step": f"Đang khởi động huấn luyện CNN trên các nhánh {branches}...",
                "completed_units": 0,
                "total_units": total_steps,
                "progress_ratio": 0.0,
            },
        )

        adapter = PyTorchTrainerAdapter()
        train_res = adapter.train(
            dataset_manifest=dummy_manifest,
            train_config=train_cfg,
            epoch_callback=on_progress,
            output_dir=out_dir,
            branches_override=branches,
            data_path=npz_path,
        )

        metrics_summary: Dict[str, Any] = {}
        for f in out_dir.rglob("*"):
            if f.is_file() and not f.name.endswith(".pyc"):
                art_id = f"art_cnn_{uuid.uuid4().hex[:10]}"
                mime = (
                    "application/json"
                    if f.suffix == ".json"
                    else ("image/png" if f.suffix == ".png" else ("text/csv" if f.suffix == ".csv" else "application/octet-stream"))
                )
                kind = (
                    "checkpoint"
                    if f.suffix == ".pt"
                    else ("figure" if f.suffix == ".png" else ("metrics" if f.suffix == ".json" else "data"))
                )
                register_artifact(
                    artifact_id=art_id,
                    name=f.name,
                    kind=kind,
                    mime_type=mime,
                    file_path=f,
                    run_id=run_id,
                )

        if train_res.get("status") == "cancelled":
            raise RuntimeError("Đã hủy huấn luyện CNN theo yêu cầu.")

        eval_info = train_res.get("evaluation", {})
        eval_results = eval_info.get("results", {})
        acc_vals, f1_vals = [], []
        for _, val_br in eval_results.items():
            b_name = val_br.get("branch")
            acc = val_br.get("overall_accuracy")
            mf1 = val_br.get("macro_f1")
            if b_name:
                metrics_summary[f"test_accuracy_{b_name}"] = acc
                metrics_summary[f"macro_f1_{b_name}"] = mf1
            if isinstance(acc, (int, float)):
                acc_vals.append(float(acc))
            if isinstance(mf1, (int, float)):
                f1_vals.append(float(mf1))
        if acc_vals:
            metrics_summary["accuracy"] = max(acc_vals)
        if f1_vals:
            metrics_summary["macro_f1"] = max(f1_vals)

        update_run(
            run_id,
            {
                "dataset_id": dataset_id,
                "branch": ", ".join(branches),
                "metrics": metrics_summary,
                "summary": {
                    "branches": branches,
                    "seed": seed,
                    "epochs": epochs,
                    "dataset_id": dataset_id,
                    "output_dir": stored_project_path(out_dir),
                    "evaluated_split": train_res.get("evaluated_split", "test"),
                },
                "logs_text": f"Huấn luyện thành công các nhánh {branches} ({epochs} epochs, seed {seed}).",
            },
        )
        update_job(
            job_id,
            {
                "completed_units": total_steps,
                "total_units": total_steps,
                "progress_ratio": 1.0,
                "current_step": "Hoàn tất huấn luyện và đánh giá CNN.",
            },
        )

    def _run_cnn_ram_training(self, job_id, run_id, req):
        from Cnn.ram_benchmark import request_config, _train_ram
        from Cnn.ram_state import active_lock
        from Cnn.config import TrainConfig
        dynamic, benchmark = request_config(req)
        branch = req.get('branch', 'ALL')
        if branch not in {'A', 'B', 'C', 'ALL'}:
            raise ValueError('Chọn nhánh A, B, C hoặc ALL')
        branches = list('ABC') if branch == 'ALL' else [branch]
        cfg = TrainConfig(branches=branches, training_seeds=[benchmark.train_seed],
            max_epochs=req.get('epochs',40), batch_size=dynamic.batch_size,
            learning_rate=req.get('learning_rate',.001), weight_decay=1e-4,
            patience=req.get('early_stopping_patience',12), device=req.get('device','auto'))
        output = get_cnn_runs_dir()/run_id
        def progress(info):
            if self.is_cancel_requested(job_id): return False
            index = branches.index(info['branch'])
            values = ' · '.join(f"G{i+1}: {info[f'{alias}_val_macro_f1']:.1%}" for i,alias in enumerate(['TH1','TH2','TH5']))
            update_job(job_id, {'current_step':f"Nhánh {info['branch']} ({index+1}/{len(branches)}) · Epoch {info['epoch']} (+{info.get('session_epoch',info['epoch'])}/{cfg.max_epochs}) · "
                f"Đã sinh & học {info['cumulative_train_frames']:,} khung (0 MB dữ liệu sóng trên đĩa · Tensor GPU {info['peak_vram_mb']:.1f} MiB) · "
                f"{values} · Thấp nhất: {info['val_macro_f1_worst']:.1%} (Best: ep {info['best_epoch']})",
                'completed_units':index*cfg.max_epochs+info.get('session_epoch',info['epoch']), 'total_units':len(branches)*cfg.max_epochs,
                'progress_ratio':.9*(index*cfg.max_epochs+info.get('session_epoch',info['epoch']))/(len(branches)*cfg.max_epochs)})
            return True
        try:
            update_job(job_id, {'current_step':'Đang sinh bộ Validation cố định trong RAM từ Validation Seed'})
            with active_lock(get_cnn_runs_dir()/'ram_active'):
                result = _train_ram(cfg, dynamic, benchmark, output, get_cnn_runs_dir()/'ram_active',progress_callback=progress,
                                   cancel_check=lambda:self.is_cancel_requested(job_id))
                if result['status'] != 'cancelled' and not self.is_cancel_requested(job_id):
                    self._evaluate_cnn_scenarios(job_id, run_id, output, output, device=cfg.device, progress_start=.9)
        finally:
            self._register_cnn_scenario_artifacts(run_id, output)

    def _run_cnn_scenario_training(self, job_id: str, run_id: str, req: Dict[str, Any]) -> None:
        from Cnn.config import TrainConfig
        from Cnn.scenario_experiment import SCENARIOS, train_scenarios
        from Web.backend.repositories.db import get_dataset_record

        dynamic = req.get('training_mode') == 'dynamic'
        if dynamic and not req.get('scenario_dataset_ids'):
            from Cnn.dynamic_training import fixed_benchmarks
            from Web.backend.services.dataset_service import validate_and_import_dataset_from_path
            fixed = fixed_benchmarks(get_cnn_runs_dir())
            req['scenario_dataset_ids'] = {name: validate_and_import_dataset_from_path(str(path))['dataset_id'] for name,path in fixed.items()}
        ids = req["scenario_dataset_ids"]
        if not isinstance(ids, dict) or set(ids) != set(SCENARIOS) or any(
            not isinstance(value, str) or not value for value in ids.values()
        ):
            raise ValueError("Hãy chọn đầy đủ dataset TH1, TH2 và TH5.")
        if len(set(ids.values())) != len(SCENARIOS):
            raise ValueError("Hãy chọn ba dataset khác nhau.")
        paths = {}
        for scenario, dataset_id in ids.items():
            record = get_dataset_record(dataset_id)
            if not record:
                raise ValueError(f"{scenario}: không tìm thấy dataset {dataset_id}.")
            paths[scenario] = record["npz_path"]
        branch = req.get("branch")
        if branch not in ("A", "B", "C", "ALL"):
            raise ValueError("Chọn nhánh A, B, C hoặc cả ba nhánh để huấn luyện.")
        branches = ["A", "B", "C"] if branch == "ALL" else [branch]
        if not dynamic and req.get("optimizer", "adam") != "adam":
            raise ValueError("Huấn luyện theo kịch bản dùng Adam.")

        cfg = TrainConfig(
            branches=branches, training_seeds=[req.get("seed", 2026)],
            max_epochs=req.get("epochs", 40 if dynamic else 50), batch_size=req.get("batch_size", 64),
            learning_rate=req.get("learning_rate", 0.001), device=req.get("device", "auto"),
            patience=req.get("early_stopping_patience", 8), weight_decay=1e-4 if dynamic else 0,
        )
        out_dir = get_cnn_runs_dir() / run_id

        def on_epoch(info):
            if self.is_cancel_requested(job_id):
                return False
            values = " · ".join(f"{key}: {info[f'{key}_val_macro_f1']:.1%}" for key in SCENARIOS)
            branch_index = branches.index(info["branch"])
            completed = branch_index * cfg.max_epochs + info["epoch"]
            total = len(branches) * cfg.max_epochs
            update_job(job_id, {
                "current_step": (
                    (f"[Sinh động] Đã học {info.get('total_generated_frames',0):,} khung · VRAM {info.get('peak_vram_mb',0):.1f} MB · " if dynamic else '') +
                    f"Nhánh {info['branch']} ({branch_index + 1}/{len(branches)}) · Epoch {info['epoch']} · {values} · "
                    f"Thấp nhất: {info['val_macro_f1_worst']:.1%} · Tốt nhất: epoch {info['best_epoch']}"
                ),
                "completed_units": completed, "total_units": total,
                "progress_ratio": 0.9 * completed / total,
            })
            return True

        try:
            if dynamic:
                from Cnn.dynamic_training import DynamicConfig, train_dynamic
                import torch
                defaults = {} if torch.cuda.is_available() else {'batch_size':64,'samples_per_epoch':6144}
                dyn = DynamicConfig(**{**defaults, **req.get('dynamic_config',{})})
                cfg.batch_size = dyn.batch_size
                result = train_dynamic(paths,cfg,dyn,out_dir,dataset_ids=ids,progress_callback=on_epoch,
                    cancel_check=lambda:self.is_cancel_requested(job_id))
            else:
                result = train_scenarios(paths, cfg, out_dir, dataset_ids=ids, progress_callback=on_epoch)
            if result["status"] == "cancelled":
                return
            self._evaluate_cnn_scenarios(job_id, run_id, out_dir, out_dir, device=cfg.device, progress_start=0.9)
        finally:
            self._register_cnn_scenario_artifacts(run_id, out_dir)

    def _register_cnn_scenario_artifacts(self, run_id: str, directory: Path) -> None:
        types = {
            ".pt": ("checkpoint", "application/octet-stream"),
            ".png": ("figure", "image/png"),
            ".csv": ("data", "text/csv"),
            ".json": ("metrics", "application/json"),
        }
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix in types:
                kind, mime = types[path.suffix]
                register_artifact(
                    artifact_id=f"art_cnn_{uuid.uuid4().hex[:10]}", name=path.relative_to(directory).as_posix(),
                    kind=kind, mime_type=mime, file_path=path, run_id=run_id,
                )

        manifest_path=directory/'scenario_manifest.json'
        if manifest_path.exists():
            manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
            if manifest.get('persistent'):
                for branch in manifest.get('branches',[]):
                    for filename in ('best.pt','latest.pt'):
                        path=get_cnn_runs_dir()/'ram_active'/f'branch_{branch}'/filename
                        if path.is_file():
                            register_artifact(artifact_id=f'art_cnn_{uuid.uuid4().hex[:10]}',
                                name=f'ram_active/branch_{branch}/{filename}',kind='checkpoint',
                                mime_type='application/octet-stream',file_path=path,run_id=run_id)

    def _evaluate_cnn_scenarios(self, job_id, run_id, source, output, *, device="auto", target_run_id=None,
                                progress_start=0.0):
        from Cnn.scenario_experiment import evaluate_scenarios

        def on_progress(completed, total):
            if self.is_cancel_requested(job_id):
                return False
            update_job(job_id, {
                "current_step": f"Đang đánh giá trên tập test ({completed}/{total})",
                "completed_units": completed, "total_units": total,
                "progress_ratio": progress_start + (1 - progress_start) * completed / total,
            })
            return True

        report = evaluate_scenarios(source, output_dir=output, device=device, progress_callback=on_progress)
        manifest_path=source/'scenario_manifest.json'
        if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')).get('persistent'):
            from Cnn.ram_state import atomic_save
            root=get_cnn_runs_dir()/'ram_active'
            current_path=root/'scenario_evaluation.json'
            previous=json.loads(current_path.read_text(encoding='utf-8')) if current_path.exists() else {}
            updated={(r['branch'],r['scenario'],r['seed']) for r in report['results']}
            combined={**report,'results':[r for r in previous.get('results',[]) if (r['branch'],r['scenario'],r['seed']) not in updated]+report['results']}
            atomic_save(combined,current_path,json_file=True)
        rows = report["results"]
        branches = sorted({row["branch"] for row in rows})
        flat_metrics: Dict[str, Any] = {}
        for row in rows:
            flat_metrics[f"{row['branch']}_{row['scenario']}_macro_f1"] = row["macro_f1"]
            flat_metrics[f"{row['branch']}_{row['scenario']}_accuracy"] = row["accuracy"]
        acc_vals, f1_vals = [], []
        for b in branches:
            b_rows = [row for row in rows if row["branch"] == b]
            mean_acc = round(sum(float(r["accuracy"]) for r in b_rows) / len(b_rows), 6)
            mean_f1 = round(sum(float(r["macro_f1"]) for r in b_rows) / len(b_rows), 6)
            worst_f1 = round(min(float(r["macro_f1"]) for r in b_rows), 6)
            flat_metrics[f"test_accuracy_{b}"] = mean_acc
            flat_metrics[f"macro_f1_{b}"] = mean_f1
            flat_metrics[f"worst_macro_f1_{b}"] = worst_f1
            acc_vals.append(mean_acc)
            f1_vals.append(mean_f1)
        if acc_vals:
            flat_metrics["accuracy"] = max(acc_vals)
        if f1_vals:
            flat_metrics["macro_f1"] = max(f1_vals)
        update_run(run_id, {
            "branch": ", ".join(branches),
            "metrics": flat_metrics,
            "summary": {
                "experiment": "three_scenarios", "branches": branches,
                "dataset_name": "RAM · G1 / G2 / G3" if report.get('benchmark_protocol') else "TH1 · TH2 · TH5",
                "storage": report.get('benchmark_protocol',{}).get('storage','dataset'),
                "benchmark_protocol": report.get('benchmark_protocol'),
                "scenario_dataset_ids": {key: value["dataset_id"] for key, value in report["scenario_datasets"].items()},
                "target_run_id": target_run_id, "output_dir": stored_project_path(output), "evaluated_split": "test",
            },
        })
        if target_run_id and target_run_id != run_id and get_run(target_run_id):
            update_run(target_run_id, {"metrics": flat_metrics})
        update_job(job_id, {"completed_units": len(rows), "total_units": len(rows), "progress_ratio": 1.0})

    def _run_cnn_benchmark_job(self, job_id: str, run_id: str, req: Dict[str, Any]) -> None:
        from Cnn.scenario_benchmark import benchmark_scenario_run
        from Web.backend.services.cnn_service import discover_cnn_runs, find_cnn_run_dir

        selections = req.get("selections")
        if not isinstance(selections, list) or not 1 <= len(selections) <= 3:
            raise ValueError("Chọn từ một đến ba checkpoint để đo độ trễ.")
        available = {r["run_id"] for r in discover_cnn_runs() if r["status"] == "succeeded"}
        grouped, seen = {}, set()
        for selection in selections:
            if not isinstance(selection, dict):
                raise ValueError("Checkpoint không hợp lệ.")
            target, branch, seed = selection.get("run_id"), selection.get("branch"), selection.get("training_seed")
            if target not in available or branch not in {"A", "B", "C"} or branch in seen or type(seed) is not int:
                raise ValueError("Mỗi nhánh chỉ được chọn một checkpoint đã huấn luyện thành công.")
            seen.add(branch)
            grouped.setdefault(target, []).append((branch, seed))
        offset, total = 0, len(selections) * 3
        for target, selected in grouped.items():
            directory = find_cnn_run_dir(target)
            if directory is None:
                raise FileNotFoundError("Không tìm thấy checkpoint để đo độ trễ.")

            def progress(completed, _):
                if self.is_cancel_requested(job_id):
                    return False
                update_job(job_id, {"current_step": f"Đo độ trễ CPU ({offset + completed}/{total})",
                    "completed_units": offset + completed, "total_units": total,
                    "progress_ratio": (offset + completed) / total})
                return True

            manifest_p = directory / "scenario_manifest.json"
            is_persistent = directory.name == "ram_active" or (
                manifest_p.is_file() and json.loads(manifest_p.read_text(encoding="utf-8")).get("persistent")
            )
            if is_persistent:
                from Cnn.ram_state import active_lock
                with active_lock(get_cnn_runs_dir() / "ram_active"):
                    benchmark_scenario_run(directory, selected, benchmark_id=job_id,
                        warmup=req.get("warmup", 10), runs=req.get("num_runs", 50), progress_callback=progress)
            else:
                benchmark_scenario_run(directory, selected, benchmark_id=job_id,
                    warmup=req.get("warmup", 10), runs=req.get("num_runs", 50), progress_callback=progress)
            offset += len(selected) * 3
            for owner in (run_id, target) if get_run(target) else (run_id,):
                for filename, mime in (("scenario_latency.json", "application/json"), ("scenario_latency.csv", "text/csv")):
                    register_artifact(artifact_id=f"art_{uuid.uuid4().hex[:10]}", name=filename, kind="metrics",
                        mime_type=mime, file_path=directory / filename, run_id=owner)
        update_run(run_id, {"summary": {"selections": selections, "device": "cpu", "batch_size": 1}})

    def _run_cnn_evaluate_job(self, job_id: str, run_id: str, req: Dict[str, Any]) -> None:
        from Cnn.evaluate import evaluate_run_directory
        from Web.backend.services.cnn_service import find_cnn_run_dir
        from Web.backend.repositories.db import get_dataset_record, register_artifact
        from Web.backend.paths import REPO_ROOT

        target_run_id = req.get("target_run_id") or req.get("run_id")
        r_dir = find_cnn_run_dir(target_run_id) if target_run_id else None
        if not r_dir:
            raise FileNotFoundError(f"Không tìm thấy thư mục lưu trữ cho lượt chạy '{target_run_id}'.")

        split = req.get("split", "test")
        if (r_dir / "scenario_manifest.json").is_file():
            if split != "test":
                raise ValueError("Đánh giá ba kịch bản dùng các tập test đã lưu.")
            is_persistent = r_dir.name == "ram_active" or json.loads(
                (r_dir / "scenario_manifest.json").read_text(encoding="utf-8")
            ).get("persistent")
            try:
                if is_persistent:
                    from Cnn.ram_state import active_lock
                    with active_lock(get_cnn_runs_dir() / "ram_active"):
                        self._evaluate_cnn_scenarios(job_id, run_id, r_dir, r_dir, target_run_id=target_run_id)
                else:
                    self._evaluate_cnn_scenarios(job_id, run_id, r_dir, r_dir, target_run_id=target_run_id)
            finally:
                self._register_cnn_scenario_artifacts(run_id, r_dir)
                if target_run_id and target_run_id != run_id and get_run(target_run_id):
                    for fname, kind, mime in (
                        ("scenario_evaluation.csv", "data", "text/csv"),
                        ("scenario_evaluation.json", "metrics", "application/json"),
                    ):
                        fpath = r_dir / fname
                        if fpath.is_file():
                            register_artifact(
                                artifact_id=f"art_{target_run_id}_{fname.replace('.', '_')}",
                                name=fname, kind=kind, mime_type=mime, file_path=fpath, run_id=target_run_id,
                            )
            return
        dataset_id = req.get("dataset_id")
        npz_path = req.get("data_path")
        if not npz_path and dataset_id:
            ds_rec = get_dataset_record(dataset_id)
            if ds_rec:
                npz_path = ds_rec["npz_path"]
            else:
                raise ValueError(f"Dataset ID không tồn tại: {dataset_id}")

        if not npz_path:
            dm_path = r_dir / "dataset_manifest.json"
            if dm_path.is_file():
                with open(dm_path, "r", encoding="utf-8") as f:
                    dm = json.load(f)
                    npz_path = dm.get("data_path")

        if not npz_path:
            raise ValueError("Lượt chạy chưa ghi dataset. Hãy chọn dataset_id hoặc data_path để đánh giá.")
        npz_path = resolve_project_path(npz_path)

        if not npz_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp dataset .npz để đánh giá: {npz_path}")

        update_job(
            job_id,
            {
                "current_step": f"Đang đánh giá mô hình trên tập '{split}'...",
                "completed_units": 0,
                "total_units": 1,
                "progress_ratio": 0.0,
            },
        )

        res = evaluate_run_directory(
            run_dir=r_dir,
            data_path=npz_path,
            split=split,
            device="auto",
        )

        for f in r_dir.rglob(f"*_{split}.*"):
            if f.is_file():
                art_id = f"art_eval_{uuid.uuid4().hex[:10]}"
                mime = "application/json" if f.suffix == ".json" else ("image/png" if f.suffix == ".png" else "text/csv")
                register_artifact(
                    artifact_id=art_id,
                    name=f.name,
                    kind="evaluation",
                    mime_type=mime,
                    file_path=f,
                    run_id=run_id,
                )

        eval_results = res.get("results", {})
        agg = res.get("aggregated", {})
        flat_metrics: Dict[str, Any] = {}
        acc_vals, f1_vals = [], []
        if isinstance(agg, dict) and agg:
            for b_name, b_agg in agg.items():
                acc = (b_agg.get("overall_accuracy") or {}).get("mean")
                mf1 = (b_agg.get("macro_f1") or {}).get("mean")
                flat_metrics[f"test_accuracy_{b_name}"] = acc
                flat_metrics[f"macro_f1_{b_name}"] = mf1
                if isinstance(acc, (int, float)):
                    acc_vals.append(float(acc))
                if isinstance(mf1, (int, float)):
                    f1_vals.append(float(mf1))
        else:
            for _, val_br in eval_results.items():
                if not isinstance(val_br, dict):
                    continue
                b_name = val_br.get("branch")
                acc = val_br.get("overall_accuracy")
                mf1 = val_br.get("macro_f1")
                if b_name:
                    flat_metrics[f"test_accuracy_{b_name}"] = acc
                    flat_metrics[f"macro_f1_{b_name}"] = mf1
                if isinstance(acc, (int, float)):
                    acc_vals.append(float(acc))
                if isinstance(mf1, (int, float)):
                    f1_vals.append(float(mf1))
        if acc_vals:
            flat_metrics["accuracy"] = max(acc_vals)
        if f1_vals:
            flat_metrics["macro_f1"] = max(f1_vals)

        evaluated_branches = sorted({
            val_br.get("branch")
            for val_br in eval_results.values()
            if isinstance(val_br, dict) and val_br.get("branch")
        })
        update_run(
            run_id,
            {
                "dataset_id": dataset_id,
                "branch": ", ".join(evaluated_branches) if evaluated_branches else req.get("branch"),
                "metrics": flat_metrics,
                "summary": {"target_run_id": target_run_id, "split": split, "branches": evaluated_branches},
                "logs_text": f"Đánh giá thành công lượt chạy '{target_run_id}' trên tập {split}.",
            },
        )
        update_job(
            job_id,
            {
                "completed_units": 1,
                "total_units": 1,
                "progress_ratio": 1.0,
                "current_step": f"Hoàn tất đánh giá trên tập {split}.",
            },
        )


# Singleton manager instance
job_manager = JobManager(max_workers=1)
