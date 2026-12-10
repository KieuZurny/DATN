"""
CNN Service for Web Interface (Section 2 & Section 3).

Provides:
- Discovery and full detail retrieval of CNN runs (database and shared `outputs/cnn/` store).
- Blind Receiver vs Traditional Receiver side-by-side comparison engine.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from Cnn.evaluate import load_model_checkpoint
from ofdm.config import OFDMConfig
from ofdm.dataset import load_dataset, simulate_single_frame
from ofdm.modulation import calculate_ber, demodulate_symbols
from Web.backend.paths import REPO_ROOT, get_runs_dir, get_cnn_runs_dir
from ofdm.project_paths import resolve_project_path, stored_project_path
from Web.backend.repositories.db import get_dataset_record, list_runs, list_dataset_records


def sanitize_val(v: Any) -> Any:
    """Ensure JSON serializability (no NaN or Inf)."""
    if v is None:
        return None
    if isinstance(v, (int, bool, str)):
        return v
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, 6)
    if isinstance(v, (list, tuple)):
        return [sanitize_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k): sanitize_val(x) for k, x in v.items()}
    if hasattr(v, "tolist"):
        return sanitize_val(v.tolist())
    return str(v)


def _cnn_search_roots() -> List[Path]:
    """Search the active CNN store; retain legacy locations outside isolated runtimes."""
    roots = [get_cnn_runs_dir()]
    if not os.environ.get("OFDM_WEB_RUNS_DIR") and not os.environ.get("OFDM_CNN_RUNS_DIR"):
        roots.extend([REPO_ROOT / "Cnn" / "runs", REPO_ROOT / "Web" / "runs" / "cnn"])
    return list(dict.fromkeys(path.resolve() for path in roots))


def _read_json_object(path: Path) -> Dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _run_dataset_identity(folder: Path) -> Tuple[Optional[str], str]:
    """Read recorded provenance, including older runs without a top-level manifest."""
    manifest = _read_json_object(folder / "dataset_manifest.json")
    digest = manifest.get("npz_sha256")
    if not digest:
        for metadata_path in sorted(folder.glob("branch_*/seed_*/run_metadata.json")):
            digest = _read_json_object(metadata_path).get("dataset_npz_sha256")
            if digest:
                break
    stored_data = manifest.get("data_path")
    if stored_data or digest or manifest.get("dataset_id"):
        for dataset in list_dataset_records():
            fingerprint = dataset.get("fingerprint", "")
            matches_digest = bool(digest and fingerprint and str(digest).startswith(fingerprint))
            matches_path = bool(stored_data and resolve_project_path(dataset["npz_path"]) == resolve_project_path(stored_data))
            if dataset["dataset_id"] == manifest.get("dataset_id") or matches_digest or matches_path:
                return dataset["dataset_id"], dataset["name"]
    name = manifest.get("dataset_name")
    if not name and stored_data:
        name = Path(stored_data).stem
    return manifest.get("dataset_id"), name or "Chưa xác định dataset"


def _training_resource_totals(folder: Path) -> Dict[str, Any]:
    """Aggregate executed frame counts across branches/seeds and maximum tensor memory."""
    try:
        entries = json.loads((folder / "training_summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        entries = []
    entries = [entry for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else []
    return {
        "total_generated_frames": sum(entry.get("total_generated_frames", 0) or 0 for entry in entries),
        "peak_vram_mb": max((entry.get("peak_vram_mb", 0) or 0 for entry in entries), default=0),
    }


def discover_cnn_runs() -> List[Dict[str, Any]]:
    """List database and CLI runs in the shared CNN store without duplicate entries."""
    runs_map: Dict[str, Dict[str, Any]] = {}
    for run in list_runs(run_type="cnn_train", limit=500).get("items", []):
        run_id = run["run_id"]
        dataset = get_dataset_record(run.get("dataset_id")) if run.get("dataset_id") else None
        runs_map[run_id] = {
            "run_id": run_id,
            "title": run.get("title", f"Huấn luyện CNN ({run_id})"),
            "status": run.get("status", "succeeded"),
            "created_at": run.get("created_at"),
            "duration_sec": run.get("duration_sec"),
            "branches": run.get("summary", {}).get("branches", ["A", "B", "C"]),
            "dataset_name": dataset["name"] if dataset else run.get("summary", {}).get("dataset_name", "Chưa xác định dataset"),
            "dataset_id": run.get("dataset_id"),
            "metrics": run.get("metrics", {}),
            "scenario_dataset_ids": run.get("summary", {}).get("scenario_dataset_ids"),
            "source": "database",
        }
    seen_folders = set()
    for base in _cnn_search_roots():
        if not base.is_dir():
            continue
        for folder in sorted(base.iterdir()):
            if not folder.is_dir() or folder.resolve() in seen_folders:
                continue
            seen_folders.add(folder.resolve())
            run_id = 'ram_active' if folder.name=='ram_active' else f"fs_cnn_{folder.name}"
            if folder.name in runs_map or run_id in runs_map:
                continue
            summary_file = folder / "training_summary.json"
            comparison = folder / "summary_comparison_test.csv"
            if not comparison.is_file():
                comparison = folder / "summary_comparison_val.csv"
            if not summary_file.is_file() and not comparison.is_file():
                continue
            summary = []
            if summary_file.is_file():
                try:
                    summary = json.loads(summary_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    pass
            cancelled = isinstance(summary, list) and any(
                isinstance(item, dict) and item.get("status") == "cancelled" for item in summary
            )
            branches, metrics = [], {}
            if comparison.is_file():
                with comparison.open(encoding="utf-8", newline="") as handle:
                    for row in csv.DictReader(handle):
                        branch = row.get("branch")
                        if branch:
                            branches.append(branch)
                            metrics[f"acc_{branch}"] = row.get("accuracy", "N/A")
                            metrics[f"f1_{branch}"] = row.get("macro_f1", "N/A")
            dataset_id, dataset_name = _run_dataset_identity(folder)
            scenario_sources = _read_json_object(folder / "scenario_manifest.json").get("scenario_datasets")
            if scenario_sources:
                branches = [entry["branch"] for entry in summary if isinstance(entry, dict) and entry.get("branch")]
                dataset_name = "TH1 · TH2 · TH5"
            runs_map[run_id] = {
                "run_id": run_id,
                "folder_name": folder.name,
                "title": "Bộ trọng số RAM hiện hành (A · B · C)" if folder.name == "ram_active" else f"Lượt chạy CNN CLI: {folder.name}",
                "status": "cancelled" if cancelled else "succeeded",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(folder.stat().st_ctime)),
                "duration_sec": None,
                "branches": sorted(set(branches)) or ["A", "B", "C"],
                "dataset_name": dataset_name,
                "dataset_id": dataset_id,
                "scenario_dataset_ids": {name: source.get("dataset_id") for name, source in scenario_sources.items()}
                if scenario_sources else None,
                "metrics": metrics,
                "source": "filesystem_cnn",
                "path": stored_project_path(folder),
            }
    for record in runs_map.values():
        folder=find_cnn_run_dir(record['run_id'])
        if folder:
            info=_read_json_object(folder/'scenario_manifest.json')
            stream=_read_json_object(folder/'dynamic_stream_manifest.json')
            record.update(training_mode=info.get('training_mode','dataset'),architecture=info.get('architecture'),dynamic_stream_manifest=stream or None)
            record.update(storage=info.get('storage','dataset'), benchmark_protocol=_read_json_object(folder/'seed_manifest.json') or None)
            if info.get('storage') == 'ram':
                record['dataset_name'] = 'RAM · G1 / G2 / G3'
            record.update(_training_resource_totals(folder))
    return sorted(runs_map.values(), key=lambda item: str(item.get("created_at", "")), reverse=True)


def find_cnn_run_dir(run_id: str) -> Optional[Path]:
    """Resolve shared/legacy directories while preserving existing fs_cnn IDs."""
    if not isinstance(run_id, str) or not run_id:
        return None
    folder_name = run_id[7:] if run_id.startswith("fs_cnn_") else run_id
    if folder_name in {".", ".."} or "/" in folder_name or "\\" in folder_name:
        return None
    for base in _cnn_search_roots():
        candidate = base / folder_name
        if candidate.is_dir():
            return candidate
    return None


def _load_cm_csv_pair(seed_dir: Path, suffix: str) -> Tuple[List[List[int]], List[List[Optional[float]]]]:
    """Safely load raw count and normalized (%) confusion matrices, preserving N/A cells as None."""
    cm_raw_path = seed_dir / f"confusion_matrix_raw_{suffix}.csv"
    cm_norm_path = seed_dir / f"confusion_matrix_norm_{suffix}.csv"
    cm_raw: List[List[int]] = []
    cm_norm: List[List[Optional[float]]] = []
    if cm_raw_path.is_file():
        with cm_raw_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                if row:
                    cm_raw.append([int(float(cell)) for cell in row])
    if cm_norm_path.is_file():
        with cm_norm_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                if not row:
                    continue
                parsed_row: List[Optional[float]] = []
                for cell in row:
                    token = cell.strip()
                    if not token or token.upper() == "N/A":
                        parsed_row.append(None)
                    else:
                        val = float(token)
                        parsed_row.append(round(val * 100.0, 2) if math.isfinite(val) else None)
                cm_norm.append(parsed_row)
    return cm_raw, cm_norm


def _derive_per_class_from_cm(cm_raw: List[List[int]], class_names: List[str]) -> Dict[str, Dict[str, Any]]:
    """Derive per-class precision, recall, F1, and support from a raw confusion matrix."""
    if not cm_raw or len(cm_raw) != len(class_names):
        return {}
    mat = np.asarray(cm_raw, dtype=int)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for k, cname in enumerate(class_names):
        tp = int(mat[k, k])
        support = int(mat[k, :].sum())
        pred_total = int(mat[:, k].sum())
        prec = float(tp / pred_total) if pred_total > 0 else 0.0
        rec = float(tp / support) if support > 0 else 0.0
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        out[cname] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support": support,
        }
    return out


def get_cnn_run_detail(run_id: str, training_seed: Optional[int] = None) -> Dict[str, Any]:
    """Load detailed history, metrics, and Plotly data for a CNN run."""
    run_dir = find_cnn_run_dir(run_id)
    if not run_dir:
        raise FileNotFoundError(f"Không tìm thấy thư mục lưu trữ cho lượt chạy '{run_id}'.")

    # Load effective config
    cfg_path = run_dir / "effective_config.json"
    effective_config = {}
    if cfg_path.is_file():
        with open(cfg_path, "r", encoding="utf-8") as f:
            effective_config = json.load(f)

    # Determine evaluated split
    split_name = "test"
    if not (run_dir / "summary_comparison_test.csv").is_file() and (run_dir / "summary_comparison_val.csv").is_file():
        split_name = "val"

    available_seeds = sorted({int(path.name[5:]) for path in run_dir.glob("branch_*/seed_*")
                              if path.is_dir() and path.name[5:].isdigit()})
    manifest=_read_json_object(run_dir/'scenario_manifest.json')
    if manifest.get('persistent'):
        available_seeds=[manifest['ram_benchmark_config']['train_seed']]
    if training_seed is not None and training_seed not in available_seeds:
        raise ValueError(f"Lượt chạy không có seed {training_seed}.")
    selected_seed = training_seed if training_seed is not None else (available_seeds[0] if available_seeds else None)

    # Branch details
    branch_details: Dict[str, Any] = {}
    snr_curves_overall: Dict[str, Dict[float, Optional[float]]] = {}
    snr_curves_awgn: Dict[str, Dict[float, Optional[float]]] = {}
    snr_curves_rayleigh: Dict[str, Dict[float, Optional[float]]] = {}

    class_names = ["QPSK", "16QAM", "64QAM"]

    for b in ["A", "B", "C"]:
        b_folder = run_dir / f"branch_{b}"
        if not b_folder.is_dir():
            continue
        if selected_seed is None:
            continue
        seed_dir = b_folder / f"seed_{selected_seed}"
        if run_dir.name=='ram_active': seed_dir=b_folder
        if not seed_dir.is_dir():
            continue

        # History
        hist_path = seed_dir / "history.json"
        history = []
        if hist_path.is_file():
            with open(hist_path, "r", encoding="utf-8") as f:
                history = json.load(f)

        # Metrics
        met_path = seed_dir / f"metrics_{split_name}.json"
        metrics_data = {}
        if met_path.is_file():
            with open(met_path, "r", encoding="utf-8") as f:
                metrics_data = json.load(f)

        # Confusion Matrix (overall + per channel)
        cm_raw, cm_norm = _load_cm_csv_pair(seed_dir, split_name)
        cm_by_channel: Dict[str, Dict[str, Any]] = {}
        known_channels = sorted(set((metrics_data.get("per_channel") or {}).keys()) | {"awgn", "rayleigh"})
        for ch_key in known_channels:
            safe_ch = "".join(c if (c.isalnum() or c in "_-") else "_" for c in str(ch_key))
            ch_raw, ch_norm = _load_cm_csv_pair(seed_dir, f"{split_name}_{safe_ch}")
            if ch_raw or ch_norm:
                cm_by_channel[str(ch_key)] = {"raw": ch_raw, "norm": ch_norm}

        # Metadata
        meta_run_path = seed_dir / "run_metadata.json"
        best_epoch = None
        best_val_loss = None
        best_val_acc = None
        best_validation_by_scenario = None
        rm = {}
        if meta_run_path.is_file():
            with open(meta_run_path, "r", encoding="utf-8") as f:
                rm = json.load(f)
                best_epoch = rm.get("best_epoch")
                best_val_loss = rm.get("best_val_loss")
                best_val_acc = rm.get("best_val_acc")
                best_validation_by_scenario = rm.get("best_validation_by_scenario")

        # Best checkpoint path
        ckpt_path = seed_dir / "best.pt"
        if manifest.get('persistent'):
            from Cnn.ram_state import checkpoint_for
            ckpt_path=checkpoint_for(run_dir,b,selected_seed)
        if ckpt_path.is_file():
            try:
                _, ckpt_dict = load_model_checkpoint(ckpt_path, device=torch.device("cpu"))
                class_names = ckpt_dict.get("class_mapping", class_names)
            except Exception:
                pass

        # Ensure per_class & per_class_by_channel exist even for legacy runs
        if not metrics_data.get("per_class") and cm_raw:
            metrics_data["per_class"] = _derive_per_class_from_cm(cm_raw, class_names)
        if not metrics_data.get("per_class_by_channel") and cm_by_channel:
            metrics_data["per_class_by_channel"] = {
                ch_k: _derive_per_class_from_cm(ch_v["raw"], class_names)
                for ch_k, ch_v in cm_by_channel.items()
                if ch_v.get("raw")
            }

        branch_details[b] = {
            "branch": b,
            "total_generated_frames":rm.get('total_generated_frames',0),
            "peak_vram_mb":rm.get('peak_vram_mb',0),
            "seed": selected_seed,
            "history": history,
            "best_epoch": best_epoch,
            "best_val_loss": sanitize_val(best_val_loss),
            "best_val_acc": sanitize_val(best_val_acc),
            "best_validation_by_scenario": best_validation_by_scenario,
            "metrics": sanitize_val(metrics_data),
            "confusion_matrix_raw": cm_raw,
            "confusion_matrix_norm": cm_norm,
            "confusion_matrices_by_channel": sanitize_val(cm_by_channel),
            "has_checkpoint": ckpt_path.is_file(),
            "checkpoint_size_bytes": ckpt_path.stat().st_size if ckpt_path.is_file() else 0,
        }

        # Collect curves
        per_snr = metrics_data.get("per_snr", {})
        snr_curves_overall[b] = {float(k): sanitize_val(v.get("accuracy")) for k, v in per_snr.items()}

        per_snr_ch = metrics_data.get("per_snr_channel", {})
        snr_curves_awgn[b] = {float(k): sanitize_val(v.get("accuracy")) for k, v in per_snr_ch.get("awgn", {}).items()}
        snr_curves_rayleigh[b] = {float(k): sanitize_val(v.get("accuracy")) for k, v in per_snr_ch.get("rayleigh", {}).items()}

    # List of artifacts
    artifacts = []
    for f in run_dir.rglob("*"):
        if f.is_file() and not f.name.endswith(".pyc"):
            artifacts.append({
                "name": f.name,
                "relative_path": str(f.relative_to(run_dir)),
                "size_bytes": f.stat().st_size,
            })

    seed_aggregate = _read_json_object(run_dir / f"summary_aggregate_{split_name}.json")
    latency_benchmark = _read_json_object(run_dir / f"latency_benchmark_{split_name}.json")

    scenario_evaluation = _read_json_object(run_dir / "scenario_evaluation.json")
    from Cnn.report_analysis import enrich_scenario_report
    scenario_evaluation = enrich_scenario_report(run_dir, scenario_evaluation)
    for row in scenario_evaluation.get("results", []):
        scenario, branch, seed = row.get("scenario"), row.get("branch"), row.get("seed")
        if scenario not in {"TH1", "TH2", "TH5"} or branch not in {"A", "B", "C"} or not isinstance(seed, int):
            continue
        if "confusion_matrices_by_channel" not in row:
            report_dir = run_dir / "test_by_scenario" / scenario / f"branch_{branch}" / f"seed_{seed}"
            row["confusion_matrices_by_channel"] = {}
            for channel in ("awgn", "rayleigh"):
                raw, _ = _load_cm_csv_pair(report_dir, f"test_{channel}")
                if raw:
                    row["confusion_matrices_by_channel"][channel] = raw
    dataset_id, dataset_name = _run_dataset_identity(run_dir)
    if _read_json_object(run_dir/'scenario_manifest.json').get('storage') == 'ram':
        dataset_name = 'RAM · G1 / G2 / G3'
    return {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "run_id": run_id,
        "run_dir": str(run_dir.resolve()),
        "available_seeds": available_seeds,
        "training_seed": selected_seed,
        "effective_config": effective_config,
        "split_evaluated": split_name,
        "class_names": class_names,
        "branch_details": branch_details,
        "scenario_evaluation": scenario_evaluation or None,
        'storage': _read_json_object(run_dir/'scenario_manifest.json').get('storage','dataset'),
        'benchmark_protocol': _read_json_object(run_dir/'seed_manifest.json') or None,
        'training_mode': _read_json_object(run_dir/'scenario_manifest.json').get('training_mode','dataset'),
        'architecture':_read_json_object(run_dir/'scenario_manifest.json').get('architecture'),
        'dynamic_stream_manifest':_read_json_object(run_dir/'dynamic_stream_manifest.json') or None,
        **_training_resource_totals(run_dir),
        "scenario_latency": _read_json_object(run_dir / "scenario_latency.json") or None,
        "seed_aggregate": sanitize_val(seed_aggregate) if seed_aggregate else None,
        "latency_benchmark": sanitize_val(latency_benchmark) if latency_benchmark else None,
        "comparative_curves": {
            "snr_curves_overall": snr_curves_overall,
            "snr_curves_awgn": snr_curves_awgn,
            "snr_curves_rayleigh": snr_curves_rayleigh,
            "random_baseline": round(1.0 / len(class_names), 4),
        },
        "artifacts": artifacts,
    }


def find_best_checkpoint_for_branch(branch: str = "C", run_id: Optional[str] = None,
                                    training_seed: Optional[int] = None) -> Tuple[Path, List[str]]:
    """Require an explicit seed when more than one checkpoint could be used."""
    if branch not in {"A", "B", "C"}:
        raise ValueError("Nhánh CNN không hợp lệ.")
    seed_glob = f"seed_{training_seed}" if training_seed is not None else "seed_*"
    if run_id:
        folder = find_cnn_run_dir(run_id)
        if folder and _read_json_object(folder/'scenario_manifest.json').get('persistent'):
            from Cnn.ram_state import checkpoint_for
            path=checkpoint_for(folder,branch,training_seed)
            if not path.is_file(): raise FileNotFoundError(f'Nhánh {branch} chưa có best.pt')
            return path, []
        candidates = sorted(folder.glob(f"branch_{branch}/{seed_glob}/best.pt")) if folder else []
    else:
        candidates = sorted({path for base in _cnn_search_roots()
                             for path in base.glob(f"*/branch_{branch}/{seed_glob}/best.pt")})
    if len(candidates) == 1:
        return candidates[0], []
    if len(candidates) > 1:
        raise ValueError("Có nhiều checkpoint. Hãy chọn lượt chạy và seed huấn luyện cụ thể.")
    raise FileNotFoundError(f"Không có checkpoint cho nhánh {branch}, lượt {run_id}, seed {training_seed}.")


def run_receiver_comparison(params: Dict[str, Any]) -> Dict[str, Any]:
    """Classify the actual input; measure BER only with matching transmitted bits."""
    source_mode = params.get("source_mode", "simulate")
    chosen_branch = (params.get("branch") or "C").upper()
    if source_mode not in {"simulate", "dataset"} or chosen_branch not in {"A", "B", "C"}:
        raise ValueError("Chế độ nguồn hoặc nhánh CNN không hợp lệ.")
    run_id = params.get("run_id")
    training_seed = params.get("training_seed")
    tx_bits = None
    raw_c = None
    reference_ber = None

    dataset_id = params.get("dataset_id")
    record = get_dataset_record(dataset_id) if dataset_id else None
    if dataset_id and not record:
        raise ValueError("Hãy chọn dataset_id hợp lệ.")
    if source_mode == "dataset":
        if not record:
            raise ValueError("Hãy chọn dataset_id hợp lệ để lấy khung so sánh.")
        arrays, metadata = load_dataset(resolve_project_path(record["npz_path"]), validate=True)
        actual_frame_id = int(1 if params.get("frame_id") is None else params["frame_id"])
        indices = np.flatnonzero(arrays["frame_ids"] == actual_frame_id)
        if not len(indices):
            raise ValueError(f"Dataset không có frame_id={actual_frame_id}.")
        index = int(indices[0])
        frame = metadata["frame_records"][index]
        mod_type = frame["mod_type"]
        channel_type = frame["channel_type"]
        snr_db = float(arrays["snrs"][index])
        seed = metadata.get("config", {}).get("seed")
        branch_tensors = {b: arrays[b][index] for b in ("A", "B", "C")}
        # NPZ has normalized inputs and recorded oracle diagnostics, not Tx bits.
        # Never generate a different frame and treat its bits as ground truth.
        complex_b = branch_tensors["B"][0] + 1j * branch_tensors["B"][1]
        complex_c = branch_tensors["C"][0] + 1j * branch_tensors["C"][1]
        evm_b, evm_c = frame.get("evm_B"), frame.get("evm_C")
        reference_ber = frame.get("ber_C")
    else:
        mod_type = params.get("mod_type") or "16QAM"
        channel_type = params.get("channel_type") or "rayleigh"
        snr_db = float(params.get("snr_db", 10.0))
        seed = int(params.get("seed", 2026))
        actual_frame_id = int(1 if params.get("frame_id") is None else params["frame_id"])
        if record:
            path = resolve_project_path(record["npz_path"])
            metadata = _read_json_object(path.with_name(f"{path.stem}_meta.json"))
            if not metadata.get("config"):
                raise ValueError("Dataset thiếu cấu hình OFDM để mô phỏng.")
            config = OFDMConfig.from_dict({**metadata["config"], "seed": seed}, strict=False)
            channels = metadata.get("effective_channel_types") or config.channel_types
            if channel_type not in channels:
                raise ValueError(f"Kịch bản đã chọn dùng kênh: {', '.join(channels)}.")
        else:
            config = OFDMConfig(seed=seed)
            if run_id:
                r_dir = find_cnn_run_dir(run_id)
                if r_dir:
                    scen_sources = _read_json_object(r_dir / "scenario_manifest.json").get("scenario_datasets", {})
                    if scen_sources:
                        first_src = scen_sources.get("TH1") or next(iter(scen_sources.values()), None)
                        if isinstance(first_src, dict) and first_src.get("config"):
                            config = OFDMConfig.from_dict({**first_src["config"], "seed": seed}, strict=False)
                    else:
                        manifest = _read_json_object(r_dir / "dataset_manifest.json")
                        stored_data = manifest.get("data_path")
                        if stored_data:
                            data_p = resolve_project_path(stored_data)
                            meta_obj = _read_json_object(data_p.with_name(f"{data_p.stem}_meta.json"))
                            if meta_obj.get("config"):
                                config = OFDMConfig.from_dict({**meta_obj["config"], "seed": seed}, strict=False)
        from Web.backend.services.cnn_simulation_config import simulation_config
        config = simulation_config(config,params)
        streams = np.random.SeedSequence(seed).spawn(4)
        simulation = simulate_single_frame(
            mod_type=mod_type, channel_type=channel_type, snr_db=snr_db,
            frame_id=actual_frame_id, config=config,
            bit_rng=np.random.default_rng(streams[0]),
            chan_rng=np.random.default_rng(streams[1]),
            noise_rng=np.random.default_rng(streams[2]), collect_diagnostics=True,
        )
        branch_tensors = {b: simulation[b] for b in ("A", "B", "C")}
        tx_bits = simulation["diagnostics"]["tx_bits"]
        raw_c = simulation["raw_C"]
        complex_b, complex_c = simulation["raw_B"], raw_c
        evm_b, evm_c = simulation["meta"]["evm_B"], simulation["meta"]["evm_C"]

    trad_mod = params.get("assumed_mod") or mod_type
    if trad_mod not in {"QPSK", "16QAM", "64QAM"}:
        raise ValueError("Điều chế giả định không hợp lệ.")

    def measured_ber(modulation: str) -> Optional[float]:
        if tx_bits is None or raw_c is None:
            return None
        received = demodulate_symbols(raw_c, mod_type=modulation)
        if len(received) != len(tx_bits):
            return None  # Different bits/symbol: no aligned bitstream comparison.
        return float(calculate_ber(tx_bits, received))

    trad_ber = measured_ber(trad_mod)
    if source_mode == "dataset" and trad_mod == mod_type:
        trad_ber = reference_ber

    branch_predictions: Dict[str, Any] = {}
    for branch in (chosen_branch,) if params.get("selected_only") else ("A", "B", "C"):
        try:
            checkpoint, _ = find_best_checkpoint_for_branch(branch, run_id, training_seed)
            model, checkpoint_data = load_model_checkpoint(checkpoint, device=torch.device("cpu"))
            classes = checkpoint_data.get("class_mapping")
            if not classes:
                raise ValueError("Checkpoint thiếu class_mapping.")
            sources = checkpoint_data.get("scenario_datasets")
            window = branch_tensors[branch].shape[-1]
            allowed_windows = (
                {source["window_length"] for source in sources.values()}
                if sources
                else ({checkpoint_data["L"]} if checkpoint_data.get("L") is not None else set())
            )
            if (checkpoint_data.get('fixed_length') or checkpoint_data.get('model_config',{}).get('architecture','legacy_cnn1d') == 'legacy_cnn1d') and allowed_windows and window not in allowed_windows:
                raise ValueError("Độ dài cửa sổ chưa có trong các dataset huấn luyện.")
            if record and list(metadata.get("modulations", [])) != classes:
                raise ValueError("Dataset có thứ tự nhãn khác checkpoint.")
            norm_info = checkpoint_data.get("norm_info")
            if isinstance(norm_info, dict):
                stored_eps = norm_info.get("epsilon")
                if stored_eps is None:
                    match = re.search(r"\+\s*([0-9.eE+-]+)\s*\)", norm_info.get("formula", ""))
                    stored_eps = float(match[1]) if match else None
                epsilon = metadata["config"]["norm_epsilon"] if record else config.norm_epsilon
                if stored_eps is not None and not np.isclose(float(stored_eps), float(epsilon), rtol=1e-12, atol=0):
                    raise ValueError("Chuẩn hóa RMS không khớp checkpoint.")
            tensor = torch.from_numpy(np.asarray(branch_tensors[branch])).float().unsqueeze(0)
            started = time.perf_counter()
            with torch.inference_mode():
                logits = model(tensor)
                if logits.shape != (1, len(classes)) or not torch.isfinite(logits).all():
                    raise ValueError("Logits không hợp lệ.")
                probabilities = F.softmax(logits, dim=-1).squeeze(0).numpy()
            duration = (time.perf_counter() - started) * 1000.0
            prediction = classes[int(np.argmax(probabilities))]
            branch_predictions[branch] = {
                "branch": branch, "predicted_mod": prediction,
                "confidence_pct": round(float(np.max(probabilities)) * 100.0, 2),
                "is_correct": prediction == mod_type,
                "probabilities": {name: float(probabilities[i]) for i, name in enumerate(classes)},
                "inference_time_ms": round(duration, 3),
                "training_seed": int(checkpoint.parent.name.removeprefix("seed_")) if checkpoint.parent.name.startswith('seed_') else checkpoint_data['training_seed'],
            }
        except Exception as exc:
            branch_predictions[branch] = {"branch": branch, "error": str(exc), "predicted_mod": "N/A", "is_correct": False}

    selected = branch_predictions[chosen_branch]
    if "error" in selected:
        raise ValueError(f"Không có kết quả CNN cho nhánh {chosen_branch}: {selected['error']}")
    prediction = selected["predicted_mod"]
    cnn_ber = measured_ber(prediction)
    if source_mode == "dataset":
        recovery = "Dataset không lưu bit phát; không tính BER sau CNN. BER tham chiếu lấy từ metadata khi biết đúng điều chế."
    elif cnn_ber is None:
        recovery = "Điều chế dự đoán tạo chuỗi bit khác độ dài; BER không được định nghĩa cho phép đối chiếu này."
    else:
        recovery = f"BER tính từ tín hiệu C trước chuẩn hóa và đúng bit phát của khung mô phỏng: {cnn_ber:.4e}."

    def scatter(values):
        return {"i": np.real(values).astype(float).tolist(), "q": np.imag(values).astype(float).tolist()}

    return {
        "frame_info": {"frame_id": actual_frame_id, "true_modulation": mod_type,
                       "channel_type": channel_type, "snr_db": snr_db, "seed": seed,
                       "source_mode": source_mode, "dataset_id": dataset_id,
                       "window_length": int(branch_tensors[chosen_branch].shape[-1])},
        "traditional_receiver": {
            "assumed_modulation": trad_mod, "is_assumed_correct": trad_mod == mod_type,
            "ber": sanitize_val(trad_ber),
            "evm_b_pct": sanitize_val(None if evm_b is None else float(evm_b) * 100),
            "evm_c_pct": sanitize_val(None if evm_c is None else float(evm_c) * 100),
            "constellation_B": scatter(complex_b), "constellation_C": scatter(complex_c),
            "note": "BER từ bit phát của mô phỏng." if source_mode == "simulate" else "BER tham chiếu trong metadata; chòm sao hiển thị sau chuẩn hóa.",
        },
        "cnn_receiver": {
            "evaluated_branch": chosen_branch, "predicted_modulation": prediction,
            "confidence_pct": selected["confidence_pct"], "is_correct": selected["is_correct"],
            "probabilities": selected["probabilities"], "branch_predictions": branch_predictions,
            "training_seed": selected["training_seed"], "ber_after_cnn": sanitize_val(cnn_ber),
            "bit_recovery_status": recovery, "inference_time_ms": selected["inference_time_ms"],
            "note": "CNN nhận dạng điều chế từ I/Q. Nhận dạng đúng không bảo đảm khôi phục bit không lỗi.",
        },
        "scientific_conclusion": "Đây là đối chiếu một khung. Accuracy phân loại và BER là hai phép đo khác nhau; cần đánh giá nhiều khung, SNR và kênh để kết luận về mô hình.",
    }
