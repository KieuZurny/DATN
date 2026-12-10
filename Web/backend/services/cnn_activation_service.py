"""Bounded, real forward-pass traces for the educational CNN viewer."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import torch

from Cnn.evaluate import load_model_checkpoint
from Cnn.config import TrainConfig
from ofdm.config import OFDMConfig
from ofdm.dataset import simulate_single_frame
from ofdm.project_paths import resolve_project_path, stored_project_path
from Web.backend.repositories.db import get_dataset_record
from Web.backend.services.cnn_service import find_best_checkpoint_for_branch
from Web.backend.services.dataset_service import _FRAME_DATASET_CACHE


def _indices(size: int, limit: int) -> list[int]:
    return np.linspace(0, size - 1, min(size, limit), dtype=int).tolist()


def _layer(key: str, title: str, tensor: torch.Tensor, description: str) -> dict:
    """Keep true shapes/statistics; only sample the display, never inference."""
    values = tensor.detach().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Lớp {title} sinh giá trị không hữu hạn.")
    matrix = values[0]
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    rows, columns = _indices(matrix.shape[0], 8), _indices(matrix.shape[1], 48)
    return {
        "key": key, "title": title, "shape": list(values.shape), "description": description,
        "channel_indices": rows, "position_indices": columns,
        "values": matrix[np.ix_(rows, columns)].astype(float).tolist(),
        "channel_strengths": np.mean(np.abs(matrix), axis=1)[rows].astype(float).tolist(),
        "min": float(values.min()), "max": float(values.max()),
        "mean": float(values.mean()), "zero_fraction": float(np.mean(values == 0)),
        "sampled": matrix.shape[0] > len(rows) or matrix.shape[1] > len(columns),
    }


def _trace_model(model, checkpoint_data: dict, sample: np.ndarray) -> dict:
    classes = checkpoint_data.get("class_mapping")
    if not isinstance(classes, list) or not classes or len(set(classes)) != len(classes):
        raise ValueError("Checkpoint thiếu mapping lớp hợp lệ.")
    sources = checkpoint_data.get("scenario_datasets")
    lengths = {source["window_length"] for source in sources.values()} if sources else {checkpoint_data.get("L")}
    if (checkpoint_data.get('fixed_length') or getattr(model,'architecture','legacy_cnn1d') == 'legacy_cnn1d') and sample.shape[-1] not in lengths:
        raise ValueError("Chiều dài cửa sổ không khớp checkpoint.")
    tensor = torch.from_numpy(np.array(sample, dtype=np.float32, copy=True)).unsqueeze(0)
    captured = {"input": tensor}
    handles = []
    is_res = getattr(model, "architecture", "legacy_cnn1d") == "multiscale_rescnn1d"
    if getattr(model,'architecture','') == 'se_rescnn1d':
        third = 'moment lệch bậc ba có dấu' if getattr(model,'moment_version','absolute') == 'signed' else 'moment tuyệt đối bậc ba'
        stages = [('conv1',model.relu1,'SE-ResBlock #1','128 kênh, kernel 1/5/3 giãn cách 8, SE attention.'),
                  ('conv2',model.relu2,'SE-ResBlock #2–#3','192 → 256 kênh, GroupNorm và GELU.'),
                  ('pool',model.flatten,'4-Moment Pool',f'Trung bình, độ lệch chuẩn, {third} và moment bậc bốn chuẩn hóa: 1024 chiều.'),
                  ('dense',model.dropout,'Dense + LayerNorm','128 chiều, Dropout tắt khi suy luận.'),
                  ('logits',model.fc2,'Logits','Ba điểm phân loại chưa qua Softmax.')]
    elif is_res:
        stages = [
            ("conv1", model.relu1, f"ResBlock #1 (k=1,{model.conv1_kernel})", f"Stem điểm I/Q kháng xung + nhánh phần dư đa tỷ lệ k=1 & k={model.conv1_kernel} ({model.conv1_channels} kênh, GroupNorm + GELU)."),
            ("conv2", model.relu2, f"ResBlock #2 (k=1,{model.conv2_kernel})", f"Khối phần dư đa tỷ lệ k=1 & k={model.conv2_kernel} ({model.conv2_channels} kênh, GroupNorm + GELU)."),
            ("pool", model.flatten, "Mean+Std Pool", f"Gộp đa moment toàn khung (Trung bình + Độ lệch chuẩn) dọc chiều L → vector {model.conv2_channels * 2} chiều."),
            ("dense", model.dropout, "Dense + LayerNorm", "Chiếu tuyến tính + LayerNorm + GELU; Dropout tắt trong chế độ suy luận (eval)."),
            ("logits", model.fc2, "Logits", "Điểm phân loại chưa qua Softmax; không phải xác suất."),
        ]
    else:
        stages = [
            ("conv1", model.relu1, "Conv1D + ReLU", f"{model.conv1.in_channels} → {model.conv1.out_channels} kênh; kernel {model.conv1.kernel_size[0]}"),
            ("conv2", model.relu2, "Conv1D + ReLU", f"{model.conv2.in_channels} → {model.conv2.out_channels} kênh; kernel {model.conv2.kernel_size[0]}"),
            ("pool", model.flatten, "AvgPool + Flatten", "Lấy trung bình theo chiều dài: (N, C, L) → (N, C, 1), sau đó Flatten thành (N, C)."),
            ("dense", model.dropout, "Dense + ReLU", "Dropout được tắt trong chế độ suy luận (eval)."),
            ("logits", model.fc2, "Logits", "Điểm phân loại chưa qua Softmax; không phải xác suất."),
        ]
    def capture(key):
        def hook(_module, _inputs, output):
            captured[key] = output.detach().clone()
        return hook
    was_training = model.training
    try:
        for key, module, _, _ in stages:
            handles.append(module.register_forward_hook(capture(key)))
        model.eval()
        started = time.perf_counter()
        with torch.inference_mode():
            logits = model(tensor)
            if logits.shape != (1, len(classes)) or not torch.isfinite(logits).all():
                raise ValueError("Đầu ra CNN không hợp lệ.")
            probabilities = torch.softmax(logits, dim=-1)
        duration = (time.perf_counter() - started) * 1000
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    layers = [_layer("input", "Đầu vào I/Q", tensor, "Tensor đã chuẩn hóa RMS; hàng 0 là I, hàng 1 là Q.")]
    layers += [_layer(key, title, captured[key], description) for key, _, title, description in stages]
    layers.append(_layer("softmax", "Softmax", probabilities, "Chuẩn hóa logits thành xác suất theo mapping lớp của checkpoint."))
    return {
        "layers": layers, "class_names": classes,
        "logits": logits[0].cpu().tolist(), "probabilities": probabilities[0].cpu().tolist(),
        "predicted_class": classes[int(probabilities.argmax(dim=1))],
        "inference_time_ms": round(duration, 3), "num_parameters": model.count_parameters(),
    }


def _architecture(length: int) -> list[dict]:
    """Baseline structure only: no random weights or fabricated activations."""
    stages = [
        ('input', 'I/Q', [1,2,length], 'I/Q chuẩn hóa RMS chung trên tín hiệu phức.'),
        ('conv1', 'SE-ResBlock #1', [1,128,length], 'Tích chập đa tỷ lệ và trọng số chú ý SE.'),
        ('conv2', 'SE-ResBlock #2–#3', [1,256,length], 'Mở rộng 192 rồi 256 kênh, GroupNorm và GELU.'),
        ('pool', '4-Moment Pool', [1,1024], 'Trung bình, độ lệch chuẩn, moment lệch bậc ba có dấu và moment bậc bốn chuẩn hóa.'),
        ('dense', 'Dense + LayerNorm', [1,128], 'Chiếu tuyến tính và chuẩn hóa LayerNorm.'),
        ('logits', 'Logits', [1,3], 'Ba điểm phân loại chưa chuẩn hóa thành xác suất.'),
        ('softmax', 'Softmax', [1,3], 'Cần checkpoint để tính xác suất từng lớp.'),
    ]
    return [{"key": key, "title": title, "shape": shape, "description": description,
             "channel_indices": [], "position_indices": [], "values": [], "channel_strengths": [],
             "min": None, "max": None, "mean": None, "zero_fraction": None, "sampled": False}
            for key, title, shape, description in stages]


def _training_history(path: Path) -> tuple[list, bool, str | None]:
    """Keep a broken/missing optional history from hiding a valid inference."""
    if not path.exists():
        return [], False, "Checkpoint không có history.json đi kèm."
    try:
        history = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(history, list):
            raise ValueError("history phải là danh sách")
        safe = []
        for row in history:
            if not isinstance(row, dict):
                continue
            cleaned = {key: row[key] for key in (
                           "epoch", "train_loss", "val_loss", "train_acc", "val_acc",
                           "TH1_val_macro_f1", "TH2_val_macro_f1", "TH5_val_macro_f1", "val_macro_f1_worst",
                       )
                       if isinstance(row.get(key), (int, float)) and not isinstance(row[key], bool) and math.isfinite(row[key])}
            if "epoch" in cleaned:
                safe.append(cleaned)
        indices = _indices(len(safe), 500) if safe else []
        return [safe[index] for index in indices], len(safe) > 500, None
    except (OSError, ValueError, TypeError) as exc:
        return [], False, f"Không đọc được lịch sử học: {exc}"


def build_activation_trace(params: dict[str, Any]) -> dict:
    if params["source_mode"] == "dataset":
        record = get_dataset_record(params.get("dataset_id"))
        if not record:
            raise ValueError("Hãy chọn bộ dữ liệu hợp lệ.")
        arrays, metadata = _FRAME_DATASET_CACHE.load(resolve_project_path(record["npz_path"]))
        indices = np.flatnonzero(arrays["frame_ids"] == params["frame_id"])
        if not len(indices):
            raise ValueError(f"Dataset không có frame_id={params['frame_id']}.")
        index = int(indices[0])
        frame = metadata["frame_records"][index]
        inputs = {branch: arrays[branch][index] for branch in ("A", "B", "C")}
        frame_info = {
            "source_mode": "dataset", "dataset_id": record["dataset_id"], "dataset_name": record["name"],
            "frame_id": int(arrays["frame_ids"][index]), "true_modulation": frame["mod_type"],
            "snr_db": float(arrays["snrs"][index]), "channel_type": frame["channel_type"],
            "seed": metadata["config"]["seed"], "split": metadata["split_mapping"][str(int(arrays["splits"][index]))],
        }
        epsilon = metadata["config"]["norm_epsilon"]
    else:
        record = get_dataset_record(params.get("dataset_id")) if params.get("dataset_id") else None
        if params.get("dataset_id") and not record:
            raise ValueError("Hãy chọn bộ dữ liệu hợp lệ để lấy cấu hình OFDM.")
        dataset_name = None
        if record:
            npz_p = resolve_project_path(record["npz_path"])
            meta_p = npz_p.with_name(f"{npz_p.stem}_meta.json")
            metadata = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
            meta_cfg = metadata.get("config") or record.get("config")
            if not meta_cfg:
                raise ValueError("Dataset thiếu cấu hình OFDM để mô phỏng.")
            config = OFDMConfig.from_dict({**meta_cfg, "seed": params["seed"]}, strict=False)
            channels = metadata.get("effective_channel_types") or config.channel_types
            if params["channel_type"] not in channels:
                raise ValueError(f"Kịch bản đã chọn dùng kênh: {', '.join(channels)}.")
            dataset_name = f"Khung mô phỏng ({record['name']})"
        else:
            config = OFDMConfig(seed=params["seed"])
            if params.get("run_id"):
                from Web.backend.services.cnn_service import find_cnn_run_dir
                r_dir = find_cnn_run_dir(params["run_id"])
                manifest_p = r_dir / "scenario_manifest.json" if r_dir else None
                if manifest_p and manifest_p.is_file():
                    scen_sources = json.loads(manifest_p.read_text(encoding="utf-8")).get("scenario_datasets", {})
                    allowed = {
                        src.get("window_length")
                        for src in scen_sources.values()
                        if isinstance(src, dict)
                    }
                    if allowed and config.payload_window_length not in allowed:
                        first_src = scen_sources.get("TH1") or next(iter(scen_sources.values()), None)
                        if isinstance(first_src, dict) and first_src.get("config"):
                            config = OFDMConfig.from_dict({**first_src["config"], "seed": params["seed"]}, strict=False)
                            dataset_name = f"Khung mô phỏng ({first_src.get('name', 'TH1')})"
        from Web.backend.services.cnn_simulation_config import simulation_config
        config = simulation_config(config,params)
        streams = np.random.SeedSequence(config.seed).spawn(4)
        simulation = simulate_single_frame(
            mod_type=params["mod_type"], channel_type=params["channel_type"], snr_db=params["snr_db"],
            frame_id=params["frame_id"], config=config, bit_rng=np.random.default_rng(streams[0]),
            chan_rng=np.random.default_rng(streams[1]), noise_rng=np.random.default_rng(streams[2]),
        )
        inputs = {branch: simulation[branch] for branch in ("A", "B", "C")}
        frame_info = {
            "source_mode": "simulate",
            "dataset_id": record["dataset_id"] if record else None,
            "dataset_name": dataset_name,
            "frame_id": params["frame_id"],
            "true_modulation": params["mod_type"],
            "snr_db": params["snr_db"],
            "channel_type": params["channel_type"],
            "seed": config.seed,
            "split": None,
        }
        epsilon = config.norm_epsilon
    input_views = {}
    for branch, sample in inputs.items():
        positions = _indices(sample.shape[-1], 256)
        input_views[branch] = {"shape": [1, *sample.shape], "positions": positions,
                              "i": sample[0, positions].astype(float).tolist(),
                              "q": sample[1, positions].astype(float).tolist(),
                              "sampled": len(positions) < sample.shape[-1]}
    base = {
        "frame_info": frame_info, "run_id": params.get("run_id"), "inputs": input_views,
        "mode": params["mode"], "architecture": _architecture(inputs["A"].shape[-1]),
        "display_note": "Kích hoạt lấy từ một lượt forward thật; hình lấy mẫu tối đa 8 kênh × 48 vị trí. Đường nối là luồng tensor, không phải trọng số. Hoạt ảnh phát lại kết quả đã tính, không phải train hay phép đo thời gian.",
    }
    if params["mode"] == "architecture":
        return {**base, "traces": {}, "errors": {}, "display_note": "Đang xem kiến trúc baseline và đầu vào thật. Chưa nạp trọng số, không có kích hoạt hoặc xác suất. Các đường nối chỉ minh họa luồng tensor."}
    if not params.get("run_id"):
        raise ValueError("Hãy chọn lượt train để suy luận hoặc dùng chế độ xem kiến trúc.")
    traces, errors = {}, {}
    branches = ("A", "B", "C") if params["branch"] == "ALL" else (params["branch"],)
    for branch in branches:
        try:
            path, _ = find_best_checkpoint_for_branch(branch, params["run_id"], params["training_seed"])
            model, checkpoint = load_model_checkpoint(path, device=torch.device("cpu"))
            if checkpoint.get("branch") != branch:
                raise ValueError("Nhánh ghi trong checkpoint không khớp nhánh được chọn.")
            actual_seed = int(path.parent.name[5:]) if path.parent.name.startswith('seed_') else checkpoint['training_seed']
            if params['training_seed'] is not None and actual_seed != params['training_seed']:
                raise ValueError('Seed checkpoint không khớp lựa chọn')
            if checkpoint.get("training_seed", actual_seed) != actual_seed:
                raise ValueError("Seed trong checkpoint không khớp thư mục.")
            norm = checkpoint.get("norm_info", {})
            if norm.get("type") != "window_rms_unit_energy":
                raise ValueError("Checkpoint không dùng chuẩn hóa RMS tương thích.")
            stored_epsilon = norm.get("epsilon")
            if stored_epsilon is None:
                match = re.search(r"\+\s*([0-9.eE+-]+)\s*\)", norm.get("formula", ""))
                stored_epsilon = float(match[1]) if match else None
            if not isinstance(stored_epsilon, (int, float)) or not math.isfinite(stored_epsilon) or not np.isclose(stored_epsilon, epsilon, rtol=1e-12, atol=0):
                raise ValueError("Epsilon chuẩn hóa không khớp checkpoint.")
            trace = _trace_model(model, checkpoint, inputs[branch])
            trace.update({"branch": branch, "training_seed": actual_seed,
                          "checkpoint": stored_project_path(path),
                          "best_epoch": checkpoint.get("best_epoch"),
                          "checkpoint_metric": checkpoint.get("checkpoint_metric"),
                          "is_correct": trace["predicted_class"] == frame_info["true_modulation"]})
            # History is recorded training evidence, never generated for this viewer.
            history, history_sampled, history_notice = _training_history(path.parent / "history.json")
            trace.update({"history": history, "history_sampled": history_sampled, "history_notice": history_notice})
            training_config = checkpoint.get("training_config", {})
            if not training_config:
                try:
                    training_config = json.loads((path.parents[2] / "effective_config.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    training_config = {}
            if not isinstance(training_config, dict):
                training_config = {}
            recorded_epochs = len(history) or checkpoint.get("best_epoch")
            max_epochs = training_config.get("max_epochs")
            # A short configured run is evidence of a smoke run, not a quality judgement.
            trace["is_smoke"] = isinstance(max_epochs, int) and max_epochs <= 2
            trace["recorded_epochs"] = recorded_epochs
            traces[branch] = trace
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            errors[branch] = str(exc)
    if not traces:
        raise ValueError("Không có checkpoint dùng được. " + "; ".join(f"{branch}: {error}" for branch, error in errors.items()))
    return {
        **base, "traces": traces, "errors": errors,
    }
