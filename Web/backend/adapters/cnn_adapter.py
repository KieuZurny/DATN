"""
PyTorch CNN Trainer and Evaluator Adapters for Web Module (Section 3).

Connects Web backend directly to the verified PyTorch CNN engine in `Cnn/`:
- `PyTorchTrainerAdapter`: Multi-branch/single-branch training, seed control, progress callbacks.
- `PyTorchEvaluatorAdapter`: Checkpoint evaluation on test/val splits without feature leakage.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

import numpy as np
import torch

from Cnn.config import TrainConfig as CnnTrainConfig
from Cnn.data import (
    compute_file_sha256,
    get_cnn_datasets,
    load_cnn_bundle,
)
from Cnn.evaluate import evaluate_run_directory, evaluate_single_checkpoint
from Cnn.model import CNN1D
from Cnn.train import resolve_device, set_seed, train_single_branch
from Web.backend.adapters.cnn_contract import (
    DatasetManifest,
    EvaluatorAdapter,
    ModelManifest,
    TrainConfig as WebTrainConfig,
    TrainerAdapter,
)
from Web.backend.paths import REPO_ROOT, get_cnn_runs_dir
from ofdm.project_paths import resolve_project_path, stored_project_path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_manifest_dataset(dataset_id: str) -> Path:
    """Resolve the requested registered dataset; never guess from directory order."""
    from Web.backend.repositories.db import get_dataset_record

    record = get_dataset_record(dataset_id) if dataset_id else None
    if not record:
        raise ValueError("Hãy chọn dataset cụ thể hoặc truyền data_path; không tự chọn file đầu tiên.")
    return resolve_project_path(record["npz_path"])


class PyTorchTrainerAdapter(TrainerAdapter):
    """Production PyTorch Trainer Adapter connecting to `Cnn/` engine."""

    def is_available(self) -> Tuple[bool, str]:
        try:
            cuda_str = "CUDA khả dụng" if torch.cuda.is_available() else "chạy trên CPU"
            return (
                True,
                f"Bộ huấn luyện PyTorch 1D CNN đã sẵn sàng (PyTorch {torch.__version__}, {cuda_str}).",
            )
        except Exception as exc:
            return False, f"Không thể khởi tạo PyTorch: {exc}"

    def train(
        self,
        dataset_manifest: DatasetManifest,
        train_config: WebTrainConfig,
        epoch_callback: Optional[Callable[[Dict[str, Any]], bool]] = None,
        output_dir: Optional[Path] = None,
        branches_override: Optional[List[str]] = None,
        data_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Execute training for specified branch(es) and save checkpoint(s)."""
        ok, msg = self.is_available()
        if not ok:
            raise RuntimeError(msg)

        errors = train_config.validate()
        if errors:
            raise ValueError(str(errors))

        # 1. Resolve dataset file path
        npz_p: Path
        if data_path:
            npz_p = resolve_project_path(data_path)
        else:
            npz_p = resolve_manifest_dataset(dataset_manifest.dataset_id)

        if not npz_p.is_file():
            raise FileNotFoundError(f"Tệp dữ liệu không tồn tại: {npz_p}")

        # 2. Setup output directory
        out_dir = resolve_project_path(output_dir) if output_dir is not None else (get_cnn_runs_dir() / f"run_{uuid.uuid4().hex[:10]}")
        out_dir.mkdir(parents=True, exist_ok=True)

        # 3. Build CNN Config
        branches = branches_override or ([train_config.branch] if train_config.branch != "ALL" else ["A", "B", "C"])
        cnn_cfg = CnnTrainConfig(
            learning_rate=float(train_config.learning_rate),
            weight_decay=float(train_config.weight_decay),
            batch_size=int(train_config.batch_size),
            max_epochs=int(train_config.epochs),
            patience=int(train_config.early_stopping_patience),
            branches=branches,
            training_seeds=[int(train_config.seed)],
            device=str(train_config.device),
        )
        cnn_cfg.to_json(out_dir / "effective_config.json")

        json_p = npz_p.with_name(f"{npz_p.stem}_meta.json")
        meta_info = {
            "npz_sha256": compute_file_sha256(npz_p),
            "json_sha256": compute_file_sha256(json_p) if json_p.is_file() else "N/A",
        }

        # 4. Load dataset and verify splits
        bundle = load_cnn_bundle(npz_p, validate=True)
        data_dict, meta, _ = bundle
        splits = data_dict["splits"]
        if np.sum(splits == 0) == 0:
            raise ValueError(f"Bộ dữ liệu {npz_p.name} không có mẫu huấn luyện (Train split rỗng)!")
        if np.sum(splits == 1) == 0:
            raise ValueError(f"Bộ dữ liệu {npz_p.name} không có mẫu kiểm định (Validation split rỗng)!")

        class_names = list(meta["modulations"])
        K = len(class_names)
        present_train = set(int(lbl) for lbl in np.unique(data_dict["labels"][splits == 0]))
        missing_train = [class_names[i] for i in range(K) if i not in present_train]
        if missing_train:
            raise ValueError(f"Tập Train thiếu các lớp điều chế: {missing_train}")
        meta_info["norm_epsilon"] = float(meta.get("config", {}).get("norm_epsilon", 1e-12))

        with open(out_dir / "dataset_manifest.json", "w", encoding="utf-8") as handle:
            json.dump({
                "dataset_id": dataset_manifest.dataset_id,
                "dataset_name": meta.get("dataset_name", npz_p.stem),
                "data_path": stored_project_path(npz_p),
                **meta_info,
                "class_mapping": class_names,
                "window_length": int(data_dict["A"].shape[2]),
                "split_frame_ids": {
                    name: data_dict["frame_ids"][splits == index].tolist()
                    for index, name in enumerate(["train", "val", "test"])
                },
            }, handle, indent=2)
        dev = resolve_device(cnn_cfg.device)

        branch_results: List[Dict[str, Any]] = []

        # 5. Shared initial weights per seed for fair branch comparison
        _ = set_seed(train_config.seed)
        base_model = CNN1D(
            architecture="multiscale_rescnn1d",
            num_classes=K,
            in_channels=2,
            conv1_channels=cnn_cfg.conv1_channels,
            conv1_kernel=cnn_cfg.conv1_kernel,
            conv2_channels=cnn_cfg.conv2_channels,
            conv2_kernel=cnn_cfg.conv2_kernel,
            fc1_units=cnn_cfg.fc1_units,
            dropout_rate=cnn_cfg.dropout_rate,
        )
        shared_init_weights = copy.deepcopy(base_model.state_dict())

        for b in branches:
            train_ds, val_ds, _, _ = get_cnn_datasets(npz_p, branch=b, validate=False, bundle=bundle)
            res = train_single_branch(
                branch=b,
                seed=train_config.seed,
                config=cnn_cfg,
                train_ds=train_ds,
                val_ds=val_ds,
                class_names=class_names,
                initial_state_dict=shared_init_weights,
                output_dir=out_dir,
                device=dev,
                metadata_info=meta_info,
                progress_callback=epoch_callback,
            )
            branch_results.append(res)
            if res["status"] == "cancelled":
                break

        # Write summary
        summary_path = out_dir / "training_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump([{**item, **({"checkpoint_path": stored_project_path(item["checkpoint_path"])}
                                     if item.get("checkpoint_path") else {})}
                       for item in branch_results], f, indent=2)

        if branch_results[-1]["status"] == "cancelled":
            return {
                "status": "cancelled",
                "output_dir": str(out_dir),
                "branches": branches,
                "seed": train_config.seed,
                "branch_results": branch_results,
                "evaluation": {},
                "evaluated_split": None,
            }

        # 6. Automatic evaluation on validation (and test if available)
        eval_split = "test" if np.sum(splits == 2) > 0 else "val"
        eval_res = evaluate_run_directory(
            run_dir=out_dir,
            data_path=npz_p,
            split=eval_split,
            device=cnn_cfg.device,
        )

        return {
            "status": "succeeded",
            "output_dir": str(out_dir),
            "branches": branches,
            "seed": train_config.seed,
            "branch_results": branch_results,
            "evaluation": eval_res,
            "evaluated_split": eval_split,
        }


class PyTorchEvaluatorAdapter(EvaluatorAdapter):
    """Production PyTorch Evaluator Adapter connecting to `Cnn.evaluate`."""

    def is_available(self) -> Tuple[bool, str]:
        try:
            return (True, "Bộ đánh giá PyTorch 1D CNN đã sẵn sàng.")
        except Exception as exc:
            return False, str(exc)

    def evaluate(
        self,
        model_manifest: ModelManifest,
        dataset_manifest: DatasetManifest,
        target_split: str = "test",
        data_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Evaluate checkpoint on specified split."""
        ckpt_path = resolve_project_path(model_manifest.checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint không tồn tại: {ckpt_path}")

        npz_p: Path
        if data_path:
            npz_p = resolve_project_path(data_path)
        else:
            npz_p = resolve_manifest_dataset(dataset_manifest.dataset_id)

        return evaluate_single_checkpoint(
            checkpoint_path=ckpt_path,
            data_path=npz_p,
            split=target_split,
            device="auto",
        )
