"""
Phase-2 CNN Extension Contracts (Section 9 of docs/specifications/ofdm_cnn_web_build_prompt.md).

Defines independent data structures and adapter interfaces so a future CNN training
and evaluation runner can be attached without rewriting the DSP library or Web UI:
1. DatasetManifest
2. TrainConfig
3. TrainerAdapter
4. ModelManifest
5. EvaluatorAdapter
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class DatasetManifest:
    """Contract describing a validated OFDM dataset ready for CNN consumption."""

    dataset_id: str
    fingerprint: str
    schema_version: str
    modulations: List[str]
    label_mapping: Dict[str, int]
    input_shape: Tuple[int, int] = (2, 128)
    dtype: str = "float32"
    iq_order: Tuple[str, str] = ("I", "Q")
    symbol_bin_order: str = "symbol_major_then_subcarrier_bin (m=0..M-1, k=0..Nfft-1)"
    normalization: str = "window_rms: z / sqrt(mean(|z|^2) + norm_epsilon)"
    norm_epsilon: float = 1e-12
    split_counts: Dict[str, int] = field(default_factory=lambda: {"train": 0, "val": 0, "test": 0})
    split_frame_ids: Dict[str, List[int]] = field(
        default_factory=lambda: {"train": [], "val": [], "test": []}
    )
    has_all_splits: bool = False
    has_all_classes: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["input_shape"] = list(self.input_shape)
        d["iq_order"] = list(self.iq_order)
        return d


@dataclass
class TrainConfig:
    """Independent configuration contract for CNN training (kept separate from OFDMConfig JSON)."""

    schema_version: str = "1.0.0"
    architecture: str = "custom_1d_cnn_baseline"
    architecture_version: str = "0.1.0-spec"
    is_custom_architecture: bool = True
    branch: str = "C"  # 'A', 'B', 'C', or 'ABC_fusion' (separate experiment)
    dataset_id: str = ""
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 30
    seed: int = 2026
    device: str = "auto"  # 'cpu', 'cuda', or 'auto'
    checkpoint_metric: str = "val_loss"  # selected strictly on validation split, never test
    early_stopping_patience: int = 8

    def validate(self) -> List[Dict[str, str]]:
        errors: List[Dict[str, str]] = []
        valid_branches = {"A", "B", "C", "ALL"}
        if self.branch not in valid_branches:
            errors.append({
                "field": "branch",
                "reason": f"Nhánh '{self.branch}' không hợp lệ.",
                "suggestion": "Chọn nhánh đơn ('A', 'B', 'C') hoặc cả 3 nhánh ('ALL').",
            })
        if self.optimizer != "adam":
            errors.append({
                "field": "optimizer",
                "reason": f"Optimizer '{self.optimizer}' không thuộc tập hỗ trợ.",
                "suggestion": "Bộ train hiện hỗ trợ Adam; chọn optimizer=adam.",
            })
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0 or self.learning_rate > 1.0:
            errors.append({
                "field": "learning_rate",
                "reason": f"learning_rate ({self.learning_rate}) phải nằm trong (0, 1].",
                "suggestion": "Đặt learning_rate = 0.001.",
            })
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            errors.append({
                "field": "batch_size",
                "reason": f"batch_size ({self.batch_size}) phải là số nguyên dương.",
                "suggestion": "Đặt batch_size = 64.",
            })
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs <= 0:
            errors.append({
                "field": "epochs",
                "reason": f"epochs ({self.epochs}) phải là số nguyên dương.",
                "suggestion": "Đặt epochs = 30.",
            })
        if self.checkpoint_metric != "val_loss":
            errors.append({
                "field": "checkpoint_metric",
                "reason": f"Tiêu chí chọn checkpoint '{self.checkpoint_metric}' không hợp lệ (tuyệt đối không dùng tập test).",
                "suggestion": "Bộ train chọn checkpoint bằng validation loss; chọn val_loss.",
            })
        return errors

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelManifest:
    """Contract describing a trained CNN checkpoint and its provenance."""

    model_id: str
    train_run_id: str
    dataset_id: str
    dataset_fingerprint: str
    architecture: str
    architecture_version: str
    is_custom_architecture: bool
    num_parameters: int
    branch: str
    input_shape: Tuple[int, int]
    axis_convention: str  # e.g., '(batch, 2, L) channels-first'
    label_mapping: Dict[str, int]
    preprocessing: Dict[str, Any]
    checkpoint_path: str
    checkpoint_sha256: str
    best_epoch: int
    selection_metric: str
    selection_metric_value: float
    created_at: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["input_shape"] = list(self.input_shape)
        return d


class TrainerAdapter(ABC):
    """Abstract interface for Phase-2 CNN training runners."""

    @abstractmethod
    def is_available(self) -> Tuple[bool, str]:
        """Return (supported, reason_message)."""

    @abstractmethod
    def train(
        self,
        dataset_manifest: DatasetManifest,
        train_config: TrainConfig,
        epoch_callback: Optional[Callable[[int, Dict[str, float]], bool]] = None,
    ) -> ModelManifest:
        """Execute training strictly on split=0 (train), validate on split=1 (val), and save checkpoint."""


class EvaluatorAdapter(ABC):
    """Abstract interface for Phase-2 CNN evaluation runners (no oracle feature leakage)."""

    @abstractmethod
    def is_available(self) -> Tuple[bool, str]:
        """Return (supported, reason_message)."""

    @abstractmethod
    def evaluate(
        self,
        model_manifest: ModelManifest,
        dataset_manifest: DatasetManifest,
        target_split: str = "test",
    ) -> Dict[str, Any]:
        """Evaluate compatible checkpoint on designated split without oracle leakage."""


def build_cnn_readiness_status(
    datasets: List[Dict[str, Any]],
    selected_dataset_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate real CNN readiness across dataset availability, splits, backend runner, and checkpoints."""
    from Web.backend.adapters.cnn_adapter import PyTorchTrainerAdapter, PyTorchEvaluatorAdapter
    from Web.backend.paths import REPO_ROOT, get_cnn_runs_dir

    trainer = PyTorchTrainerAdapter()
    evaluator = PyTorchEvaluatorAdapter()
    trainer_ok, trainer_reason = trainer.is_available()
    eval_ok, eval_reason = evaluator.is_available()

    target_ds = None
    if selected_dataset_id:
        for d in datasets:
            if d["dataset_id"] == selected_dataset_id:
                target_ds = d
                break
    elif datasets:
        target_ds = datasets[0]

    ds_verified = False
    splits_ready = False
    classes_ready = False
    manifest_dict = None
    split_counts = {"train": 0, "val": 0, "test": 0}
    class_counts: Dict[str, int] = {}

    if target_ds is not None:
        val_info = target_ds.get("validation", {})
        summary = target_ds.get("summary", {})
        ds_verified = bool(val_info.get("valid", False))
        split_counts = summary.get("split_counts", val_info.get("split_counts", {"train": 0, "val": 0, "test": 0}))
        class_counts = summary.get("class_counts", {})
        mods = target_ds.get("config", {}).get("modulations", ["QPSK", "16QAM", "64QAM"])

        splits_train_val_ready = int(split_counts.get("train", 0)) > 0 and int(split_counts.get("val", 0)) > 0
        splits_all_ready = splits_train_val_ready and int(split_counts.get("test", 0)) > 0
        classes_ready = len(mods) >= 2 and all(int(class_counts.get(m, 0)) > 0 for m in mods)

        manifest = DatasetManifest(
            dataset_id=target_ds["dataset_id"],
            fingerprint=target_ds["fingerprint"],
            schema_version=target_ds.get("schema_version", "1.0.0"),
            modulations=mods,
            label_mapping={m: i for i, m in enumerate(mods)},
            input_shape=(2, int(target_ds["window_length"])),
            dtype="float32",
            norm_epsilon=float(target_ds.get("config", {}).get("norm_epsilon", 1e-12)),
            split_counts=split_counts,
            has_all_splits=splits_all_ready,
            has_all_classes=classes_ready,
        )
        manifest_dict = manifest.to_dict()
    else:
        splits_train_val_ready = False
        splits_all_ready = False

    # Check the active shared CNN store (including isolated test overrides).
    checkpoints = sorted(get_cnn_runs_dir().glob("**/best.pt"))
    has_checkpoint = len(checkpoints) > 0
    checkpoint_detail = (
        f"Đã có {len(checkpoints)} checkpoint sẵn sàng (ví dụ: {checkpoints[0].name})."
        if has_checkpoint
        else "Chưa có checkpoint CNN đã huấn luyện."
    )

    test_count = int(split_counts.get("test", 0))
    test_detail_note = (
        f"Train={split_counts.get('train', 0)}, Val={split_counts.get('val', 0)}, Test={test_count} mẫu."
        if test_count > 0
        else f"Train={split_counts.get('train', 0)}, Val={split_counts.get('val', 0)}, Test=0 mẫu (Cảnh báo: Tập test rỗng! Hãy chọn dataset như cnn_smoke để chạy đánh giá trên Test)."
    )

    checklist = [
        {
            "key": "dataset_verified",
            "label": "Dataset đã kiểm tra hợp lệ (schema, shape (N,2,L), float32, finite)",
            "ready": ds_verified,
            "detail": (
                f"Đã xác thực dataset '{target_ds['name']}' ({target_ds['total_samples']} mẫu)."
                if ds_verified and target_ds
                else "Chưa có dataset hợp lệ được chọn. Hãy tạo hoặc nạp dataset ở mục Dữ liệu."
            ),
        },
        {
            "key": "splits_and_classes_ready",
            "label": "Đủ các tập Train / Validation / Test và đủ các lớp điều chế",
            "ready": bool(ds_verified and splits_train_val_ready and classes_ready),
            "detail": test_detail_note if target_ds else "Cần ít nhất 1 mẫu ở train/val và đủ các lớp điều chế.",
        },
        {
            "key": "cnn_trainer_backend",
            "label": "Backend huấn luyện CNN (PyTorchTrainerAdapter)",
            "ready": trainer_ok,
            "detail": trainer_reason,
        },
        {
            "key": "cnn_checkpoint",
            "label": "Checkpoint mô hình tương thích (ModelManifest)",
            "ready": has_checkpoint,
            "detail": checkpoint_detail,
        },
        {
            "key": "cnn_evaluator_backend",
            "label": "Backend suy luận & đánh giá CNN (PyTorchEvaluatorAdapter)",
            "ready": eval_ok,
            "detail": eval_reason,
        },
    ]

    return {
        "phase": "phase_2_cnn_active",
        "overall_can_train": bool(ds_verified and splits_train_val_ready and classes_ready and trainer_ok),
        "overall_can_evaluate": bool(has_checkpoint and eval_ok),
        "selected_dataset_id": target_ds["dataset_id"] if target_ds else None,
        "checklist": checklist,
        "dataset_manifest": manifest_dict,
        "default_train_config": TrainConfig(dataset_id=target_ds["dataset_id"] if target_ds else "").to_dict(),
        "contracts_documented": [
            {
                "name": "DatasetManifest",
                "description": "Định danh dataset, fingerprint SHA-256, ánh xạ nhãn số, shape (N,2,L) float32 I/Q, chuẩn hóa RMS và tập frame_id độc lập theo từng split.",
            },
            {
                "name": "TrainConfig",
                "description": "Cấu hình huấn luyện độc lập với JSON vật lý OFDM: kiến trúc, nhánh đơn A/B/C (hoặc thí nghiệm gộp riêng), optimizer, LR, batch size, epochs, seed, thiết bị và tiêu chí chọn checkpoint trên tập validation.",
            },
            {
                "name": "TrainerAdapter",
                "description": "Giao diện kiểm tra khả năng hỗ trợ, chạy/hủy huấn luyện, phát learning curves theo epoch và xuất checkpoint tốt nhất.",
            },
            {
                "name": "ModelManifest",
                "description": "Hồ sơ trọng số mô hình, số tham số, input shape, quy ước trục, preprocessing, class mapping và liên kết tới dataset/train run gốc.",
            },
            {
                "name": "EvaluatorAdapter",
                "description": "Nạp checkpoint tương thích và đánh giá trên tập chỉ định (không nhận H_true hay thông tin oracle làm feature); xuất confusion matrix (số đếm & chuẩn hóa theo hàng nhãn thật) và đường cong accuracy–SNR.",
            },
        ],
    }
