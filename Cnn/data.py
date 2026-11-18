"""
Data Loading, PyTorch Dataset, and Inspection Module for CNN.

Provides:
- OFDMDataset PyTorch wrapper preserving tensor shapes (N, 2, L), labels, frame IDs, SNRs, and channel types.
- Strict data contract verification: class mapping from metadata, split disjointness, group isolation.
- DataLoader construction with controlled seeds and drop_last=False.
- Comprehensive `inspect_dataset` utility.

References:
- docs/specifications/cnn_build_prompt.md (Sections 2, 3)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ofdm.dataset import load_dataset
from ofdm.project_paths import resolve_project_path
from Cnn.config import VALID_BRANCHES


SPLIT_STR_TO_INT = {"train": 0, "val": 1, "test": 2}
SPLIT_INT_TO_STR = {0: "train", 1: "val", 2: "test"}

# A bundle returned by load_cnn_bundle; reuse it within a single operation.
CNNBundle = Tuple[Dict[str, np.ndarray], Dict[str, Any], List[str]]


def validate_class_names(class_names: Sequence[str]) -> List[str]:
    """Validate an ordered, unambiguous class-index mapping."""
    if isinstance(class_names, (str, bytes)):
        raise ValueError("class_names must be a sequence of distinct non-empty names")
    names = list(class_names)
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("class_names must contain non-empty string names")
    if len(set(names)) != len(names):
        raise ValueError("class_names must not contain duplicate names")
    return names


class OFDMDataset(Dataset):
    """PyTorch Dataset wrapping OFDM I/Q tensors of shape (N, 2, L)."""

    def __init__(
        self,
        tensors: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor,
        frame_ids: np.ndarray | Sequence[int],
        snrs: np.ndarray | Sequence[float],
        channel_types: List[str] | Sequence[str],
        branch: str,
        class_names: List[str],
    ) -> None:
        if branch not in VALID_BRANCHES:
            raise ValueError(f"Invalid branch '{branch}', must be one of {sorted(VALID_BRANCHES)}")
        class_names = validate_class_names(class_names)

        # Convert to torch.FloatTensor (N, 2, L)
        if isinstance(tensors, np.ndarray):
            if np.iscomplexobj(tensors):
                raise ValueError("I/Q tensors must be real arrays with two separate channels")
            t_tensor = torch.from_numpy(tensors).float()
        elif isinstance(tensors, torch.Tensor):
            if torch.is_complex(tensors):
                raise ValueError("I/Q tensors must be real tensors with two separate channels")
            t_tensor = tensors.float()
        else:
            raise TypeError(f"Unsupported tensors type: {type(tensors)}")

        if t_tensor.ndim != 3 or t_tensor.shape[1] != 2 or t_tensor.shape[2] <= 0:
            raise ValueError(f"Tensor shape must be (N, 2, L), got {tuple(t_tensor.shape)}")
        if not torch.all(torch.isfinite(t_tensor)):
            raise ValueError(f"Branch {branch} tensor contains non-finite values (NaN or Inf)")

        # Convert labels to torch.LongTensor (N,)
        if isinstance(labels, np.ndarray):
            if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
                raise ValueError("labels must be a 1D integer array; fractional labels cannot be cast")
            if len(labels) and (np.min(labels) < 0 or np.max(labels) >= len(class_names)):
                raise ValueError(f"Labels out of range [0, {len(class_names) - 1}]")
            t_labels = torch.from_numpy(labels).long()
        elif isinstance(labels, torch.Tensor):
            integer_dtypes = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
            if labels.ndim != 1 or labels.dtype not in integer_dtypes:
                raise ValueError("labels must be a 1D integer tensor; fractional labels cannot be cast")
            t_labels = labels.long()
        else:
            raise TypeError(f"Unsupported labels type: {type(labels)}")

        N = len(t_tensor)
        if len(t_labels) != N:
            raise ValueError(f"Length mismatch: tensors N={N} vs labels N={len(t_labels)}")

        K = len(class_names)
        if N > 0:
            min_lbl = int(torch.min(t_labels))
            max_lbl = int(torch.max(t_labels))
            if min_lbl < 0 or max_lbl >= K:
                raise ValueError(f"Labels out of range [0, {K - 1}]: min={min_lbl}, max={max_lbl}")

        if len(frame_ids) != N:
            raise ValueError(f"Length mismatch: frame_ids length {len(frame_ids)} != N ({N})")
        if len(snrs) != N:
            raise ValueError(f"Length mismatch: snrs length {len(snrs)} != N ({N})")
        if len(channel_types) != N:
            raise ValueError(f"Length mismatch: channel_types length {len(channel_types)} != N ({N})")

        self.tensors = t_tensor
        self.labels = t_labels
        ids = np.asarray(frame_ids)
        snr_values = np.asarray(snrs)
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("frame_ids must be a 1D integer array")
        if len(np.unique(ids)) != N:
            raise ValueError("frame_ids must be unique within a split")
        if snr_values.ndim != 1 or not np.all(np.isfinite(snr_values)):
            raise ValueError("snrs must be a finite 1D array")
        if any(not isinstance(ch, str) or not ch.strip() for ch in channel_types):
            raise ValueError("channel_types must contain non-empty string names")
        self.frame_ids = ids.astype(np.int64, copy=False)
        self.snrs = snr_values.astype(np.float32, copy=False)
        self.channel_types = [str(ch) for ch in channel_types]
        self.branch = branch
        self.class_names = list(class_names)
        self.L = t_tensor.shape[2]

    def __len__(self) -> int:
        return len(self.tensors)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "x": self.tensors[idx],
            "y": self.labels[idx],
            "frame_id": int(self.frame_ids[idx]),
            "snr": float(self.snrs[idx]),
            "channel_type": self.channel_types[idx],
        }


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute hex SHA256 digest of a file."""
    p = resolve_project_path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_cnn_bundle(
    npz_path: str | Path,
    validate: bool = True,
) -> CNNBundle:
    """Load dataset bundle using OFDM loader and extract aligned channel types."""
    data_dict, metadata = load_dataset(npz_path, validate=validate)
    class_names = validate_class_names(metadata.get("modulations", []))

    N = len(data_dict["labels"])
    frame_ids = data_dict["frame_ids"]
    frame_records = metadata.get("frame_records", [])

    if len(frame_records) != N:
        raise ValueError(f"Metadata frame_records count ({len(frame_records)}) != dataset samples N ({N})")

    # Map channel_type by strictly validating 1-to-1 matching frame_ids
    channel_types: List[str] = []
    group_splits: Dict[Tuple[str, str], int] = {}
    for idx, rec in enumerate(frame_records):
        rec_fid = int(rec["frame_id"])
        data_fid = int(frame_ids[idx])
        if rec_fid != data_fid:
            raise ValueError(
                f"1-to-1 frame_id mismatch at index {idx}: metadata frame_id={rec_fid} vs array={data_fid}"
            )
        ch_type = rec.get("channel_type")
        if not isinstance(ch_type, str) or not ch_type.strip():
            raise ValueError(f"Metadata record at index {idx} (frame_id={rec_fid}) missing 'channel_type'")
        label = int(data_dict["labels"][idx])
        if label < 0 or label >= len(class_names):
            raise ValueError(f"Label out of class mapping range at frame_id={rec_fid}")
        if "mod_type" in rec and rec["mod_type"] != class_names[label]:
            raise ValueError(f"Class mapping mismatch at frame_id={rec_fid}: mod_type differs from label")
        if "snr_nominal_db" in rec and not np.isclose(
            float(rec["snr_nominal_db"]), float(data_dict["snrs"][idx]), rtol=1e-6, atol=1e-5
        ):
            raise ValueError(f"SNR metadata mismatch at frame_id={rec_fid}")
        for group_key in ("parent_frame_id", "realization_id"):
            if group_key not in rec:
                continue
            group = (group_key, str(rec[group_key]))
            split_id = int(data_dict["splits"][idx])
            if group in group_splits and group_splits[group] != split_id:
                raise ValueError(f"Group split leakage: {group_key}={rec[group_key]} spans splits")
            group_splits[group] = split_id
        channel_types.append(str(ch_type))

    return data_dict, metadata, channel_types


def get_cnn_datasets(
    npz_path: str | Path,
    branch: str,
    validate: bool = True,
    *,
    bundle: Optional[CNNBundle] = None,
) -> Tuple[OFDMDataset, OFDMDataset, OFDMDataset, List[str]]:
    """Partition a branch, optionally reusing an already loaded/validated bundle.

    ``validate`` controls file loading when ``bundle`` is not supplied. A supplied
    bundle must come from load_cnn_bundle for npz_path and is not reloaded.
    """
    if branch not in VALID_BRANCHES:
        raise ValueError(f"Invalid branch '{branch}', must be one of {sorted(VALID_BRANCHES)}")

    if bundle is None:
        bundle = load_cnn_bundle(npz_path, validate=validate)
    data_dict, metadata, channel_types = bundle
    class_names = list(metadata["modulations"])

    tensors = data_dict[branch]
    labels = data_dict["labels"]
    snrs = data_dict["snrs"]
    frame_ids = data_dict["frame_ids"]
    splits = data_dict["splits"]

    # Split masks
    train_mask = splits == 0
    val_mask = splits == 1
    test_mask = splits == 2

    ch_types_arr = np.array(channel_types, dtype=object)

    train_ds = OFDMDataset(
        tensors=tensors[train_mask],
        labels=labels[train_mask],
        frame_ids=frame_ids[train_mask],
        snrs=snrs[train_mask],
        channel_types=list(ch_types_arr[train_mask]),
        branch=branch,
        class_names=class_names,
    )

    val_ds = OFDMDataset(
        tensors=tensors[val_mask],
        labels=labels[val_mask],
        frame_ids=frame_ids[val_mask],
        snrs=snrs[val_mask],
        channel_types=list(ch_types_arr[val_mask]),
        branch=branch,
        class_names=class_names,
    )

    test_ds = OFDMDataset(
        tensors=tensors[test_mask],
        labels=labels[test_mask],
        frame_ids=frame_ids[test_mask],
        snrs=snrs[test_mask],
        channel_types=list(ch_types_arr[test_mask]),
        branch=branch,
        class_names=class_names,
    )

    return train_ds, val_ds, test_ds, class_names


def get_single_split_dataset(
    npz_path: str | Path,
    branch: str,
    split: Union[str, int],
    validate: bool = True,
    *,
    bundle: Optional[CNNBundle] = None,
) -> Tuple[OFDMDataset, List[str]]:
    """Select one split, optionally reusing a bundle loaded for npz_path.

    ``validate`` applies to file loading; callers supplying a bundle are
    responsible for loading/validating it with load_cnn_bundle first.
    """
    if branch not in VALID_BRANCHES:
        raise ValueError(f"Invalid branch '{branch}', must be one of {sorted(VALID_BRANCHES)}")
    if isinstance(split, str):
        split_clean = split.lower().strip()
        if split_clean not in SPLIT_STR_TO_INT:
            raise ValueError(f"Unknown split name '{split}'. Allowed: {list(SPLIT_STR_TO_INT.keys())}")
        split_id = SPLIT_STR_TO_INT[split_clean]
    elif isinstance(split, int):
        if split not in SPLIT_INT_TO_STR:
            raise ValueError(f"Unknown split id {split}. Allowed: {list(SPLIT_INT_TO_STR.keys())}")
        split_id = split
    else:
        raise TypeError(f"Split must be str or int, got {type(split)}")

    if bundle is None:
        bundle = load_cnn_bundle(npz_path, validate=validate)
    data_dict, metadata, channel_types = bundle
    class_names = list(metadata["modulations"])

    tensors = data_dict[branch]
    labels = data_dict["labels"]
    snrs = data_dict["snrs"]
    frame_ids = data_dict["frame_ids"]
    splits = data_dict["splits"]

    mask = splits == split_id
    ch_types_arr = np.array(channel_types, dtype=object)

    ds = OFDMDataset(
        tensors=tensors[mask],
        labels=labels[mask],
        frame_ids=frame_ids[mask],
        snrs=snrs[mask],
        channel_types=list(ch_types_arr[mask]),
        branch=branch,
        class_names=class_names,
    )

    return ds, class_names


def create_dataloader(
    dataset: OFDMDataset,
    batch_size: int = 64,
    shuffle: bool = False,
    generator: Optional[torch.Generator] = None,
    num_workers: int = 0,
) -> DataLoader:
    """Create PyTorch DataLoader with drop_last=False."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        drop_last=False,
    )


def inspect_dataset(npz_path: str | Path) -> Dict[str, Any]:
    """Inspect dataset integrity, schema, distributions, and power metrics.

    Prints a comprehensive diagnostic summary and returns structured results.
    """
    npz_p = resolve_project_path(npz_path)
    json_p = npz_p.with_name(f"{npz_p.stem}_meta.json")

    npz_sha256 = compute_file_sha256(npz_p)
    json_sha256 = compute_file_sha256(json_p) if json_p.is_file() else "N/A"

    data_dict, metadata, channel_types = load_cnn_bundle(npz_p, validate=True)

    N = len(data_dict["labels"])
    L = data_dict["A"].shape[2]
    class_names = metadata["modulations"]
    K = len(class_names)
    splits = data_dict["splits"]
    labels = data_dict["labels"]
    snrs = data_dict["snrs"]
    ch_types = np.array(channel_types)

    # 1. Split counts
    split_counts = {
        "train": int(np.sum(splits == 0)),
        "val": int(np.sum(splits == 1)),
        "test": int(np.sum(splits == 2)),
    }

    # 2. Per-split class representation check
    classes_per_split: Dict[str, List[str]] = {}
    missing_classes_per_split: Dict[str, List[str]] = {}
    for s_id, s_name in SPLIT_INT_TO_STR.items():
        s_mask = splits == s_id
        present_indices = set(int(x) for x in np.unique(labels[s_mask])) if np.any(s_mask) else set()
        classes_per_split[s_name] = [class_names[idx] for idx in sorted(present_indices)]
        missing = set(range(K)) - present_indices
        missing_classes_per_split[s_name] = [class_names[idx] for idx in sorted(missing)]

    # 3. Breakdown by class x split x SNR x channel_type
    unique_snrs = sorted([float(x) for x in np.unique(snrs)])
    unique_channels = sorted(list(set(channel_types)))

    breakdown_table: List[Dict[str, Any]] = []
    for s_id, s_name in SPLIT_INT_TO_STR.items():
        for mod_idx, mod_name in enumerate(class_names):
            for ch in unique_channels:
                for snr in unique_snrs:
                    cell_mask = (
                        (splits == s_id)
                        & (labels == mod_idx)
                        & (ch_types == ch)
                        & (snrs == snr)
                    )
                    count = int(np.sum(cell_mask))
                    if count > 0:
                        breakdown_table.append(
                            {
                                "split": s_name,
                                "class": mod_name,
                                "channel": ch,
                                "snr_db": snr,
                                "count": count,
                            }
                        )

    # 4. Tensor power distributions for A, B, C
    # P_window = mean(|z|^2) = mean(I^2 + Q^2)
    power_stats: Dict[str, Dict[str, float]] = {}
    for b in ["A", "B", "C"]:
        arr = data_dict[b]  # (N, 2, L)
        powers = np.mean(arr[:, 0, :] ** 2 + arr[:, 1, :] ** 2, axis=-1)
        power_stats[b] = {
            "mean_power": float(np.mean(powers)),
            "std_power": float(np.std(powers)),
            "min_power": float(np.min(powers)),
            "max_power": float(np.max(powers)),
        }

    summary = {
        "file_npz": str(npz_p),
        "file_json": str(json_p),
        "sha256_npz": npz_sha256,
        "sha256_json": json_sha256,
        "total_samples": N,
        "window_length": L,
        "num_classes": K,
        "classes": class_names,
        "split_counts": split_counts,
        "classes_per_split": classes_per_split,
        "missing_classes_per_split": missing_classes_per_split,
        "unique_snrs": unique_snrs,
        "unique_channels": unique_channels,
        "power_stats": power_stats,
        "breakdown": breakdown_table,
    }

    return summary


def format_inspection_report(summary: Dict[str, Any]) -> str:
    """Format inspection summary dictionary into human-readable string."""
    lines = [
        "============================================================",
        "                 CNN DATASET INSPECTION REPORT              ",
        "============================================================",
        f"NPZ Path   : {summary['file_npz']}",
        f"JSON Path  : {summary['file_json']}",
        f"NPZ SHA256 : {summary['sha256_npz']}",
        f"JSON SHA256: {summary['sha256_json']}",
        "------------------------------------------------------------",
        f"Total Samples : {summary['total_samples']}",
        f"Window Length : {summary['window_length']} (L)",
        f"Classes (K={summary['num_classes']}) : {summary['classes']}",
        f"SNRs (dB)     : {summary['unique_snrs']}",
        f"Channels      : {summary['unique_channels']}",
        "------------------------------------------------------------",
        "Split Distribution:",
        f"  Train (0): {summary['split_counts']['train']} samples | Present: {summary['classes_per_split']['train']} | Missing: {summary['missing_classes_per_split']['train'] or 'None'}",
        f"  Val   (1): {summary['split_counts']['val']} samples | Present: {summary['classes_per_split']['val']} | Missing: {summary['missing_classes_per_split']['val'] or 'None'}",
        f"  Test  (2): {summary['split_counts']['test']} samples | Present: {summary['classes_per_split']['test']} | Missing: {summary['missing_classes_per_split']['test'] or 'None'}",
    ]

    if summary["split_counts"]["test"] == 0:
        lines.append("  [WARNING] TEST SPLIT CONTAINS 0 SAMPLES! (Test evaluation cannot run on this file)")

    lines.append("------------------------------------------------------------")
    lines.append("Tensor Power Distribution mean(I^2 + Q^2) per Window (Target=1.0):")
    for b in ["A", "B", "C"]:
        pst = summary["power_stats"][b]
        lines.append(
            f"  Branch {b}: mean={pst['mean_power']:.6f}, std={pst['std_power']:.2e}, "
            f"min={pst['min_power']:.6f}, max={pst['max_power']:.6f}"
        )

    lines.append("------------------------------------------------------------")
    lines.append(f"Condition Breakdown (Total combinations with data: {len(summary['breakdown'])}):")
    lines.append(f"  {'Split':<8} {'Class':<10} {'Channel':<10} {'SNR (dB)':<10} {'Count':<6}")
    lines.append(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*6}")
    for item in summary["breakdown"]:
        lines.append(
            f"  {item['split']:<8} {item['class']:<10} {item['channel']:<10} {item['snr_db']:<10.1f} {item['count']:<6}"
        )
    lines.append("============================================================")
    return "\n".join(lines)
