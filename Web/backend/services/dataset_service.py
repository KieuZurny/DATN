"""
Dataset Estimation, Generation, Validation, and Single-Frame Inspection Service (Section 6.4).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence
import uuid
import numpy as np

from Web.backend.adapters.ofdm_adapter import encode_complex_1d
from Web.backend.paths import (
    get_dataset_root_dir, get_dataset_store_dir, get_runs_dir,
    resolve_project_path, stored_project_path,
)
from Web.backend.repositories.db import (
    get_dataset_record,
    insert_dataset_record,
    json_dumps_safe,
    list_dataset_records,
    register_artifact,
    sanitize_json_value,
    utc_now_iso,
)

from ofdm.config import OFDMConfig
from ofdm.dataset import (
    generate_dataset,
    load_dataset,
    partition_frame_splits,
    validate_dataset_bundle,
)
from ofdm.modulation import get_constellation


@dataclass
class _DatasetCacheEntry:
    signature: tuple
    data: Dict[str, np.ndarray]
    metadata: Dict[str, Any]
    size_bytes: int


def _retained_size_bytes(value: Any) -> int:
    """Count retained arrays and decoded metadata, without counting shared objects twice."""
    seen: set[int] = set()
    pending = [value]
    total = 0
    while pending:
        current = pending.pop()
        identity = id(current)
        if identity in seen:
            continue
        seen.add(identity)
        total += sys.getsizeof(current)
        if isinstance(current, np.ndarray):
            # getsizeof includes owned buffers; count views conservatively as well.
            if not current.flags.owndata:
                total += current.nbytes
        elif isinstance(current, dict):
            pending.extend(current.keys())
            pending.extend(current.values())
        elif isinstance(current, (list, tuple)):
            pending.extend(current)
    return total


class _FrameDatasetCache:
    """Small LRU of validated, read-only bundles for consecutive frame inspections."""

    def __init__(self, max_entries: int = 2, max_bytes: int = 128 * 1024 * 1024) -> None:
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._entries: OrderedDict[Path, _DatasetCacheEntry] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @staticmethod
    def _version(npz_path: Path) -> tuple:
        meta_path = npz_path.with_name(f"{npz_path.stem}_meta.json")
        signatures = []
        for path in (npz_path, meta_path):
            stat = path.stat()
            signatures.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        return tuple(signatures)

    def load(self, npz_path: Path) -> tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        path = npz_path.resolve()
        # Serialize first loads too, so concurrent requests do not duplicate decompression.
        with self._lock:
            for _ in range(2):
                try:
                    signature = self._version(path)
                except OSError:
                    stale = self._entries.pop(path, None)
                    if stale is not None:
                        self._bytes -= stale.size_bytes
                    raise
                cached = self._entries.get(path)
                if cached is not None:
                    if cached.signature == signature:
                        self._entries.move_to_end(path)
                        return cached.data, cached.metadata
                    self._bytes -= self._entries.pop(path).size_bytes

                data, metadata = load_dataset(path, validate=True)
                if self._version(path) != signature:
                    continue
                size = _retained_size_bytes((data, metadata))
                if self._max_entries > 0 and size <= self._max_bytes:
                    for array in data.values():
                        array.setflags(write=False)
                    while self._entries and (
                        len(self._entries) >= self._max_entries or self._bytes + size > self._max_bytes
                    ):
                        _, evicted = self._entries.popitem(last=False)
                        self._bytes -= evicted.size_bytes
                    self._entries[path] = _DatasetCacheEntry(signature, data, metadata, size)
                    self._bytes += size
                return data, metadata
        raise RuntimeError("Dataset changed while loading; retry the frame inspection.")


_FRAME_DATASET_CACHE = _FrameDatasetCache()


def resolve_effective_snr_list(
    config: OFDMConfig,
    snr_mode: str = "demo",
    custom_snr_list: Optional[Sequence[float]] = None,
) -> List[float]:
    """Resolve explicit SNR list based on mode ('demo', 'full', 'custom')."""
    if snr_mode == "demo":
        return [float(x) for x in config.demo_snr_db]
    elif snr_mode == "full":
        return [float(x) for x in config.snr_db_range]
    elif snr_mode == "custom":
        if not custom_snr_list or len(custom_snr_list) == 0:
            raise ValueError("Chế độ SNR 'custom' yêu cầu danh sách custom_snr_list không rỗng.")
        vals = [float(x) for x in custom_snr_list]
        if not all(math.isfinite(x) for x in vals):
            raise ValueError("Danh sách custom_snr_list chứa giá trị không hữu hạn.")
        return vals
    else:
        raise ValueError(f"snr_mode '{snr_mode}' không hợp lệ. Chọn 'demo', 'full' hoặc 'custom'.")


def estimate_dataset_spec(
    config: OFDMConfig,
    num_frames_per_condition: int,
    snr_mode: str = "demo",
    custom_snr_list: Optional[Sequence[float]] = None,
    channel_types: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Calculate exact sample count, split allocation, and minimum ABC byte footprint before running."""
    config.validate()
    if (
        isinstance(num_frames_per_condition, bool)
        or not isinstance(num_frames_per_condition, int)
        or num_frames_per_condition <= 0
    ):
        raise ValueError(f"num_frames_per_condition ({num_frames_per_condition}) phải là số nguyên dương.")

    snr_list = resolve_effective_snr_list(config, snr_mode=snr_mode, custom_snr_list=custom_snr_list)
    ch_list = list(channel_types) if channel_types else list(config.channel_types)
    if len(ch_list) == 0 or not all(c in {"awgn", "rayleigh"} for c in ch_list):
        raise ValueError(f"Danh sách kênh truyền không hợp lệ: {ch_list}")

    num_mods = len(config.modulations)
    num_chans = len(ch_list)
    num_snrs = len(snr_list)
    total_conditions = num_mods * num_chans * num_snrs
    total_samples = total_conditions * num_frames_per_condition
    L = int(config.payload_window_length)

    # Exact formula from Section 6.4: N * 3 * 2 * L * 4 bytes
    min_abc_bytes = int(total_samples * 3 * 2 * L * 4)

    # Compute per-condition split counts using the deterministic Hamilton rounding rule
    dummy_rng = np.random.default_rng(0)
    cond_splits = partition_frame_splits(num_frames_per_condition, config.split_ratios, dummy_rng)
    per_cond_train = int(np.sum(cond_splits == 0))
    per_cond_val = int(np.sum(cond_splits == 1))
    per_cond_test = int(np.sum(cond_splits == 2))

    split_counts = {
        "train": per_cond_train * total_conditions,
        "val": per_cond_val * total_conditions,
        "test": per_cond_test * total_conditions,
    }

    warnings: List[str] = []
    if split_counts["val"] == 0 or split_counts["test"] == 0:
        warnings.append(
            f"Với {num_frames_per_condition} khung/tổ hợp, tập Validation ({split_counts['val']}) hoặc Test ({split_counts['test']}) đang bằng 0. "
            "Cần tăng số khung mỗi tổ hợp (ví dụ >= 4 với tỷ lệ 70/15/15) nếu muốn dùng dataset này cho CNN."
        )

    return {
        "snr_mode": snr_mode,
        "effective_snr_list": snr_list,
        "effective_channel_types": ch_list,
        "modulations": list(config.modulations),
        "num_frames_per_condition": num_frames_per_condition,
        "total_conditions": total_conditions,
        "total_samples": total_samples,
        "window_length": L,
        "min_abc_bytes": min_abc_bytes,
        "min_abc_kb": round(min_abc_bytes / 1024.0, 2),
        "min_abc_mb": round(min_abc_bytes / (1024.0 * 1024.0), 4),
        "byte_formula": f"{total_samples} × 3 × 2 × {L} × 4 = {min_abc_bytes:,} byte (chưa tính metadata JSON và bộ nhớ tạm)",
        "split_counts": split_counts,
        "per_condition_split_counts": {
            "train": per_cond_train,
            "val": per_cond_val,
            "test": per_cond_test,
        },
        "rounding_rule": "Phương pháp phần dư lớn nhất (Largest Remainder / Hamilton) trên từng tổ hợp (mod × kênh × SNR); tổng luôn đúng bằng N.",
        "warnings": warnings,
    }


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 fingerprint of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()[:20]


def summarize_dataset_contents(data_dict: Dict[str, np.ndarray], metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Compute class, channel, SNR, and split distributions plus diagnostic averages."""
    labels = np.asarray(data_dict["labels"])
    snrs = np.asarray(data_dict["snrs"])
    splits = np.asarray(data_dict["splits"])
    mods = metadata.get("modulations", ["QPSK", "16QAM", "64QAM"])
    frame_records = metadata.get("frame_records", [])

    class_counts = {
        mods[idx]: int(np.sum(labels == idx))
        for idx in range(len(mods))
    }
    split_counts = {
        "train": int(np.sum(splits == 0)),
        "val": int(np.sum(splits == 1)),
        "test": int(np.sum(splits == 2)),
    }

    unique_snrs = sorted(float(x) for x in np.unique(snrs))
    snr_counts = {
        f"{s:g}": int(np.sum(np.isclose(snrs, s)))
        for s in unique_snrs
    }

    channel_counts: Dict[str, int] = {}
    ber_vals: List[float] = []
    nmse_vals: List[float] = []
    for rec in frame_records:
        ch = str(rec.get("channel_type", "unknown"))
        channel_counts[ch] = channel_counts.get(ch, 0) + 1
        if "ber_C" in rec and rec["ber_C"] is not None:
            ber_vals.append(float(rec["ber_C"]))
        if "channel_nmse" in rec and rec["channel_nmse"] is not None:
            nmse_vals.append(float(rec["channel_nmse"]))

    # Split x Class matrix
    split_by_class: Dict[str, Dict[str, int]] = {}
    for s_idx, s_name in [(0, "train"), (1, "val"), (2, "test")]:
        split_by_class[s_name] = {
            mods[m_idx]: int(np.sum((splits == s_idx) & (labels == m_idx)))
            for m_idx in range(len(mods))
        }

    N = int(len(labels))
    L = int(data_dict["A"].shape[2])
    min_abc_bytes = N * 3 * 2 * L * 4

    return sanitize_json_value({
        "total_samples": N,
        "window_length": L,
        "tensor_shape": [N, 2, L],
        "dtype": str(data_dict["A"].dtype),
        "min_abc_bytes": min_abc_bytes,
        "class_counts": class_counts,
        "channel_counts": channel_counts,
        "snr_counts": snr_counts,
        "snr_values": unique_snrs,
        "split_counts": split_counts,
        "split_by_class": split_by_class,
        "mean_ber_c": float(np.mean(ber_vals)) if ber_vals else None,
        "mean_channel_nmse": float(np.mean(nmse_vals)) if nmse_vals else None,
        "frame_id_min": int(np.min(data_dict["frame_ids"])) if N > 0 else 0,
        "frame_id_max": int(np.max(data_dict["frame_ids"])) if N > 0 else 0,
    })


def generate_and_register_dataset(
    config: OFDMConfig,
    dataset_name: str,
    num_frames_per_condition: int,
    snr_mode: str,
    custom_snr_list: Optional[Sequence[float]],
    channel_types: Optional[Sequence[str]],
    run_id: str,
    progress_callback: Optional[Callable[[int, int], bool]] = None,
) -> Dict[str, Any]:
    """Generate dataset via `ofdm`, validate, and register in SQLite."""
    snr_list = resolve_effective_snr_list(config, snr_mode=snr_mode, custom_snr_list=custom_snr_list)
    ch_list = list(channel_types) if channel_types else list(config.channel_types)

    dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
    purpose = "demo" if snr_mode == "demo" else "research"
    name = (dataset_name or "ofdm_dataset").strip() or "ofdm_dataset"
    safe_stem = "".join(c if (c.isalnum() or c in " -_") else "_" for c in name).strip(" _") or "ofdm_dataset"
    reserved = {"CON", "PRN", "AUX", "NUL"} | {f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)}
    if safe_stem.upper() in reserved:
        raise ValueError(f"Tên '{safe_stem}' được Windows dành riêng. Hãy chọn tên khác.")
    if purpose == "research":
        name = safe_stem
    ds_dir = get_dataset_store_dir(purpose) / (name if purpose == "research" else dataset_id)
    try:
        ds_dir.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"Thư mục '{ds_dir.name}' đã tồn tại. Hãy chọn tên dataset khác.") from exc

    from Web.backend.services.test_npz_generator import TestNPZConfig, generate_test_npz
    generator = generate_test_npz if isinstance(config, TestNPZConfig) else generate_dataset
    data_dict, full_meta = generator(
        config=config,
        num_frames_per_condition=num_frames_per_condition,
        snr_list=snr_list,
        channel_types=ch_list,
        output_dir=ds_dir,
        dataset_name=safe_stem,
        progress_callback=progress_callback,
    )

    npz_path = ds_dir / f"{safe_stem}.npz"
    meta_path = ds_dir / f"{safe_stem}_meta.json"
    quality_path = ds_dir / f"{safe_stem}_quality_report.json"

    val_report = validate_dataset_bundle(data_dict, full_meta)
    summary = summarize_dataset_contents(data_dict, full_meta)
    fingerprint = compute_file_sha256(npz_path)
    total_disk_bytes = int(npz_path.stat().st_size + meta_path.stat().st_size)

    quality_payload = {
        "dataset_id": dataset_id,
        "name": name,
        "fingerprint": fingerprint,
        "validated_at": utc_now_iso(),
        "validation": val_report,
        "summary": summary,
    }
    quality_path.write_text(json_dumps_safe(quality_payload), encoding="utf-8")

    # Register artifacts
    register_artifact(
        artifact_id=f"art_{uuid.uuid4().hex[:10]}",
        name=f"{safe_stem}.npz",
        kind="npz",
        mime_type="application/octet-stream",
        file_path=npz_path,
        run_id=run_id,
        dataset_id=dataset_id,
    )
    register_artifact(
        artifact_id=f"art_{uuid.uuid4().hex[:10]}",
        name=f"{safe_stem}_meta.json",
        kind="json",
        mime_type="application/json",
        file_path=meta_path,
        run_id=run_id,
        dataset_id=dataset_id,
    )
    register_artifact(
        artifact_id=f"art_{uuid.uuid4().hex[:10]}",
        name=f"{safe_stem}_quality_report.json",
        kind="json",
        mime_type="application/json",
        file_path=quality_path,
        run_id=run_id,
        dataset_id=dataset_id,
    )

    ds_record = {
        "dataset_id": dataset_id,
        "name": name,
        "run_id": run_id,
        "npz_path": stored_project_path(npz_path),
        "meta_path": stored_project_path(meta_path),
        "fingerprint": fingerprint,
        "schema_version": full_meta.get("schema_version", config.schema_version),
        "total_samples": int(full_meta["total_samples"]),
        "window_length": int(full_meta["window_length"]),
        "file_size_bytes": total_disk_bytes,
        "seed": int(config.seed),
        "config": full_meta.get("config", config.to_dict()),
        "summary": summary,
        "validation": val_report,
        "has_diagnostics": False,
        "created_at": utc_now_iso(),
    }
    insert_dataset_record(ds_record)
    return get_dataset_record(dataset_id) or ds_record


_DATASET_IMPORT_LOCK = threading.RLock()


def validate_and_import_dataset_from_path(
    npz_path_str: str,
    name_override: Optional[str] = None,
    run_id: Optional[str] = None,
    deduplicate_content: bool = False,
) -> Dict[str, Any]:
    """Serialize registration so simultaneous scans cannot assign duplicate IDs."""
    with _DATASET_IMPORT_LOCK:
        return _validate_and_import_dataset_from_path(
            npz_path_str, name_override, run_id, deduplicate_content,
        )


def _validate_and_import_dataset_from_path(
    npz_path_str: str,
    name_override: Optional[str],
    run_id: Optional[str],
    deduplicate_content: bool,
) -> Dict[str, Any]:
    """Validate and register an existing .npz + _meta.json dataset bundle on disk."""
    candidate = resolve_project_path(npz_path_str)
    if not candidate.exists() and not Path(npz_path_str).is_absolute():
        runtime_candidate = get_runs_dir() / npz_path_str
        if runtime_candidate.exists():
            candidate = runtime_candidate.resolve()

    if not candidate.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dataset .npz tại đường dẫn: {candidate}")

    # Load and strictly validate against contract
    data_dict, meta = load_dataset(candidate, validate=True)
    val_report = validate_dataset_bundle(data_dict, meta)
    summary = summarize_dataset_contents(data_dict, meta)
    fingerprint = compute_file_sha256(candidate)
    meta_path = candidate.with_name(f"{candidate.stem}_meta.json")
    total_disk_bytes = int(candidate.stat().st_size + (meta_path.stat().st_size if meta_path.exists() else 0))

    # Re-importing a bundle preserves its identity and creation provenance.
    registered = list_dataset_records()
    previous = next((existing for existing in registered
                     if resolve_project_path(existing["npz_path"]) == candidate), None)
    if previous is None and deduplicate_content:
        meta_fingerprint = compute_file_sha256(meta_path)
        for existing in registered:
            if existing["fingerprint"] != fingerprint:
                continue
            existing_meta = resolve_project_path(existing["meta_path"])
            existing_npz = resolve_project_path(existing["npz_path"])
            if (existing_npz.is_file() and existing_meta.is_file()
                    and compute_file_sha256(existing_meta) == meta_fingerprint):
                return existing
    dataset_id = previous["dataset_id"] if previous else f"ds_{uuid.uuid4().hex[:10]}"
    effective_run_id = run_id if run_id is not None else (previous or {}).get("run_id")

    ds_name = name_override or (previous or {}).get("name") or meta.get("dataset_name", candidate.stem)
    cfg_dict = meta.get("config", {})
    seed_val = cfg_dict.get("seed")

    existing_artifacts = {
        resolve_project_path(artifact["file_path"]): artifact["artifact_id"]
        for artifact in (previous or {}).get("artifacts", [])
    }
    register_artifact(
        artifact_id=existing_artifacts.get(candidate, f"art_{dataset_id}_npz"),
        name=candidate.name,
        kind="npz",
        mime_type="application/octet-stream",
        file_path=candidate,
        run_id=effective_run_id,
        dataset_id=dataset_id,
    )
    if meta_path.exists():
        register_artifact(
            artifact_id=existing_artifacts.get(meta_path, f"art_{dataset_id}_meta"),
            name=meta_path.name,
            kind="json",
            mime_type="application/json",
            file_path=meta_path,
            run_id=effective_run_id,
            dataset_id=dataset_id,
        )

    ds_record = {
        "dataset_id": dataset_id,
        "name": ds_name,
        "run_id": effective_run_id,
        "npz_path": stored_project_path(candidate),
        "meta_path": stored_project_path(meta_path),
        "fingerprint": fingerprint,
        "schema_version": meta.get("schema_version", "1.0.0"),
        "total_samples": int(meta["total_samples"]),
        "window_length": int(meta["window_length"]),
        "file_size_bytes": total_disk_bytes,
        "seed": seed_val,
        "config": cfg_dict,
        "summary": summary,
        "validation": val_report,
        "has_diagnostics": False,
        "created_at": (previous or {}).get("created_at") or utc_now_iso(),
    }
    insert_dataset_record(ds_record)
    return get_dataset_record(dataset_id) or ds_record


_DISCOVERY_SIGNATURES: Dict[Path, tuple] = {}


def _dataset_files_exist(item: Dict[str, Any]) -> bool:
    try:
        return Path(item["npz_path"]).is_file() and Path(item["meta_path"]).is_file()
    except OSError:
        return False


def get_available_dataset_record(dataset_id: str) -> Optional[Dict[str, Any]]:
    """Read an available dataset without removing registry entries used by history."""
    item = get_dataset_record(dataset_id)
    return item if item and _dataset_files_exist(item) else None


def list_available_dataset_records() -> List[Dict[str, Any]]:
    return [item for item in list_dataset_records() if _dataset_files_exist(item)]


def discover_repo_datasets() -> List[Dict[str, Any]]:
    """Discover bundles once per file version without rewriting provenance."""
    registered = {resolve_project_path(item["npz_path"]): item for item in list_dataset_records()}
    data_root = get_dataset_root_dir()
    if data_root.exists():
        for npz_file in sorted(data_root.rglob("*.npz")):
            meta_file = npz_file.with_name(f"{npz_file.stem}_meta.json")
            if not meta_file.exists():
                continue
            try:
                path = npz_file.resolve()
                signature = _FrameDatasetCache._version(path)
                if path in registered and _DISCOVERY_SIGNATURES.get(path) == signature:
                    continue
                validate_and_import_dataset_from_path(str(path))
                _DISCOVERY_SIGNATURES[path] = signature
            except (OSError, ValueError, KeyError):
                # A malformed or half-written bundle must not hide valid datasets.
                continue
    return list_available_dataset_records()


def list_dataset_frames(
    dataset_id: str,
    mod_type: Optional[str] = None,
    channel_type: Optional[str] = None,
    snr_db: Optional[float] = None,
    split: Optional[str] = None,
    limit: int = 500,
) -> Dict[str, Any]:
    """Filter frames in a registered dataset by modulation, channel, SNR, and split."""
    ds_rec = get_dataset_record(dataset_id)
    if not ds_rec:
        raise ValueError(f"Không tìm thấy dataset với ID '{dataset_id}'.")

    npz_path = resolve_project_path(ds_rec["npz_path"])
    data_dict, meta = _FRAME_DATASET_CACHE.load(npz_path)

    frame_ids = np.asarray(data_dict["frame_ids"])
    labels = np.asarray(data_dict["labels"])
    snrs = np.asarray(data_dict["snrs"], dtype=np.float64)
    splits = np.asarray(data_dict["splits"])
    mods = list(meta.get("modulations", ["QPSK", "16QAM", "64QAM"]))
    frame_records = meta.get("frame_records", [])
    rec_by_fid = {
        int(r["frame_id"]): r
        for r in frame_records
        if isinstance(r, dict) and "frame_id" in r
    }

    split_map = {0: "train", 1: "val", 2: "test"}
    split_reverse = {"train": 0, "val": 1, "validation": 1, "test": 2}

    mod_filter = mod_type.strip().upper() if mod_type and mod_type.strip() else None
    ch_filter = channel_type.strip().lower() if channel_type and channel_type.strip() else None
    split_filter: Optional[int] = None
    if split and split.strip():
        s_key = split.strip().lower()
        if s_key not in split_reverse:
            raise ValueError(f"Tập chia '{split}' không hợp lệ (chọn train, val, hoặc test).")
        split_filter = split_reverse[s_key]

    bounded_limit = max(1, min(int(limit), 2000))
    items: List[Dict[str, Any]] = []
    total_matching = 0

    for idx in range(len(frame_ids)):
        fid = int(frame_ids[idx])
        lbl = int(labels[idx])
        s_val = int(splits[idx])
        snr_val = float(snrs[idx])
        rec = rec_by_fid.get(fid) if rec_by_fid else (frame_records[idx] if idx < len(frame_records) else {})
        if rec is None:
            rec = frame_records[idx] if idx < len(frame_records) else {}

        m_name = str(rec.get("mod_type") or (mods[lbl] if 0 <= lbl < len(mods) else str(lbl)))
        c_name = str(rec.get("channel_type", "unknown"))

        if mod_filter is not None and m_name.upper() != mod_filter:
            continue
        if ch_filter is not None and c_name.lower() != ch_filter:
            continue
        if snr_db is not None and not math.isclose(snr_val, float(snr_db), abs_tol=1e-5):
            continue
        if split_filter is not None and s_val != split_filter:
            continue

        total_matching += 1
        if len(items) < bounded_limit:
            items.append({
                "frame_id": fid,
                "sample_index": idx,
                "mod_type": m_name,
                "mod_label": lbl,
                "channel_type": c_name,
                "snr_nominal_db": snr_val,
                "split": s_val,
                "split_name": split_map.get(s_val, str(s_val)),
                "ber_C": rec.get("ber_C"),
            })

    return sanitize_json_value({
        "dataset_id": dataset_id,
        "total_matching": total_matching,
        "returned_count": len(items),
        "items": items,
    })


def get_dataset_frame_view(dataset_id: str, frame_id: int) -> Dict[str, Any]:
    """Retrieve a single frame `(dataset_id, frame_id)` from a registered dataset without loading all frames to JSON.

    Per Section 5:
    - Web identifier is `(dataset_id, frame_id)` because `frame_id` can repeat across datasets.
    - Standard NPZ datasets only store normalized A/B/C tensors; raw arrays, transmit grid, and channel taps
      are NOT reconstructed or faked, and are explicitly marked 'Không có dữ liệu chẩn đoán'.
    """
    ds_rec = get_dataset_record(dataset_id)
    if not ds_rec:
        raise ValueError(f"Không tìm thấy dataset với ID '{dataset_id}'.")

    npz_path = resolve_project_path(ds_rec["npz_path"])
    data_dict, meta = _FRAME_DATASET_CACHE.load(npz_path)

    frame_ids = data_dict["frame_ids"]
    matches = np.where(frame_ids == int(frame_id))[0]
    if len(matches) == 0:
        min_fid = int(np.min(frame_ids))
        max_fid = int(np.max(frame_ids))
        raise ValueError(
            f"Không tìm thấy frame_id={frame_id} trong dataset '{dataset_id}'. "
            f"Phạm vi frame_id hợp lệ: [{min_fid}, {max_fid}]."
        )

    idx = int(matches[0])
    tensor_A = data_dict["A"][idx]  # (2, L) float32
    tensor_B = data_dict["B"][idx]  # (2, L) float32
    tensor_C = data_dict["C"][idx]  # (2, L) float32
    label_val = int(data_dict["labels"][idx])
    snr_val = float(data_dict["snrs"][idx])
    split_val = int(data_dict["splits"][idx])

    frame_records = meta.get("frame_records", [])
    frame_meta = frame_records[idx] if idx < len(frame_records) else {}

    mods = meta.get("modulations", ["QPSK", "16QAM", "64QAM"])
    mod_type = frame_meta.get("mod_type", mods[label_val] if 0 <= label_val < len(mods) else "QPSK")
    split_map = {0: "train", 1: "val", 2: "test"}

    norm_A_c = tensor_A[0].astype(np.float64) + 1j * tensor_A[1].astype(np.float64)
    norm_B_c = tensor_B[0].astype(np.float64) + 1j * tensor_B[1].astype(np.float64)
    norm_C_c = tensor_C[0].astype(np.float64) + 1j * tensor_C[1].astype(np.float64)

    const_ref = get_constellation(mod_type)
    norm_eps = float(meta.get("config", {}).get("norm_epsilon", 1e-12))
    rms_B = frame_meta.get("rms_B")
    rms_C = frame_meta.get("rms_C")
    scale_B = math.sqrt(float(rms_B) ** 2 + norm_eps) if rms_B is not None else 1.0
    scale_C = math.sqrt(float(rms_C) ** 2 + norm_eps) if rms_C is not None else 1.0

    return sanitize_json_value({
        "web_frame_key": f"{dataset_id}:{frame_id}",
        "dataset_id": dataset_id,
        "dataset_name": ds_rec["name"],
        "frame_id": int(frame_id),
        "sample_index": idx,
        "mod_type": mod_type,
        "mod_label": label_val,
        "split": split_val,
        "split_name": split_map.get(split_val, str(split_val)),
        "snr_nominal_db": snr_val,
        "channel_type": frame_meta.get("channel_type", "unknown"),
        "window_length": int(tensor_A.shape[1]),
        "has_diagnostics": False,
        "missing_diagnostics_notice": (
            "Không có dữ liệu chẩn đoán: Dataset NPZ chỉ lưu các tensor A/B/C đã chuẩn hóa RMS (shape (2, L), float32) "
            "cùng chỉ số tóm tắt trong metadata JSON. Các góc nhìn mảng raw chưa chuẩn hóa, lưới sóng mang phát X[m,k] "
            "và đáp ứng xung tap kênh h[l] không có sẵn trong tệp NPZ và không được dựng giả."
        ),
        "frame_record": frame_meta,
        "reference_constellation_unit": encode_complex_1d(const_ref),
        "branches": {
            "A": {
                "normalized": encode_complex_1d(norm_A_c),
                "raw": None,
                "rms_before_norm": frame_meta.get("rms_A"),
                "power_after_norm": float(np.mean(np.abs(norm_A_c) ** 2)),
            },
            "B": {
                "normalized": encode_complex_1d(norm_B_c),
                "raw": None,
                "rms_before_norm": rms_B,
                "power_after_norm": float(np.mean(np.abs(norm_B_c) ** 2)),
                "reference_in_normalized_coords": encode_complex_1d(const_ref / scale_B),
            },
            "C": {
                "normalized": encode_complex_1d(norm_C_c),
                "raw": None,
                "rms_before_norm": rms_C,
                "power_after_norm": float(np.mean(np.abs(norm_C_c) ** 2)),
                "reference_in_normalized_coords": encode_complex_1d(const_ref / scale_C),
            },
        },
    })
