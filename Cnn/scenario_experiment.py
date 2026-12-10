"""One CNN per branch trained and evaluated on the same three scenario datasets."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from Cnn.config import TrainConfig
from Cnn.data import compute_file_sha256, get_cnn_datasets, load_cnn_bundle
from Cnn.evaluate import evaluate_single_checkpoint
from Cnn.model import CNN1D
from Cnn.train import resolve_device, set_seed, train_single_branch
from ofdm.project_paths import resolve_project_path, stored_project_path

SCENARIOS = ("TH1", "TH2", "TH5")
CLASSES = {"QPSK", "16QAM", "64QAM"}


def train_scenarios(data_paths, config: TrainConfig, output_dir, *, dataset_ids=None, progress_callback=None):
    """Validate and cache three bundles, then train with deterministic round-robin batches."""
    config.validate()
    if set(data_paths) != set(SCENARIOS):
        raise ValueError("Cần chọn dataset cho đủ TH1, TH2 và TH5.")
    directory = resolve_project_path(output_dir)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Thư mục đã có kết quả huấn luyện: {directory}")
    sources, bundles = {}, {}
    seen_digests = set()
    class_names = None
    epsilon = None
    for scenario in SCENARIOS:
        path = resolve_project_path(data_paths[scenario])
        metadata_path = path.with_name(f"{path.stem}_meta.json")
        npz_hash = compute_file_sha256(path)
        json_hash = compute_file_sha256(metadata_path)
        if npz_hash in seen_digests:
            raise ValueError("Chọn ba dataset khác nhau cho TH1, TH2 và TH5.")
        seen_digests.add(npz_hash)
        bundle = load_cnn_bundle(path)
        arrays, meta, _ = bundle
        names = list(meta["modulations"])
        source_epsilon = float(meta["config"]["norm_epsilon"])
        if set(names) != CLASSES or (class_names is not None and names != class_names):
            raise ValueError(f"{scenario}: thứ tự nhãn QPSK, 16QAM và 64QAM phải khớp giữa các dataset.")
        if not math.isfinite(source_epsilon) or source_epsilon <= 0 or (
            epsilon is not None and not math.isclose(source_epsilon, epsilon, rel_tol=1e-12)
        ):
            raise ValueError(f"{scenario}: hệ số chuẩn hóa RMS không khớp giữa các dataset.")
        class_names, epsilon = names, source_epsilon
        sizes = {label: int(np.count_nonzero(arrays["splits"] == i))
                 for i, label in enumerate(("train", "val", "test"))}
        if not all(sizes.values()):
            raise ValueError(f"{scenario}: mỗi tập train, validation và test phải có mẫu.")
        if set(arrays["labels"][arrays["splits"] == 0]) != set(range(len(CLASSES))):
            raise ValueError(f"{scenario}: tập train phải có đủ ba lớp điều chế.")
        bundles[scenario] = bundle
        sources[scenario] = {
            "dataset_id": (dataset_ids or {}).get(scenario),
            "name": meta.get("dataset_name", path.stem),
            "data_path": stored_project_path(path),
            "npz_sha256": npz_hash, "json_sha256": json_hash,
            "window_length": int(arrays["A"].shape[-1]),
            "config": meta["config"], "split_counts": sizes,
        }
    model_options = {
        key: getattr(config, key) for key in (
            "conv1_channels", "conv1_kernel", "conv2_channels", "conv2_kernel",
            "fc1_units", "dropout_rate",
        )
    }
    device = resolve_device(config.device)
    directory.mkdir(parents=True, exist_ok=True)
    config.to_json(directory / "effective_config.json")
    manifest = {"scenario_datasets": sources, "class_mapping": class_names, "norm_epsilon": epsilon,
                "checkpoint_metric": "worst_val_macro_f1"}
    (directory / "scenario_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    metadata = {**sources["TH1"], **manifest}
    results = []
    for branch in config.branches:
        datasets = {}
        for scenario, source in sources.items():
            train, validation, _, _ = get_cnn_datasets(source["data_path"], branch, bundle=bundles[scenario])
            datasets[scenario] = (train, validation)
        for seed in config.training_seeds:
            set_seed(seed)
            initial = CNN1D(num_classes=len(class_names), architecture="multiscale_rescnn1d", **model_options).state_dict()
            result = train_single_branch(
                branch, seed, config, *datasets["TH1"], class_names, initial,
                directory, device, metadata, progress_callback, scenario_splits=datasets,
            )
            result["checkpoint_path"] = stored_project_path(result["checkpoint_path"])
            results.append(result)
            if result["status"] == "cancelled":
                break
        if results[-1]["status"] == "cancelled":
            break
    (directory / "training_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"status": results[-1]["status"], "results": results}


def evaluate_scenarios(run_dir, *, output_dir=None, device="auto", progress_callback=None):
    """Evaluate a fixed checkpoint per branch and seed on the three recorded test splits."""
    run_dir = resolve_project_path(run_dir)
    directory = resolve_project_path(output_dir) if output_dir is not None else run_dir
    manifest = json.loads((run_dir / "scenario_manifest.json").read_text(encoding="utf-8"))
    if manifest.get('storage') == 'ram':
        from Cnn.ram_benchmark import evaluate_ram_run
        return evaluate_ram_run(run_dir, output_dir=directory, device=device, progress_callback=progress_callback)
    sources = manifest["scenario_datasets"]
    checkpoints = sorted(run_dir.glob("branch_*/seed_*/best.pt"))
    if not checkpoints:
        raise FileNotFoundError("Lượt huấn luyện chưa có checkpoint.")
    rows = []
    total = len(checkpoints) * len(SCENARIOS)
    for scenario in SCENARIOS:
        source = sources[scenario]
        bundle = load_cnn_bundle(source["data_path"])
        for checkpoint in checkpoints:
            if progress_callback and progress_callback(len(rows), total) is False:
                raise RuntimeError("Đã hủy đánh giá CNN theo yêu cầu.")
            report = directory / "test_by_scenario" / scenario / checkpoint.parent.parent.name / checkpoint.parent.name
            result = evaluate_single_checkpoint(
                checkpoint, source["data_path"], device=device, bundle=bundle, report_dir=report, scenario=scenario,
            )
            if result["status"] != "success":
                raise ValueError(f"{scenario}: tập test trống.")
            confusion = np.loadtxt(report / "confusion_matrix_raw_test.csv", delimiter=",", dtype=int, ndmin=2)
            rows.append({
                "scenario": scenario, "dataset_id": source.get("dataset_id"),
                "dataset_name": source["name"], "branch": result["branch"], "seed": result["seed"],
                "accuracy": result["overall_accuracy"], "macro_f1": result["macro_f1"],
                "samples": result["total_samples"], "class_names": result["class_names"],
                "per_snr": result["per_snr"], "per_snr_channel": result["per_snr_channel"],
                "confusion_matrix": confusion.tolist(),
                "confusion_matrices_by_channel": {
                    channel: np.loadtxt(
                        report / f"confusion_matrix_raw_test_{channel}.csv", delimiter=",", dtype=int, ndmin=2,
                    ).tolist()
                    for channel in result["per_channel"]
                    if channel in {"awgn", "rayleigh"}
                },
            })
    summary = {"scenario_datasets": sources, "results": rows}
    (directory / "scenario_evaluation.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    fields = ["scenario", "dataset_id", "dataset_name", "branch", "seed", "accuracy", "macro_f1", "samples"]
    with (directory / "scenario_evaluation.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return summary
