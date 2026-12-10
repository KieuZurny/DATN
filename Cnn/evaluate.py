"""Checkpoint-safe CNN evaluation, fixed-class metrics, and seed comparisons."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
import torch
import torch.nn.functional as F
from torch.torch_version import TorchVersion

from Cnn.config import VALID_BRANCHES
from Cnn.data import (
    CNNBundle, OFDMDataset, compute_file_sha256, create_dataloader,
    get_single_split_dataset, load_cnn_bundle, validate_class_names,
)
from Cnn.model import CNN1D, benchmark_branch_pipeline_latency
from Cnn.plots import (
    plot_accuracy_vs_snr_comparison, plot_confusion_matrix,
    plot_loss_accuracy_curves,
)
from Cnn.train import resolve_device
from ofdm.config import OFDMConfig
from ofdm.project_paths import resolve_project_path


def load_model_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> Tuple[CNN1D, Dict[str, Any]]:
    """Load tensor weights and primitive metadata, including legacy TorchVersion values."""
    ckpt_p = resolve_project_path(checkpoint_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_p}")
    # Older runs stored torch.__version__ as this specific torch-provided str subclass.
    # Do not fall back to unrestricted pickle loading.
    with torch.serialization.safe_globals([TorchVersion]):
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "model_config" not in ckpt or "state_dict" not in ckpt:
        raise ValueError("Checkpoint must contain model_config and state_dict")
    m_cfg = ckpt["model_config"]
    if "class_mapping" in ckpt:
        names = validate_class_names(ckpt["class_mapping"])
        if len(names) != m_cfg["num_classes"]:
            raise ValueError("Checkpoint class mapping length differs from model output classes")
    arch = m_cfg.get("architecture")
    if arch is None:
        sd = ckpt["state_dict"]
        arch = (
            "se_rescnn1d"
            if "res1.paths.0.weight" in sd
            else ("multiscale_rescnn1d" if "stem_refine.0.weight" in sd else "legacy_cnn1d")
        )
    model = CNN1D(
        num_classes=m_cfg["num_classes"],
        in_channels=m_cfg.get("in_channels", 2),
        conv1_channels=m_cfg.get("conv1_channels", 64),
        conv1_kernel=m_cfg.get("conv1_kernel", 7),
        conv2_channels=m_cfg.get("conv2_channels", 128),
        conv2_kernel=m_cfg.get("conv2_kernel", 5),
        fc1_units=m_cfg.get("fc1_units", 64),
        dropout_rate=m_cfg.get("dropout_rate", 0.3),
        architecture=arch,
        moment_version=m_cfg.get('moment_version', 'absolute'),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def _normalized_confusion(cm: np.ndarray) -> np.ndarray:
    """Missing true-class rows are undefined, not measured zero recall."""
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(
        cm, row_sums, out=np.full(cm.shape, np.nan, dtype=float),
        where=row_sums > 0,
    )


def _per_class_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Compute per-class precision, recall, F1, and support with zero_division=0."""
    K = len(class_names)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(K)), zero_division=0,
    )
    return {
        class_names[k]: {
            "precision": float(prec[k]),
            "recall": float(rec[k]),
            "f1": float(f1[k]),
            "support": int(sup[k]),
        }
        for k in range(K)
    }


def evaluate_dataset(
    model: CNN1D,
    dataset: OFDMDataset,
    device: torch.device,
    class_names: List[str],
    majority_class_index: Optional[int] = None,
    *, batch_size: int = 64,
) -> Dict[str, Any]:
    """Evaluate logits in eval mode; majority class must be selected from training data."""
    class_names = validate_class_names(class_names)
    if dataset.class_names != class_names:
        raise ValueError("Class mapping mismatch between dataset and evaluation")
    N, K = len(dataset), len(class_names)
    if majority_class_index is not None and not 0 <= majority_class_index < K:
        raise ValueError("majority_class_index is outside the class mapping")
    if N == 0:
        return {
            "total_samples": 0, "num_classes": K, "class_names": class_names,
            "overall_accuracy": None, "macro_f1": None,
            "majority_baseline": None, "majority_class_index": majority_class_index,
            "random_baseline": 1.0 / K,
            "per_snr": {}, "per_channel": {}, "per_snr_channel": {},
            "per_class": {}, "per_class_by_channel": {},
            "predictions": [], "frame_ids": [], "targets": [],
            "confusion_matrix_raw": np.zeros((K, K), dtype=int),
            "confusion_matrix_norm": np.full((K, K), np.nan),
            "confusion_matrices_by_channel": {},
        }

    all_preds, all_targets, all_probs = [], [], []
    all_fids, all_snrs, all_channels = [], [], []
    loader = create_dataloader(dataset, batch_size=batch_size, shuffle=False)
    was_training = model.training
    model.to(device).eval()
    try:
        with torch.inference_mode():
            for batch in loader:
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                logits = model(x)
                if logits.shape != (len(x), K):
                    raise ValueError(f"Expected logits shape {(len(x), K)}, got {tuple(logits.shape)}")
                if not torch.all(torch.isfinite(logits)):
                    raise FloatingPointError("Evaluation logits contain NaN or Inf")
                probs = F.softmax(logits, dim=-1).cpu().numpy()
                all_preds.extend(np.argmax(probs, axis=-1).tolist())
                all_targets.extend(y.cpu().tolist())
                all_probs.extend(probs)
                all_fids.extend(int(fid) for fid in batch["frame_id"])
                all_snrs.extend(float(snr) for snr in batch["snr"])
                all_channels.extend(batch["channel_type"])
    finally:
        model.train(was_training)

    y_true, y_pred = np.asarray(all_targets, dtype=int), np.asarray(all_preds, dtype=int)
    snrs, channels = np.asarray(all_snrs), np.asarray(all_channels, dtype=object)
    cm_raw = confusion_matrix(y_true, y_pred, labels=list(range(K)))
    unique_snrs = [float(value) for value in np.unique(snrs)]
    unique_channels = sorted(set(all_channels))

    def accuracy_for(mask: np.ndarray) -> Dict[str, Any]:
        count = int(mask.sum())
        return {"accuracy": float(np.mean(y_true[mask] == y_pred[mask])) if count else None, "count": count}

    # Use exact stored nominal SNR values. Rounding followed by isclose can omit all
    # samples at valid fractional SNRs, while tolerances can count nearby bins twice.
    per_snr = {snr: accuracy_for(snrs == snr) for snr in unique_snrs}
    per_channel = {ch: accuracy_for(channels == ch) for ch in unique_channels}
    per_snr_channel = {
        ch: {snr: accuracy_for((channels == ch) & (snrs == snr)) for snr in unique_snrs}
        for ch in unique_channels
    }
    channel_confusions = {}
    per_class_by_channel = {}
    for ch in unique_channels:
        ch_mask = channels == ch
        cm = confusion_matrix(y_true[ch_mask], y_pred[ch_mask], labels=list(range(K)))
        channel_confusions[ch] = {"raw": cm, "normalized": _normalized_confusion(cm), "count": int(ch_mask.sum())}
        per_class_by_channel[ch] = _per_class_metrics(y_true[ch_mask], y_pred[ch_mask], class_names)
    per_class = _per_class_metrics(y_true, y_pred, class_names)

    predictions = []
    for index in range(N):
        record = {
            "frame_id": all_fids[index],
            "y_true": int(y_true[index]), "true_class": class_names[y_true[index]],
            "y_pred": int(y_pred[index]), "pred_class": class_names[y_pred[index]],
            "is_correct": bool(y_true[index] == y_pred[index]),
            "snr": float(snrs[index]), "channel_type": str(channels[index]),
        }
        record.update({f"prob_{name}": float(all_probs[index][k]) for k, name in enumerate(class_names)})
        predictions.append(record)
    return {
        "total_samples": N, "num_classes": K, "class_names": class_names,
        "overall_accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(K)), average="macro", zero_division=0)),
        "macro_f1_policy": "All configured classes; zero_division=0, including absent classes.",
        "majority_baseline": float(np.mean(y_true == majority_class_index)) if majority_class_index is not None else None,
        "majority_class_index": majority_class_index,
        "random_baseline": 1.0 / K,
        "per_snr": per_snr, "per_channel": per_channel, "per_snr_channel": per_snr_channel,
        "per_class": per_class, "per_class_by_channel": per_class_by_channel,
        "confusion_matrix_raw": cm_raw, "confusion_matrix_norm": _normalized_confusion(cm_raw),
        "confusion_matrices_by_channel": channel_confusions,
        "predictions": predictions, "frame_ids": all_fids, "targets": y_true.tolist(),
    }


def _verify_dataset_identity(
    ckpt: Dict[str, Any], checkpoint_path: Path, data_path: str | Path,
    metadata: Dict[str, Any], length: int,
    *, scenario: str | None = None,
) -> Dict[str, str]:
    """Require training provenance for experiment reevaluation; support recorded legacy hashes."""
    npz_path = resolve_project_path(data_path)
    json_path = npz_path.with_name(f"{npz_path.stem}_meta.json")
    fingerprint = ckpt.get("dataset_fingerprint")
    if fingerprint is None:
        legacy_path = checkpoint_path.parent / "run_metadata.json"
        if legacy_path.is_file():
            with open(legacy_path, encoding="utf-8") as handle:
                legacy = json.load(handle)
            fingerprint = {
                "npz_sha256": legacy.get("dataset_npz_sha256"),
                "json_sha256": legacy.get("dataset_json_sha256"),
            }
    if not isinstance(fingerprint, dict):
        raise ValueError("Dataset provenance missing: checkpoint needs dataset_fingerprint or legacy run_metadata.json hashes")
    actual = {}
    for key, path in (("npz_sha256", npz_path), ("json_sha256", json_path)):
        actual[key] = compute_file_sha256(path)
    scenario_datasets = ckpt.get("scenario_datasets")
    if scenario is not None:
        if not isinstance(scenario_datasets, dict) or scenario not in scenario_datasets:
            raise ValueError(f"Dataset provenance missing for {scenario}")
        candidates = [scenario_datasets[scenario]]
    elif isinstance(scenario_datasets, dict):
        candidates = scenario_datasets.values()
    else:
        candidates = [{**fingerprint, "window_length": ckpt.get("L")}]
    matches = [source for source in candidates if all(
        str(source.get(key, "")).lower() == digest.lower() for key, digest in actual.items()
    )]
    if not matches:
        raise ValueError(f"Dataset fingerprint mismatch for {npz_path.name}: dataset is not recorded in the checkpoint")
    if matches[0].get("window_length") != length:
        raise ValueError(f"Window length mismatch: checkpoint L={matches[0].get('window_length')} vs dataset L={length}")
    norm_info = ckpt.get("norm_info")
    if not isinstance(norm_info, dict) or norm_info.get("type") != "window_rms_unit_energy":
        raise ValueError("Normalization contract missing or unsupported in checkpoint")
    epsilon = norm_info.get("epsilon")
    if epsilon is None:
        # The original checkpoint stored the exact epsilon in a formula string.
        match = re.search(r"\+\s*([0-9.eE+-]+)\s*\)", norm_info.get("formula", ""))
        epsilon = float(match.group(1)) if match else None
    dataset_epsilon = metadata.get("config", {}).get("norm_epsilon")
    if (
        not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool)
        or not math.isfinite(epsilon) or epsilon <= 0
        or not isinstance(dataset_epsilon, (int, float)) or isinstance(dataset_epsilon, bool)
        or not math.isfinite(dataset_epsilon) or dataset_epsilon <= 0
        or not math.isclose(float(epsilon), float(dataset_epsilon), rel_tol=1e-12, abs_tol=0.0)
    ):
        raise ValueError("Normalization epsilon mismatch or missing between checkpoint and dataset")
    return actual


def _save_confusion(
    directory: Path, suffix: str, raw: np.ndarray, normalized: np.ndarray,
    classes: List[str], title: str, is_smoke: bool, count: int,
) -> None:
    np.savetxt(directory / f"confusion_matrix_raw_{suffix}.csv", raw, delimiter=",", fmt="%d")
    with open(directory / f"confusion_matrix_norm_{suffix}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for row in normalized:
            writer.writerow([f"{value:.8f}" if np.isfinite(value) else "N/A" for value in row])
    plot_confusion_matrix(
        raw, normalized, classes, directory / f"confusion_matrix_{suffix}.png",
        title=title, is_smoke=is_smoke, num_samples=count,
    )


def evaluate_single_checkpoint(
    checkpoint_path: str | Path, data_path: str | Path,
    split: str = "test", device: str = "auto",
    *,
    bundle: Optional[CNNBundle] = None,
    report_dir: str | Path | None = None,
    scenario: str | None = None,
) -> Dict[str, Any]:
    """Reevaluate against recorded provenance, optionally reusing a loaded bundle.

    A supplied bundle must be loaded/validated from data_path. Checkpoint SHA
    identity and normalization checks still run for every checkpoint.
    """
    if not isinstance(split, str) or split.strip().lower() not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, or test")
    split = split.strip().lower()
    ckpt_p = resolve_project_path(checkpoint_path)
    run_dir = resolve_project_path(report_dir) if report_dir is not None else ckpt_p.parent
    dev = resolve_device(device)
    model, ckpt = load_model_checkpoint(ckpt_p, dev)
    branch, seed = ckpt.get("branch"), ckpt.get("training_seed", 0)
    if branch not in VALID_BRANCHES:
        raise ValueError(f"Invalid checkpoint branch: {branch}")
    if bundle is None:
        bundle = load_cnn_bundle(data_path)
    data, metadata, _ = bundle
    ds, dataset_classes = get_single_split_dataset(
        data_path, branch=branch, split=split, bundle=bundle,
    )
    if ckpt.get("class_mapping") != dataset_classes:
        raise ValueError(f"Class mapping mismatch! Checkpoint classes={ckpt.get('class_mapping')} vs Dataset classes={dataset_classes}")
    fingerprint = _verify_dataset_identity(ckpt, ckpt_p, data_path, metadata, ds.L, scenario=scenario)
    if len(ds) == 0:
        message = f"Dataset {data_path} split '{split}' has 0 samples! Cannot evaluate."
        print(f"[WARNING] {message}")
        return {"status": "empty_split", "message": message, "branch": branch, "seed": seed, "split": split, "total_samples": 0}
    training_labels = data["labels"][data["splits"] == 0]
    if not len(training_labels):
        raise ValueError("Training split is empty; cannot determine the training-majority baseline")
    majority_class = int(np.argmax(np.bincount(training_labels, minlength=len(dataset_classes))))
    result = evaluate_dataset(model, ds, dev, dataset_classes, majority_class_index=majority_class)
    is_smoke = len(ds) < 100
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / f"predictions_{split}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["branch", "seed"] + list(result["predictions"][0]))
        writer.writeheader()
        writer.writerows({"branch": branch, "seed": seed, **record} for record in result["predictions"])
    _save_confusion(
        run_dir, split, result["confusion_matrix_raw"], result["confusion_matrix_norm"],
        dataset_classes, f"Branch {branch} (Seed {seed}) - {split.upper()}", is_smoke, len(ds),
    )
    for channel, matrices in result["confusion_matrices_by_channel"].items():
        # Channel strings originate in metadata; use a safe filename component.
        safe_channel = re.sub(r"[^A-Za-z0-9_-]", "_", channel)
        _save_confusion(
            run_dir, f"{split}_{safe_channel}", matrices["raw"], matrices["normalized"],
            dataset_classes, f"Branch {branch} - {channel} - {split.upper()}",
            is_smoke, matrices["count"],
        )
    history_path = ckpt_p.parent / "history.json"
    if history_path.is_file():
        with open(history_path, encoding="utf-8") as handle:
            history = json.load(handle)
        plot_loss_accuracy_curves(history, run_dir / "training_curves.png", branch, seed)
    metrics = {
        key: result[key] for key in (
            "total_samples", "num_classes", "class_names", "overall_accuracy", "macro_f1",
            "macro_f1_policy", "majority_baseline", "majority_class_index", "random_baseline",
            "per_snr", "per_channel", "per_snr_channel", "per_class", "per_class_by_channel",
        )
    }
    metrics.update({
        "branch": branch, "seed": seed, "split": split,
        "dataset_fingerprint": fingerprint, "missing_confusion_rows": [
            dataset_classes[index] for index in np.flatnonzero(result["confusion_matrix_raw"].sum(axis=1) == 0)
        ],
    })
    with open(run_dir / f"metrics_{split}.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=False)
    with open(run_dir / f"per_class_metrics_{split}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["branch", "seed", "split", "scope", "class_name", "precision", "recall", "f1", "support"],
        )
        writer.writeheader()
        for cname, cvals in result["per_class"].items():
            writer.writerow({"branch": branch, "seed": seed, "split": split, "scope": "overall", "class_name": cname, **cvals})
        for ch_name, ch_map in result["per_class_by_channel"].items():
            for cname, cvals in ch_map.items():
                writer.writerow({"branch": branch, "seed": seed, "split": split, "scope": ch_name, "class_name": cname, **cvals})
    with open(run_dir / f"metrics_by_group_{split}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["branch", "seed", "snr", "channel_type", "count", "accuracy"])
        writer.writeheader()
        for channel, snr_values in result["per_snr_channel"].items():
            for snr, group in snr_values.items():
                writer.writerow({"branch": branch, "seed": seed, "snr": snr, "channel_type": channel, **group})
    return {
        "status": "success", "branch": branch, "seed": seed, "split": split,
        **metrics, "frame_ids": result["frame_ids"], "targets": result["targets"],
        "model_config": ckpt["model_config"],
        "run_dir": str(run_dir),
        **({"checkpoint_path": str(ckpt_p)} if report_dir is not None else {}),
    }


def _mean_std(values: List[float]) -> Dict[str, Any]:
    """Population standard deviation of the explicitly listed training seeds."""
    return {
        "mean": float(np.mean(values)) if values else None,
        "std": float(np.std(values, ddof=0)) if values else None,
        "seed_count": len(values),
    }


def evaluate_run_directory(
    run_dir: str | Path, data_path: str | Path,
    split: str = "test", device: str = "auto",
    *,
    measure_latency: bool = True,
    latency_warmup: int = 10,
    latency_runs: int = 50,
) -> Dict[str, Any]:
    """Evaluate all runs; compare aligned frames, aggregate seed means/std, and benchmark latency."""
    directory = resolve_project_path(run_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Run directory not found: {directory}")
    checkpoints = sorted(directory.rglob("best.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No 'best.pt' checkpoints found inside {directory}")
    bundle = load_cnn_bundle(data_path)
    multi_scenario = (directory / "scenario_manifest.json").is_file()
    if multi_scenario:
        directory = directory / "evaluations" / compute_file_sha256(data_path)
    results: Dict[str, Dict[str, Any]] = {}
    signature = None
    for checkpoint in checkpoints:
        evaluation_options = {"report_dir": directory / checkpoint.parent.parent.name / checkpoint.parent.name} if multi_scenario else {}
        result = evaluate_single_checkpoint(checkpoint, data_path, split=split, device=device, bundle=bundle, **evaluation_options)
        if result["status"] == "empty_split":
            continue
        key = f"{result['branch']}_seed{result['seed']}"
        if key in results:
            raise ValueError(f"Duplicate branch/seed in run directory: {key}")
        current_signature = (result["class_names"], result["frame_ids"], result["targets"], result["model_config"])
        if signature is not None and current_signature != signature:
            raise ValueError("Comparison requires identical ordered frame IDs, labels, class mapping, and model architecture")
        signature = current_signature
        results[key] = result
        print(f"Branch {result['branch']} seed {result['seed']}: accuracy={result['overall_accuracy']:.4f}, macro-F1={result['macro_f1']:.4f}, N={result['total_samples']}")
    if not results:
        return {"status": "empty_split", "message": f"Split '{split}' has 0 samples", "results": {}}

    aggregated = {}
    branches = sorted({result["branch"] for result in results.values()})
    seed_sets = {
        branch: {result["seed"] for result in results.values() if result["branch"] == branch}
        for branch in branches
    }
    if any(seeds != seed_sets[branches[0]] for seeds in seed_sets.values()):
        raise ValueError(f"Comparison requires the same training seeds for every branch; got {seed_sets}")
    for branch in branches:
        branch_results = [result for result in results.values() if result["branch"] == branch]
        snr_values = sorted({float(snr) for result in branch_results for snr in result["per_snr"]})
        channels = sorted({channel for result in branch_results for channel in result["per_channel"]})
        per_snr = {}
        per_snr_channel = {channel: {} for channel in channels}
        per_channel = {}
        for snr in snr_values:
            values = [result["per_snr"][snr]["accuracy"] for result in branch_results if result["per_snr"].get(snr, {}).get("accuracy") is not None]
            per_snr[snr] = _mean_std(values)
        for channel in channels:
            per_channel[channel] = _mean_std([
                result["per_channel"][channel]["accuracy"] for result in branch_results
                if result["per_channel"].get(channel, {}).get("accuracy") is not None
            ])
            for snr in snr_values:
                values = [
                    result["per_snr_channel"][channel][snr]["accuracy"]
                    for result in branch_results
                    if result["per_snr_channel"].get(channel, {}).get(snr, {}).get("accuracy") is not None
                ]
                per_snr_channel[channel][snr] = _mean_std(values)
        per_class_agg = {}
        if all("per_class" in result for result in branch_results):
            for cname in branch_results[0]["class_names"]:
                per_class_agg[cname] = {
                    metric_key: _mean_std([result["per_class"][cname][metric_key] for result in branch_results])
                    for metric_key in ("precision", "recall", "f1")
                }
                per_class_agg[cname]["support"] = int(branch_results[0]["per_class"][cname]["support"])
        aggregated[branch] = {
            "seeds": [result["seed"] for result in branch_results], "std_ddof": 0,
            "overall_accuracy": _mean_std([result["overall_accuracy"] for result in branch_results]),
            "macro_f1": _mean_std([result["macro_f1"] for result in branch_results]),
            "per_snr": per_snr, "per_channel": per_channel, "per_snr_channel": per_snr_channel,
            **({"per_class": per_class_agg} if per_class_agg else {}),
        }

    first = next(iter(results.values()))
    count, K = first["total_samples"], first["num_classes"]
    channels = sorted({channel for result in results.values() for channel in result["per_channel"]})
    for scope in ["overall", *channels]:
        curves, deviations = {}, {}
        for branch, summary in aggregated.items():
            groups = summary["per_snr"] if scope == "overall" else summary["per_snr_channel"].get(scope, {})
            curves[branch] = {snr: group["mean"] for snr, group in groups.items()}
            deviations[branch] = {snr: group["std"] for snr, group in groups.items()}
        safe_scope = re.sub(r"[^A-Za-z0-9_-]", "_", scope)
        scope_count = count if scope == "overall" else first["per_channel"].get(scope, {}).get("count", 0)
        plot_accuracy_vs_snr_comparison(
            branch_snr_data=curves, branch_snr_std=deviations,
            output_path=directory / f"accuracy_vs_snr_{safe_scope}_{split}.png",
            title=f"Accuracy vs SNR ({scope}; seed mean +/- population std)",
            num_classes=K, is_smoke=count < 100, num_samples=scope_count,
        )
    with open(directory / f"summary_comparison_{split}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["branch", "seed", "split", "samples", "accuracy", "macro_f1"])
        writer.writeheader()
        for result in results.values():
            writer.writerow({
                "branch": result["branch"], "seed": result["seed"], "split": result["split"],
                "samples": result["total_samples"], "accuracy": result["overall_accuracy"],
                "macro_f1": result["macro_f1"],
            })
    with open(directory / f"summary_aggregate_{split}.json", "w", encoding="utf-8") as handle:
        json.dump(aggregated, handle, indent=2, allow_nan=False)
    with open(directory / f"summary_aggregate_{split}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["branch", "metric", "mean", "std", "seed_count", "std_ddof"])
        writer.writeheader()
        for branch, summary in aggregated.items():
            for metric in ("overall_accuracy", "macro_f1"):
                writer.writerow({"branch": branch, "metric": metric, **summary[metric], "std_ddof": 0})
    if any("per_class" in summary for summary in aggregated.values()):
        with open(directory / f"summary_per_class_{split}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["branch", "class_name", "metric", "mean", "std", "seed_count", "support"],
            )
            writer.writeheader()
            for branch, summary in aggregated.items():
                for cname, cdict in summary.get("per_class", {}).items():
                    for metric_key in ("precision", "recall", "f1"):
                        writer.writerow({
                            "branch": branch,
                            "class_name": cname,
                            "metric": metric_key,
                            **cdict[metric_key],
                            "support": cdict["support"],
                        })

    latency_results: Dict[str, Any] = {}
    if measure_latency and latency_runs > 0 and all("run_dir" in r for r in results.values()):
        dev = resolve_device(device)
        _, metadata, _ = bundle
        raw_ofdm_cfg = metadata.get("config")
        ofdm_cfg: Optional[OFDMConfig] = None
        if isinstance(raw_ofdm_cfg, dict):
            try:
                ofdm_cfg = OFDMConfig.from_dict(raw_ofdm_cfg, strict=False)
            except Exception:
                ofdm_cfg = None
        window_len = int(bundle[0]["A"].shape[2])
        if ofdm_cfg is None or ofdm_cfg.payload_window_length == window_len:
            for branch in branches:
                rep_result = next(r for r in results.values() if r["branch"] == branch)
                ckpt_file = Path(rep_result.get("checkpoint_path") or Path(rep_result["run_dir"]) / "best.pt")
                if ckpt_file.is_file():
                    model_inst, _ = load_model_checkpoint(ckpt_file, dev)
                    latency_results[branch] = benchmark_branch_pipeline_latency(
                        model=model_inst,
                        branch=branch,
                        ofdm_config=ofdm_cfg,
                        device=dev,
                        num_warmup=latency_warmup,
                        num_runs=latency_runs,
                    )
        if latency_results:
            with open(directory / f"latency_benchmark_{split}.json", "w", encoding="utf-8") as handle:
                json.dump(latency_results, handle, indent=2, allow_nan=False)
            with open(directory / f"latency_comparison_{split}.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "branch", "device", "num_params", "window_length",
                        "cnn_mean_ms", "cnn_p50_ms", "cnn_p95_ms",
                        "pipeline_mean_ms", "pipeline_p50_ms", "pipeline_p95_ms",
                        "dsp_overhead_mean_ms", "num_runs", "steps_included",
                    ],
                )
                writer.writeheader()
                for branch, linfo in latency_results.items():
                    writer.writerow({
                        "branch": branch,
                        "device": linfo["device"],
                        "num_params": linfo["num_params"],
                        "window_length": linfo["window_length"],
                        "cnn_mean_ms": linfo["cnn_forward"]["mean_ms"],
                        "cnn_p50_ms": linfo["cnn_forward"]["p50_ms"],
                        "cnn_p95_ms": linfo["cnn_forward"]["p95_ms"],
                        "pipeline_mean_ms": linfo["branch_pipeline"]["mean_ms"],
                        "pipeline_p50_ms": linfo["branch_pipeline"]["p50_ms"],
                        "pipeline_p95_ms": linfo["branch_pipeline"]["p95_ms"],
                        "dsp_overhead_mean_ms": linfo["dsp_overhead_mean_ms"],
                        "num_runs": linfo["num_runs"],
                        "steps_included": linfo["steps_included"],
                    })

    return {"status": "success", "results": results, "aggregated": aggregated, "latency": latency_results}
