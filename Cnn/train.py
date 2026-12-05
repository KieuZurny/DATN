"""
Training Module for CNN Modulation Recognition.

Implements:
- Controlled weight initialization so branches A/B/C start from identical initial weights.
- Independent training loops for each branch with RNG resets for shuffle and dropout.
- Early stopping based on validation loss.
- Batch-size-weighted epoch loss and accuracy aggregation.
- Numerical sanity checks (no NaN/Inf in loss or gradients).
- Standardized checkpoint saving (best.pt) without pickled model objects.

References:
- docs/specifications/cnn_build_prompt.md (Sections 4, 5, 6, 7)
"""

from __future__ import annotations

import copy
import csv
import json
import platform
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from Cnn.config import TrainConfig
from Cnn.data import (
    OFDMDataset,
    compute_file_sha256,
    create_dataloader,
    get_cnn_datasets,
    load_cnn_bundle,
)
from Cnn.model import CNN1D
from ofdm.project_paths import resolve_project_path, stored_project_path


def resolve_device(requested: str) -> torch.device:
    """Resolve compute device with strict error handling."""
    req = requested.lower().strip()
    if req == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        dev = torch.device("cuda")
    elif req == "cpu":
        dev = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported device '{requested}', must be one of ['auto', 'cpu', 'cuda']")
    return dev


def set_seed(seed: int) -> torch.Generator:
    """Set seeds across Python, NumPy, PyTorch (CPU and CUDA) and return DataLoader Generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def get_library_versions() -> Dict[str, str]:
    """Capture environment and library versions for auditability."""
    import sklearn

    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "sklearn": str(sklearn.__version__),
        "platform": platform.platform(),
    }


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Execute one training epoch.

    Returns:
        Tuple of (weighted_average_train_loss, weighted_average_train_accuracy).
    """
    model.train()
    total_loss_sum = 0.0
    total_correct = 0
    total_samples = 0

    for batch in dataloader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        current_bs = x.shape[0]

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Training loss exploded or became non-finite: {loss.item()}")

        loss.backward()

        # Check gradients
        for name, param in model.named_parameters():
            if param.grad is not None and not torch.all(torch.isfinite(param.grad)):
                raise FloatingPointError(f"Gradient of parameter '{name}' contains NaN or Inf")

        optimizer.step()

        preds = torch.argmax(logits, dim=-1)
        total_correct += int(torch.sum(preds == y).item())
        total_loss_sum += float(loss.item()) * current_bs
        total_samples += current_bs

    if total_samples == 0:
        raise ValueError("Training dataloader contains no samples")

    epoch_loss = total_loss_sum / total_samples
    epoch_acc = total_correct / total_samples
    return float(epoch_loss), float(epoch_acc)


def evaluate_split(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model on a dataset split with no_grad.

    Returns:
        Tuple of (weighted_average_loss, weighted_average_accuracy).
    """
    metrics = _validation_metrics(model, dataloader, criterion, device)
    return metrics["loss"], metrics["accuracy"]


def _validation_metrics(model, dataloader, criterion, device, class_count=None):
    model.eval()
    total_loss_sum = 0.0
    total_correct = 0
    total_samples = 0
    confusion = torch.zeros((class_count, class_count), dtype=torch.long, device=device) if class_count else None

    with torch.no_grad():
        for batch in dataloader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            current_bs = x.shape[0]

            logits = model(x)
            loss = criterion(logits, y)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Validation loss is non-finite: {loss.item()}")

            preds = torch.argmax(logits, dim=-1)
            if confusion is not None:
                confusion += torch.bincount(y * class_count + preds, minlength=class_count ** 2).reshape_as(confusion)
            total_correct += int(torch.sum(preds == y).item())
            total_loss_sum += float(loss.item()) * current_bs
            total_samples += current_bs

    if total_samples == 0:
        raise ValueError("Evaluation dataloader contains no samples")

    val_loss = total_loss_sum / total_samples
    val_acc = total_correct / total_samples
    metrics = {"loss": float(val_loss), "accuracy": float(val_acc)}
    if confusion is not None:
        support = confusion.sum(0) + confusion.sum(1)
        metrics["macro_f1"] = float((2.0 * confusion.diag() / support.clamp(min=1)).mean().item())
    return metrics


def _scenario_stream(
    loader: torch.utils.data.DataLoader,
    rounds: int,
    generator: Optional[torch.Generator] = None,
):
    """Yield `rounds` shuffled batches, cycling smaller datasets with uniform batch size."""
    if len(loader) >= rounds or not loader.batch_size:
        yield from loader
        return
    ds = loader.dataset
    n = len(ds)
    bs = min(int(loader.batch_size), n)
    needed = rounds * bs
    perms = []
    total = 0
    while total < needed:
        perms.append(torch.randperm(n, generator=generator))
        total += n
    indices = torch.cat(perms)[:needed]
    collate = loader.collate_fn
    for idx in range(rounds):
        chunk = indices[idx * bs : (idx + 1) * bs].tolist()
        yield collate([ds[i] for i in chunk])


def _balanced_batches(loaders, generator: Optional[torch.Generator] = None):
    """Visit each scenario once per round without small remainder batches on cycled datasets."""
    rounds = max(map(len, loaders.values()))
    streams = {name: iter(_scenario_stream(loader, rounds, generator)) for name, loader in loaders.items()}
    for _ in range(rounds):
        for name in loaders:
            yield next(streams[name])


def train_single_branch(
    branch: str,
    seed: int,
    config: TrainConfig,
    train_ds: OFDMDataset,
    val_ds: OFDMDataset,
    class_names: List[str],
    initial_state_dict: Dict[str, torch.Tensor],
    output_dir: Path,
    device: torch.device,
    metadata_info: Dict[str, Any],
    progress_callback: Optional[Callable[[Dict[str, Any]], bool]] = None,
    *,
    scenario_splits: Optional[Dict[str, Tuple[OFDMDataset, OFDMDataset]]] = None,
) -> Dict[str, Any]:
    """Train one branch; callback False cancels after saving the best completed epoch."""
    config.validate()
    if branch not in {"A", "B", "C"}:
        raise ValueError(f"Invalid branch: {branch}")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Training and validation datasets must both contain samples")
    if train_ds.branch != branch:
        raise ValueError(f"Training dataset branch {train_ds.branch} does not match {branch}")
    if val_ds.branch != branch:
        raise ValueError(f"Validation dataset branch {val_ds.branch} does not match {branch}")
    if train_ds.class_names != class_names or val_ds.class_names != class_names:
        raise ValueError("Training/validation class mappings do not match")
    if train_ds.L != val_ds.L:
        raise ValueError("Training and validation window lengths do not match")
    if set(train_ds.frame_ids.tolist()) & set(val_ds.frame_ids.tolist()):
        raise ValueError("Training and validation frame IDs overlap")
    branch_dir = output_dir / f"branch_{branch}" / f"seed_{seed}"
    if branch_dir.exists() and any(branch_dir.iterdir()):
        raise FileExistsError(f"Training output already contains results: {branch_dir}. Use a new output directory.")
    branch_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reset seed and generator for this branch so shuffle order and dropout are controlled
    gen = set_seed(seed)

    splits = scenario_splits or {"default": (train_ds, val_ds)}
    train_loaders = {
        name: create_dataloader(training, batch_size=config.batch_size, shuffle=True,
                                generator=gen, num_workers=config.num_workers)
        for name, (training, _) in splits.items()
    }
    val_loaders = {
        name: create_dataloader(validation, batch_size=config.batch_size, shuffle=False,
                                num_workers=config.num_workers)
        for name, (_, validation) in splits.items()
    }
    batches_per_scenario = max(map(len, train_loaders.values()))
    native_batches_per_scenario = {name: len(loader) for name, loader in train_loaders.items()}

    # 2. Instantiate model and load the exact shared initial state
    K = len(class_names)
    model = CNN1D(
        num_classes=K,
        in_channels=2,
        conv1_channels=config.conv1_channels,
        conv1_kernel=config.conv1_kernel,
        conv2_channels=config.conv2_channels,
        conv2_kernel=config.conv2_kernel,
        fc1_units=config.fc1_units,
        dropout_rate=config.dropout_rate,
    )
    model.load_state_dict(copy.deepcopy(initial_state_dict))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_model_state: Optional[Dict[str, torch.Tensor]] = None
    best_rank = (float("-inf"), float("-inf"))
    best_scenario_metrics = {}
    epochs_no_improve = 0
    stopping_rank = (float("-inf"), float("-inf"))
    status = "success"

    print(f"--- Training Branch {branch} (Seed {seed}) on {device} ---")
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, Classes: {class_names}")

    start_time = time.time()

    for epoch in range(1, config.max_epochs + 1):
        t0 = time.time()
        batches = _balanced_batches(train_loaders, gen) if scenario_splits else train_loaders["default"]
        train_loss, train_acc = train_one_epoch(model, batches, criterion, optimizer, device)
        scenario_metrics = {}
        if scenario_splits:
            scenario_metrics = {
                name: _validation_metrics(model, loader, criterion, device, K)
                for name, loader in val_loaders.items()
            }
            val_loss = sum(m["loss"] for m in scenario_metrics.values()) / len(scenario_metrics)
            val_acc = sum(m["accuracy"] for m in scenario_metrics.values()) / len(scenario_metrics)
            scores = [m["macro_f1"] for m in scenario_metrics.values()]
            rank = (min(scores), sum(scores) / len(scores))
        else:
            val_loss, val_acc = evaluate_split(model, val_loaders["default"], criterion, device)
            rank = (-val_loss, 0.0)
        epoch_dur = time.time() - t0

        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "time_sec": epoch_dur,
        }
        if scenario_splits:
            rec.update(val_macro_f1_worst=rank[0], val_macro_f1_mean=rank[1])
            for name, metrics in scenario_metrics.items():
                rec.update({f"{name}_val_{key}": value for key, value in metrics.items()})
                rec[f"{name}_train_batches"] = batches_per_scenario
                rec[f"{name}_native_batches"] = native_batches_per_scenario[name]

        print(
            f"  Epoch {epoch:02d}/{config.max_epochs:02d} [{epoch_dur:.2f}s] - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%",
            end="",
        )

        improved = rank > best_rank
        if improved:
            best_rank = rank
            best_scenario_metrics = scenario_metrics
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            best_model_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            print(" * [Best Worst-case Macro-F1]" if scenario_splits else " * [Best Validation Loss]")
        else:
            print()

        sig_primary = rank[0] - stopping_rank[0] > config.min_delta
        sig_tiebreak = (
            bool(scenario_splits)
            and rank[0] >= stopping_rank[0]
            and rank[1] - stopping_rank[1] > config.min_delta
        )
        if sig_primary or sig_tiebreak:
            stopping_rank = rank
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if scenario_splits:
            rec["best_epoch"] = best_epoch
        history.append(rec)

        # Account for the completed epoch before honoring cancellation, including
        # its best weights. Cancellation takes precedence over early stopping.
        if progress_callback is not None:
            cb_payload = dict(rec)
            cb_payload["branch"] = branch
            cb_payload["seed"] = seed
            cb_payload["max_epochs"] = config.max_epochs
            if progress_callback(cb_payload) is False:
                status = "cancelled"
                print(f"  [CANCELLED] Stop requested by caller at epoch {epoch}.")
                break

        if epochs_no_improve >= config.patience:
            print(f"  Early stopping triggered: no improvement for {config.patience} epochs.")
            break

    total_training_time = time.time() - start_time

    if best_model_state is None:
        best_model_state = copy.deepcopy(model.state_dict())
        best_epoch = len(history)
        best_val_loss = history[-1]["val_loss"]
        best_val_acc = history[-1]["val_acc"]

    # 3. Save best.pt checkpoint
    checkpoint_payload = {
        "state_dict": best_model_state,
        "model_config": {
            "num_classes": K,
            "in_channels": 2,
            "conv1_channels": config.conv1_channels,
            "conv1_kernel": config.conv1_kernel,
            "conv2_channels": config.conv2_channels,
            "conv2_kernel": config.conv2_kernel,
            "fc1_units": config.fc1_units,
            "dropout_rate": config.dropout_rate,
        },
        "class_mapping": class_names,
        "L": train_ds.L,
        "training_seed": seed,
        "branch": branch,
        "checkpoint_version": 1,
        "dataset_fingerprint": {
            "npz_sha256": metadata_info.get("npz_sha256"),
            "json_sha256": metadata_info.get("json_sha256"),
        },
        "training_config": config.to_dict(),
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "norm_info": {
            "type": "window_rms_unit_energy",
            "epsilon": float(metadata_info.get("norm_epsilon", 1e-12)),
            "formula": f"z / sqrt(mean(|z|^2) + {float(metadata_info.get('norm_epsilon', 1e-12))})",
            "contract": "Input tensors are already normalized in OFDM dataset; do not renormalize.",
        },
        "library_versions": get_library_versions(),
    }
    scenario_summary = {}
    if scenario_splits:
        scenario_summary = {
            "checkpoint_metric": "worst_val_macro_f1",
            "scenario_datasets": metadata_info["scenario_datasets"],
            "best_val_macro_f1_worst": best_rank[0],
            "best_val_macro_f1_mean": best_rank[1],
            "best_validation_by_scenario": best_scenario_metrics,
            "train_batches_per_scenario": {name: batches_per_scenario for name in splits},
            "native_batches_per_scenario": native_batches_per_scenario,
        }
        checkpoint_payload.update(scenario_summary)
    torch.save(checkpoint_payload, branch_dir / "best.pt")

    # 4. Save history files
    history_json_path = branch_dir / "history.json"
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    history_csv_path = branch_dir / "history.csv"
    with open(history_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # 5. Save run metadata
    run_meta = {
        "status": status,
        "branch": branch,
        "seed": seed,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_epochs_trained": len(history),
        "total_training_time_sec": total_training_time,
        "dataset_npz_sha256": metadata_info.get("npz_sha256"),
        "dataset_json_sha256": metadata_info.get("json_sha256"),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_frame_ids": train_ds.frame_ids.tolist(),
        "val_frame_ids": val_ds.frame_ids.tolist(),
        **scenario_summary,
    }
    with open(branch_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    return {
        "status": status,
        "branch": branch,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_epochs": len(history),
        "training_time_sec": total_training_time,
        "checkpoint_path": str(branch_dir / "best.pt"),
        **scenario_summary,
    }


def train_pipeline(
    data_path: str | Path,
    config: TrainConfig,
    output_dir: str | Path,
    progress_callback: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Dict[str, Any]:
    """Train requested branches/seeds, preserving partial results on callback cancellation."""
    config.validate()
    out_p = resolve_project_path(output_dir)
    if out_p.exists():
        if not out_p.is_dir():
            raise FileExistsError(f"Output path is not a directory: {out_p}")
        protected = [out_p / "effective_config.json", out_p / "training_summary.json"]
        protected.extend(out_p.glob("branch_*"))
        if any(p.exists() for p in protected):
            raise FileExistsError(f"Training output already contains results: {out_p}. Use a new output directory.")

    npz_p = resolve_project_path(data_path)
    json_p = npz_p.with_name(f"{npz_p.stem}_meta.json")
    metadata_info = {
        "npz_sha256": compute_file_sha256(npz_p),
        "json_sha256": compute_file_sha256(json_p) if json_p.is_file() else "N/A",
    }

    # Verify dataset train and val splits exist
    bundle = load_cnn_bundle(npz_p, validate=True)
    data_dict, meta, _ = bundle
    splits = data_dict["splits"]
    train_count = int(np.sum(splits == 0))
    val_count = int(np.sum(splits == 1))

    if train_count == 0:
        raise ValueError(f"Dataset {npz_p} has 0 train samples! Cannot train.")
    if val_count == 0:
        raise ValueError(f"Dataset {npz_p} has 0 validation samples! Cannot validate/checkpoint.")

    class_names = list(meta["modulations"])
    K = len(class_names)
    present_train = set(int(label) for label in np.unique(data_dict["labels"][splits == 0]))
    missing_train = [class_names[i] for i in range(K) if i not in present_train]
    if missing_train:
        raise ValueError(f"Training split is missing classes: {missing_train}")
    metadata_info["norm_epsilon"] = float(meta.get("config", {}).get("norm_epsilon", 1e-12))
    dev = resolve_device(config.device)
    out_p.mkdir(parents=True, exist_ok=True)
    config.to_json(out_p / "effective_config.json")
    with open(out_p / "dataset_manifest.json", "w", encoding="utf-8") as f:
        json.dump({
            "data_path": stored_project_path(npz_p),
            **metadata_info,
            "class_mapping": class_names,
            "window_length": int(data_dict["A"].shape[2]),
            "split_frame_ids": {
                name: data_dict["frame_ids"][splits == idx].tolist()
                for idx, name in enumerate(["train", "val", "test"])
            },
        }, f, indent=2)

    print("============================================================")
    print("                    STARTING CNN TRAINING                   ")
    print("============================================================")
    print(f"Data Path       : {npz_p}")
    print(f"Output Dir      : {out_p.resolve()}")
    print(f"Device Selected : {dev}")
    print(f"Branches        : {config.branches}")
    print(f"Seeds           : {config.training_seeds}")
    print(f"Epochs (max)    : {config.max_epochs} (patience={config.patience})")
    print(f"Classes (K={K}) : {class_names}")
    print(f"Samples         : Train={train_count}, Val={val_count}")
    print("============================================================\n")

    overall_results: List[Dict[str, Any]] = []
    status = "success"

    for seed in config.training_seeds:
        # Generate initial state dict once per seed using base model
        _ = set_seed(seed)
        base_init_model = CNN1D(
            num_classes=K,
            in_channels=2,
            conv1_channels=config.conv1_channels,
            conv1_kernel=config.conv1_kernel,
            conv2_channels=config.conv2_channels,
            conv2_kernel=config.conv2_kernel,
            fc1_units=config.fc1_units,
            dropout_rate=config.dropout_rate,
        )
        initial_weights = copy.deepcopy(base_init_model.state_dict())

        for branch in config.branches:
            train_ds, val_ds, _, _ = get_cnn_datasets(npz_p, branch=branch, validate=False, bundle=bundle)
            res = train_single_branch(
                branch=branch,
                seed=seed,
                config=config,
                train_ds=train_ds,
                val_ds=val_ds,
                class_names=class_names,
                initial_state_dict=initial_weights,
                output_dir=out_p,
                device=dev,
                metadata_info=metadata_info,
                progress_callback=progress_callback,
            )
            overall_results.append(res)
            print()
            if res["status"] == "cancelled":
                status = "cancelled"
                break
        if status == "cancelled":
            break

    summary_file = out_p / "training_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump([{**item, **({"checkpoint_path": stored_project_path(item["checkpoint_path"])}
                                 if item.get("checkpoint_path") else {})}
                   for item in overall_results], f, indent=2)

    print("============================================================")
    print("                CNN TRAINING CANCELLED                      " if status == "cancelled"
          else "                CNN TRAINING COMPLETED                      ")
    print("============================================================")
    for r in overall_results:
        print(
            f"Branch {r['branch']} | Seed {r['seed']} -> Best Epoch: {r['best_epoch']}, "
            f"Best Val Loss: {r['best_val_loss']:.4f}, Best Val Acc: {r['best_val_acc']*100:.2f}% "
            f"({r['total_epochs']} eps in {r['training_time_sec']:.1f}s)"
        )
    print(f"Summary saved to: {summary_file}")
    print("============================================================\n")

    return {
        "status": status,
        "output_dir": str(out_p),
        "results": overall_results,
    }
