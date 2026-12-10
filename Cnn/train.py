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
    use_amp = device.type == "cuda"
    scaler = None
    if use_amp:
        scaler = getattr(optimizer, "_amp_scaler", None)
        if scaler is None:
            scaler = torch.amp.GradScaler("cuda")
            setattr(optimizer, "_amp_scaler", scaler)

    for batch in dataloader:
        x = batch["x"].to(device, non_blocking=use_amp)
        y = batch["y"].to(device, non_blocking=use_amp)
        current_bs = x.shape[0]

        optimizer.zero_grad(set_to_none=True)
        micro = 128 if use_amp and getattr(model, "architecture", "") == "se_rescnn1d" else current_bs
        pieces, losses = [], []
        for start in range(0, current_bs, micro):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits_piece = model(x[start : start + micro])
                chunk_loss = criterion(logits_piece.float(), y[start : start + micro]) * len(logits_piece) / current_bs
            if not torch.isfinite(chunk_loss):
                raise FloatingPointError("Non-finite training loss")
            if use_amp and scaler is not None:
                scaler.scale(chunk_loss).backward()
            else:
                chunk_loss.backward()
            pieces.append(logits_piece.detach())
            losses.append(chunk_loss.detach())
        logits = torch.cat(pieces)
        loss = torch.stack(losses).sum()

        if use_amp and scaler is not None:
            scaler.unscale_(optimizer)
            if getattr(model, "architecture", "") == "se_rescnn1d":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            max_norm = 1.0 if getattr(model, "architecture", "") == "se_rescnn1d" else float("inf")
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Gradient contains NaN or Inf")
            optimizer.step()

        preds = torch.argmax(logits, dim=-1)
        total_correct += int(torch.sum(preds == y).item())
        total_loss_sum += float(loss.item()) * current_bs
        total_samples += current_bs
        del batch, x, y, logits, loss, pieces, losses, logits_piece, chunk_loss, preds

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

    use_amp = device.type == "cuda"
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        for batch in dataloader:
            x = batch["x"].to(device, non_blocking=use_amp)
            y = batch["y"].to(device, non_blocking=use_amp)
            current_bs = x.shape[0]

            logits = model(x)
            loss = criterion(logits.float(), y)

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
    ds = loader.dataset
    if isinstance(ds, OFDMDataset) and loader.num_workers == 0 and loader.batch_size:
        n = len(ds)
        bs = min(int(loader.batch_size), n)
        if len(loader) >= rounds:
            perm = torch.randperm(n, generator=generator)
            for start in range(0, n, bs):
                sel = perm[start : start + bs]
                yield {"x": ds.tensors[sel], "y": ds.labels[sel]}
            return
        needed = rounds * bs
        perms, total = [], 0
        while total < needed:
            perms.append(torch.randperm(n, generator=generator))
            total += n
        indices = torch.cat(perms)[:needed]
        for idx in range(rounds):
            sel = indices[idx * bs : (idx + 1) * bs]
            yield {"x": ds.tensors[sel], "y": ds.labels[sel]}
        return
    if len(loader) >= rounds or not loader.batch_size:
        yield from loader
        return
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
    dynamic_stream=None,
    persistent_dir=None,
) -> Dict[str, Any]:
    """Train one branch; callback False cancels after saving the best completed epoch."""
    config.validate()
    if branch not in {"A", "B", "C"}:
        raise ValueError(f"Invalid branch: {branch}")
    if (len(train_ds) == 0 and not dynamic_stream) or len(val_ds) == 0:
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
    train_loaders = {} if dynamic_stream else {
        name: create_dataloader(training, batch_size=config.batch_size, shuffle=True,
                                generator=gen, num_workers=config.num_workers)
        for name, (training, _) in splits.items()
    }
    val_bs = min(config.batch_size, 128) if (device.type == 'cuda' and metadata_info.get('architecture') == 'se_rescnn1d') else config.batch_size
    val_loaders = {
        name: create_dataloader(validation, batch_size=val_bs, shuffle=False,
                                num_workers=config.num_workers)
        for name, (_, validation) in splits.items()
    }
    batches_per_scenario = max(map(len, train_loaders.values()), default=0)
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
        architecture=metadata_info.get('architecture', 'multiscale_rescnn1d'),
    )
    model.load_state_dict(copy.deepcopy(initial_state_dict))
    model = model.to(device)

    train_criterion = nn.CrossEntropyLoss(label_smoothing=0.05) if dynamic_stream else nn.CrossEntropyLoss()
    val_criterion = nn.CrossEntropyLoss()
    optimizer = (optim.AdamW if dynamic_stream else optim.Adam)(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = (
        optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.max_epochs, eta_min=config.learning_rate * 0.01
        )
        if config.max_epochs > 1
        else None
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
    previous = None
    start_epoch = 1
    initial_epochs = 0
    if persistent_dir is not None:
        from Cnn.ram_state import load_branch, atomic_save, epoch_payload
        previous = load_branch(Path(persistent_dir).parent, branch)
        if previous:
            model.load_state_dict(previous['state_dict'])
            if previous.get('optimizer_state_dict') and previous.get('optimizer_name') == 'AdamW':
                optimizer.load_state_dict(previous['optimizer_state_dict'])
                for group in optimizer.param_groups:
                    group['lr'] = config.learning_rate
            history = list(previous.get('history', []))
            best_rank = tuple(previous.get('best_rank',best_rank))
            best_epoch = previous.get('best_epoch',0)
            best_val_loss, best_val_acc = previous.get('best_val_loss',float('inf')), previous.get('best_val_acc',0.)
            best_scenario_metrics = previous.get('best_validation_by_scenario',{})
            best_model_state = previous.get('best_state_dict') or previous['state_dict']
            initial_epochs = previous.get('total_epochs',len(history))
            start_epoch = max(initial_epochs+1,previous.get('next_epoch',1))
            dynamic_stream.total = previous.get('total_frames_seen',0)
            if best_epoch>0 and not (Path(persistent_dir)/'best.pt').exists():
                atomic_save({**previous,'state_dict':best_model_state},Path(persistent_dir)/'best.pt')
        def save_persistent(epoch, next_epoch, improved=False):
            atomic_save({'next_epoch':next_epoch},Path(persistent_dir)/'stream_cursor.json',json_file=True)
            payload = epoch_payload(model,branch,seed,metadata_info,dynamic_stream,history,optimizer,
                best_model_state,best_rank,best_epoch,best_val_loss,best_val_acc,best_scenario_metrics,epoch,next_epoch)
            if improved:
                best_payload = {**payload,'state_dict':best_model_state}
                atomic_save(best_payload,Path(persistent_dir)/'best.pt')
                report_path=Path(persistent_dir).parent/'scenario_evaluation.json'
                if report_path.exists():
                    report=json.loads(report_path.read_text(encoding='utf-8'))
                    report['results']=[r for r in report.get('results',[]) if r['branch']!=branch]
                    atomic_save(report,report_path,json_file=True)
            atomic_save(payload,Path(persistent_dir)/'latest.pt')
            atomic_save(history,Path(persistent_dir)/'history.json',json_file=True)

    print(f"--- Training Branch {branch} (Seed {seed}) on {device} ---")
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, Classes: {class_names}")

    start_time = time.time()

    for epoch in range(start_epoch, start_epoch + config.max_epochs):
        if persistent_dir is not None and (previous is not None or history):
            # Reserve the stream epoch before generating data; interrupted epochs are never replayed.
            atomic_save({'next_epoch': epoch + 1}, Path(persistent_dir) / 'stream_cursor.json', json_file=True)
        t0 = time.time()
        batches = dynamic_stream.batches(epoch) if dynamic_stream else (_balanced_batches(train_loaders, gen) if scenario_splits else train_loaders["default"])
        try:
            train_loss, train_acc = train_one_epoch(model, batches, train_criterion, optimizer, device)
        except RuntimeError as exc:
            if dynamic_stream and 'cancelled' in str(exc).lower() and history:
                status = 'cancelled'
                if persistent_dir is not None:
                    prev_state = load_branch(Path(persistent_dir).parent, branch)
                    if prev_state:
                        dynamic_stream.total = prev_state['total_frames_seen']
                break
            raise
        scenario_metrics = {}
        if scenario_splits:
            scenario_metrics = {
                name: _validation_metrics(model, loader, val_criterion, device, K)
                for name, loader in val_loaders.items()
            }
            val_loss = sum(m["loss"] for m in scenario_metrics.values()) / len(scenario_metrics)
            val_acc = sum(m["accuracy"] for m in scenario_metrics.values()) / len(scenario_metrics)
            scores = [m["macro_f1"] for m in scenario_metrics.values()]
            rank = (min(scores), sum(scores) / len(scores))
        else:
            val_loss, val_acc = evaluate_split(model, val_loaders["default"], val_criterion, device)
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
        if dynamic_stream:
            rec.update(total_generated_frames=dynamic_stream.total, cumulative_train_frames=dynamic_stream.total,
                       peak_vram_mb=(torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == 'cuda' else 0.0))
        if scenario_splits:
            rec.update(val_macro_f1_worst=rank[0], val_macro_f1_mean=rank[1])
            for name, metrics in scenario_metrics.items():
                rec.update({f"{name}_val_{key}": value for key, value in metrics.items()})
                rec[f"{name}_train_batches"] = 0 if dynamic_stream else batches_per_scenario
                rec[f"{name}_native_batches"] = 0 if dynamic_stream else native_batches_per_scenario[name]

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
        if scheduler is not None and getattr(optimizer, "_opt_called", False):
            scheduler.step()
        if persistent_dir is not None:
            save_persistent(len(history), epoch + 1, improved)

        # Account for the completed epoch before honoring cancellation, including
        # its best weights. Cancellation takes precedence over early stopping.
        if progress_callback is not None:
            cb_payload = dict(rec)
            cb_payload["branch"] = branch
            cb_payload["seed"] = seed
            cb_payload["max_epochs"] = config.max_epochs
            cb_payload['session_epoch'] = epoch-start_epoch+1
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
            "architecture": model.architecture,
            "num_classes": K,
            "in_channels": 2,
            "moment_version": getattr(model, "moment_version", "absolute"),
            "conv1_channels": model.conv1_channels,
            "conv1_kernel": config.conv1_kernel,
            "conv2_channels": model.conv2_channels,
            "conv2_kernel": config.conv2_kernel,
            "fc1_units": model.fc1_units,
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
            "train_batches_per_scenario": {name: 0 if dynamic_stream else batches_per_scenario for name in splits},
            "native_batches_per_scenario": {name: 0 for name in splits} if dynamic_stream else native_batches_per_scenario,
        }
        checkpoint_payload.update(scenario_summary)
    if dynamic_stream:
        extra = {'training_mode': 'dynamic', 'architecture': model.architecture,
                 'dynamic_stream_manifest': dynamic_stream.manifest,
                 'total_generated_frames': dynamic_stream.total,
                 'cumulative_train_frames': dynamic_stream.total,
                 'peak_vram_mb': max(r['peak_vram_mb'] for r in history)}
        checkpoint_payload.update(extra)
        scenario_summary.update(extra)
    checkpoint_path = Path(persistent_dir)/'best.pt' if persistent_dir is not None else branch_dir/'best.pt'
    if persistent_dir is None:
        torch.save(checkpoint_payload, checkpoint_path)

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
    if persistent_dir is not None:
        atomic_save(run_meta,Path(persistent_dir)/'run_metadata.json',json_file=True)

    return {
        "status": status,
        "branch": branch,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_epochs": len(history),
        "training_time_sec": total_training_time,
        "checkpoint_path": str(checkpoint_path),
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
            architecture="multiscale_rescnn1d",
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
