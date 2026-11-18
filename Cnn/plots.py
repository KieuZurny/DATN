"""
Plotting and Visualization Module for CNN Modulation Recognition.

Implements non-GUI matplotlib figures:
- Training and validation loss & accuracy curves over epochs.
- Accuracy vs SNR curves for branches A, B, C (overall, AWGN-only, Rayleigh-only).
- Confusion matrices (raw counts and row-normalized recall percentages).
- Uniform random baseline (1/K) and majority baseline annotations.
- Explicit 'Smoke Test' labeling when operating on small test batches.

References:
- docs/specifications/cnn_build_prompt.md (Sections 6, 7)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

# Set headless backend and safe local cache
os.environ.setdefault("MPLCONFIGDIR", str(Path(".tmp/matplotlib").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_loss_accuracy_curves(
    history: List[Dict[str, Any]],
    output_path: str | Path,
    branch: str,
    seed: int,
) -> None:
    """Plot training and validation loss & accuracy curves across epochs."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] * 100 for h in history]
    val_acc = [h["val_acc"] * 100 for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss subplot
    ax1.plot(epochs, train_loss, "o-", label="Train Loss", color="#1f77b4")
    ax1.plot(epochs, val_loss, "s--", label="Val Loss", color="#ff7f0e")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross Entropy Loss")
    ax1.set_title(f"Branch {branch} (Seed {seed}) - Loss")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    # Accuracy subplot
    ax2.plot(epochs, train_acc, "o-", label="Train Acc", color="#1f77b4")
    ax2.plot(epochs, val_acc, "s--", label="Val Acc", color="#ff7f0e")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title(f"Branch {branch} (Seed {seed}) - Accuracy")
    ax2.set_ylim(-5, 105)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_p, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(
    cm_raw: np.ndarray,
    cm_norm: np.ndarray,
    class_names: List[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
    is_smoke: bool = False,
    num_samples: Optional[int] = None,
) -> None:
    """Plot raw and normalized confusion matrices side-by-side."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    K = len(class_names)
    cm_raw = np.asarray(cm_raw)
    cm_norm = np.asarray(cm_norm, dtype=float).copy()
    if cm_raw.shape != (K, K) or cm_norm.shape != (K, K):
        raise ValueError("Confusion matrix shapes must match the class mapping")
    # A class absent from this split has undefined recall, not measured 0%.
    cm_norm[cm_raw.sum(axis=1) == 0, :] = np.nan
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    subtitle = title
    if is_smoke:
        subtitle += f" [Smoke Test: N={num_samples}]" if num_samples else " [Smoke Test]"

    # Subplot 1: Raw counts
    im1 = ax1.imshow(cm_raw, interpolation="nearest", cmap=plt.cm.Blues)
    ax1.set_title(f"{subtitle}\n(Sample Counts)")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    tick_marks = np.arange(K)
    ax1.set_xticks(tick_marks)
    ax1.set_xticklabels(class_names, rotation=30)
    ax1.set_yticks(tick_marks)
    ax1.set_yticklabels(class_names)
    ax1.set_ylabel("True Modulation")
    ax1.set_xlabel("Predicted Modulation")

    thresh1 = cm_raw.max() / 2.0 if cm_raw.max() > 0 else 1.0
    for i in range(K):
        for j in range(K):
            val = cm_raw[i, j]
            color = "white" if val > thresh1 else "black"
            ax1.text(j, i, f"{int(val)}", ha="center", va="center", color=color, fontweight="bold")

    # Subplot 2: Row-normalized (Recall)
    normalized_cmap = plt.cm.Greens.with_extremes(bad="#dddddd")
    im2 = ax2.imshow(np.ma.masked_invalid(cm_norm * 100), interpolation="nearest", cmap=normalized_cmap, vmin=0, vmax=100)
    ax2.set_title(f"{subtitle}\n(Row Normalized - Recall %)")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    ax2.set_xticks(tick_marks)
    ax2.set_xticklabels(class_names, rotation=30)
    ax2.set_yticks(tick_marks)
    ax2.set_yticklabels(class_names)
    ax2.set_ylabel("True Modulation")
    ax2.set_xlabel("Predicted Modulation")

    thresh2 = 50.0
    for i in range(K):
        for j in range(K):
            val = cm_norm[i, j] * 100.0
            color = "white" if val > thresh2 else "black"
            label = f"{val:.1f}%" if np.isfinite(val) else "N/A"
            ax2.text(j, i, label, ha="center", va="center", color=color, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_p, dpi=200)
    plt.close(fig)


def plot_accuracy_vs_snr_comparison(
    branch_snr_data: Dict[str, Dict[float, Optional[float]]],
    output_path: str | Path,
    title: str = "Modulation Recognition Accuracy vs SNR",
    num_classes: int = 3,
    majority_acc: Optional[float] = None,
    is_smoke: bool = False,
    num_samples: Optional[int] = None,
    branch_snr_std: Optional[Dict[str, Dict[float, Optional[float]]]] = None,
) -> None:
    """Plot Accuracy vs SNR comparing branches A, B, C with baselines.

    Rules:
    - Never plot fake or interpolated points for missing SNRs.
    - Plot 1/K uniform random guessing baseline and majority baseline.
    - Explicitly label Smoke Test and sample size.
    """
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
        raise ValueError("num_classes must be a positive integer")
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 6))

    colors = {"A": "#d62728", "B": "#1f77b4", "C": "#2ca02c"}
    markers = {"A": "o", "B": "s", "C": "^"}

    all_snrs = sorted(list({snr for b_data in branch_snr_data.values() for snr in b_data.keys()}))

    for branch, snr_dict in branch_snr_data.items():
        snr_pts = np.asarray(all_snrs, dtype=float)
        acc_pts = np.asarray([
            snr_dict[snr] * 100.0 if snr_dict.get(snr) is not None else np.nan
            for snr in all_snrs
        ])
        if np.any(np.isfinite(acc_pts)):
            color = colors.get(branch, "#333333")
            marker = markers.get(branch, "x")
            ax.plot(
                snr_pts,
                acc_pts,
                color=color,
                marker=marker,
                linewidth=2,
                markersize=7,
                label=f"Branch {branch}",
            )
            if branch_snr_std is not None:
                std_dict = branch_snr_std.get(branch, {})
                deviations = np.asarray([
                    std_dict[snr] * 100.0 if std_dict.get(snr) is not None else np.nan
                    for snr in all_snrs
                ])
                ax.fill_between(
                    snr_pts, np.clip(acc_pts - deviations, 0, 100),
                    np.clip(acc_pts + deviations, 0, 100), color=color, alpha=0.15,
                )

    # Baselines
    if all_snrs:
        min_snr, max_snr = all_snrs[0], all_snrs[-1]
        random_acc = (1.0 / num_classes) * 100.0
        ax.axhline(
            random_acc,
            color="gray",
            linestyle=":",
            linewidth=1.5,
            label=f"Uniform Random Baseline (1/{num_classes} = {random_acc:.1f}%)",
        )

        if majority_acc is not None:
            ax.axhline(
                majority_acc * 100.0,
                color="orange",
                linestyle="-.",
                linewidth=1.2,
                label=f"Majority Class Baseline ({majority_acc*100:.1f}%)",
            )

    full_title = title
    if is_smoke:
        full_title += f" [Smoke Test: N={num_samples}]" if num_samples else " [Smoke Test]"

    ax.set_title(full_title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Signal-to-Noise Ratio (SNR dB)", fontsize=11)
    ax.set_ylabel("Recognition Accuracy (%)", fontsize=11)
    ax.set_ylim(-5, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(out_p, dpi=200)
    plt.close(fig)
