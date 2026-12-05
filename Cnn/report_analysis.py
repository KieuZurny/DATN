"""Derive report plots from saved test predictions, without retraining models."""
from __future__ import annotations

import csv
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np


@lru_cache(maxsize=64)
def _prediction_groups(path: str, modified: int, size: int, classes: tuple[str, ...]):
    matrices = {}
    frame_ids = []
    overall = np.zeros((len(classes), len(classes)), dtype=int)
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            true, pred, snr = int(row["y_true"]), int(row["y_pred"]), float(row["snr"])
            if not math.isfinite(snr) or not (0 <= true < len(classes) and 0 <= pred < len(classes)):
                raise ValueError("Invalid class index or SNR in saved predictions")
            key = str(snr)
            group = matrices.setdefault(key, {"raw": np.zeros_like(overall), "by_channel": {}})
            channel = group["by_channel"].setdefault(row["channel_type"], np.zeros_like(overall))
            group["raw"][true, pred] += 1
            channel[true, pred] += 1
            overall[true, pred] += 1
            frame_ids.append(int(row["frame_id"]))
    if len(set(frame_ids)) != len(frame_ids):
        raise ValueError("Duplicate frame IDs in saved predictions")
    return {
        key: {"raw": group["raw"].tolist(),
              "by_channel": {channel: matrix.tolist() for channel, matrix in group["by_channel"].items()}}
        for key, group in matrices.items()
    }, overall.tolist()


def enrich_scenario_report(run_dir: Path, report: dict) -> dict:
    """Backfill per-SNR confusion matrices for old and new evaluation reports."""
    for row in report.get("results", []):
        if (row.get("scenario") not in {"TH1", "TH2", "TH5"}
                or row.get("branch") not in {"A", "B", "C"} or type(row.get("seed")) is not int):
            continue
        path = run_dir / "test_by_scenario" / row["scenario"] / f"branch_{row['branch']}" / f"seed_{row['seed']}" / "predictions_test.csv"
        if not path.is_file():
            continue
        stat = path.stat()
        groups, overall = _prediction_groups(str(path), stat.st_mtime_ns, stat.st_size, tuple(row["class_names"]))
        if overall != row.get("confusion_matrix"):
            raise ValueError("Saved predictions do not match the evaluation confusion matrix; reevaluate this run")
        row["confusion_matrices_by_snr"] = groups
    return report
