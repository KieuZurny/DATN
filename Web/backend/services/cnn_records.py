"""Persist the highest validation scores across completed scenario training runs."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import threading

from Web.backend.paths import get_cnn_runs_dir, stored_project_path

SCENARIOS = ("TH1", "TH2", "TH5")
_lock = threading.RLock()


def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _score(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def _rank(record):
    return record["worst_macro_f1"], record["mean_macro_f1"]


def refresh_best_cnn_runs(runs=None):
    """Backfill existing runs and atomically save global and dataset-specific winners.

    Scores come only from the validation metrics of the saved checkpoint. The
    original checkpoints remain in their run directories. Rebuilding from the
    complete run store also drops records whose checkpoints were removed.
    """
    from Web.backend.services.cnn_service import discover_cnn_runs, find_cnn_run_dir

    with _lock:
        runs = discover_cnn_runs() if runs is None else runs
        records = []
        # Prefer the earlier result on exact ties, so equal/worse runs do not
        # replace the retained checkpoint simply because they are newer.
        for run in sorted(runs, key=lambda r: (r.get("created_at") or "", r["run_id"])):
            run["validation_records"] = []
            if run.get("status") != "succeeded":
                continue
            directory = find_cnn_run_dir(run["run_id"])
            if directory is None:
                continue
            manifest = _read(directory / "scenario_manifest.json", {})
            sources = manifest.get("scenario_datasets", {}) if isinstance(manifest, dict) else {}
            if not isinstance(sources, dict) or set(sources) != set(SCENARIOS):
                continue
            if any(not isinstance(sources[s], dict) or not (
                sources[s].get('benchmark_fingerprint') or
                (sources[s].get("npz_sha256") and sources[s].get("json_sha256"))
            ) for s in SCENARIOS):
                continue
            summary = _read(directory / "training_summary.json", [])
            if not isinstance(summary, list):
                continue
            for entry in summary:
                if not isinstance(entry, dict) or entry.get("status") != "success":
                    continue
                branch, seed = entry.get("branch"), entry.get("seed")
                if branch not in ("A", "B", "C") or type(seed) is not int:
                    continue
                checkpoint = directory / f"branch_{branch}" / f"seed_{seed}" / "best.pt"
                if manifest.get('persistent'):
                    from Cnn.ram_state import checkpoint_for
                    checkpoint=checkpoint_for(directory,branch,seed)
                metrics = entry.get("best_validation_by_scenario")
                if not checkpoint.is_file() or not isinstance(metrics, dict):
                    continue
                if any(not isinstance(metrics.get(s), dict) or
                       not all(_score(metrics[s].get(key)) for key in ("macro_f1", "accuracy"))
                       for s in SCENARIOS):
                    continue
                f1 = [metrics[s]["macro_f1"] for s in SCENARIOS]
                record = {
                    'storage': manifest.get('storage','dataset'),
                    'training_mode':entry.get('training_mode','dataset'),
                    'architecture':entry.get('architecture','multiscale_rescnn1d'),
                    'peak_vram_mb':entry.get('peak_vram_mb',0),
                    'total_generated_frames':entry.get('total_generated_frames',0),
                    "run_id": run["run_id"], "branch": branch, "training_seed": seed,
                    "best_epoch": entry.get("best_epoch"),
                    "checkpoint_path": Path(stored_project_path(checkpoint)).as_posix(),
                    "scenario_dataset_ids": {s: sources[s].get("dataset_id") for s in SCENARIOS},
                    "dataset_names": {s: sources[s].get("name", s) for s in SCENARIOS},
                    "dataset_fingerprints": {s: {key: sources[s][key] for key in ("npz_sha256", "json_sha256", 'benchmark_fingerprint') if key in sources[s]}
                                             for s in SCENARIOS},
                    "validation_by_scenario": {s: {key: metrics[s][key] for key in ("macro_f1", "accuracy")}
                                               for s in SCENARIOS},
                    "worst_macro_f1": min(f1), "mean_macro_f1": sum(f1) / len(f1),
                    "mean_accuracy": sum(metrics[s]["accuracy"] for s in SCENARIOS) / len(SCENARIOS),
                }
                records.append(record)
                run["validation_records"].append(record)

        global_best, dataset_best = {}, {}
        for record in records:
            branch = record["branch"]
            scope = (branch, json.dumps(record["dataset_fingerprints"], sort_keys=True))
            if branch not in global_best or _rank(record) > _rank(global_best[branch]):
                global_best[branch] = record
            if scope not in dataset_best or _rank(record) > _rank(dataset_best[scope]):
                dataset_best[scope] = record
        result = {
            "schema_version": 1,
            "metric": "worst_validation_macro_f1_then_mean",
            "best_runs": [global_best[b] for b in sorted(global_best)],
            "best_runs_by_dataset": list(dataset_best.values()),
        }
        path = get_cnn_runs_dir() / "best_runs.json"
        if _read(path, None) != result:
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                                 prefix=".best_runs_", suffix=".tmp", delete=False) as handle:
                    temporary = Path(handle.name)
                    json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
                os.replace(temporary, path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return result
