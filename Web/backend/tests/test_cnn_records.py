"""Cross-run records must retain the correct checkpoint and validation provenance."""
import json

import pytest

from Web.backend.services import cnn_service
from Web.backend.services.cnn_records import refresh_best_cnn_runs


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "cnn"
    monkeypatch.setenv("OFDM_CNN_RUNS_DIR", str(root))
    runs = []
    monkeypatch.setattr(cnn_service, "discover_cnn_runs", lambda: runs)
    monkeypatch.setattr(cnn_service, "find_cnn_run_dir", lambda run_id: root / run_id)

    def add(name, scores, *, branch="A", seed=2026, dataset="one", status="succeeded", checkpoint=True):
        folder = root / name
        weights = folder / f"branch_{branch}" / f"seed_{seed}" / "best.pt"
        weights.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint:
            weights.write_bytes(b"checkpoint")
        sources = {s: {"dataset_id": f"{dataset}_{s}", "name": f"{dataset}-{s}",
                       "npz_sha256": f"{dataset}-{s}-npz", "json_sha256": f"{dataset}-{s}-json"}
                   for s in ("TH1", "TH2", "TH5")}
        (folder / "scenario_manifest.json").write_text(json.dumps({"scenario_datasets": sources}))
        entry = {"branch": branch, "seed": seed, "status": "success", "best_epoch": 7,
                 "best_validation_by_scenario": {
                     s: {"macro_f1": v, "accuracy": 0.4} for s, v in zip(sources, scores)}}
        summary = folder / "training_summary.json"
        entries = json.loads(summary.read_text()) if summary.exists() else []
        summary.write_text(json.dumps([*entries, entry]))
        if not any(r["run_id"] == name for r in runs):
            runs.append({"run_id": name, "status": status, "created_at": name})
        return folder

    return root, runs, add


def test_backfill_persist_and_retain_best_across_worse_and_better_runs(store):
    root, runs, add = store
    add("01", [0.6, 0.5, 0.55])
    result = refresh_best_cnn_runs()
    assert result["best_runs"][0]["run_id"] == "01"
    add("02", [0.99, 0.49, 0.99])  # Higher mean, lower worst-case: must lose.
    result = refresh_best_cnn_runs()
    assert result["best_runs"][0]["run_id"] == "01"
    assert json.loads((root / "best_runs.json").read_text()) == result
    assert runs[1]["validation_records"][0]["worst_macro_f1"] == 0.49
    add("03", [0.6, 0.5, 0.6])  # Same worst-case, higher mean wins.
    winner = refresh_best_cnn_runs()["best_runs"][0]
    assert winner["run_id"] == "03"
    assert winner["best_epoch"] == 7
    assert winner["checkpoint_path"].endswith("03/branch_A/seed_2026/best.pt")
    assert winner["dataset_names"]["TH1"] == "one-TH1"
    # Reload from disk-backed runs; no process-local state is needed.
    assert refresh_best_cnn_runs()["best_runs"][0] == winner
    assert (root / "01/branch_A/seed_2026/best.pt").read_bytes() == b"checkpoint"
    add("04", [0.6, 0.5, 0.6])
    assert refresh_best_cnn_runs()["best_runs"][0]["run_id"] == "03"


def test_records_are_separate_by_branch_dataset_and_training_seed(store):
    _, _, add = store
    add("01", [0.5, 0.5, 0.5], seed=1)
    add("01", [0.6, 0.6, 0.6], seed=9)
    add("02", [0.7, 0.7, 0.7], dataset="two")
    add("03", [0.4, 0.4, 0.4], branch="B")
    result = refresh_best_cnn_runs()
    assert [(r["branch"], r["run_id"]) for r in result["best_runs"]] == [("A", "02"), ("B", "03")]
    scoped = {r["scenario_dataset_ids"]["TH1"]: r for r in result["best_runs_by_dataset"] if r["branch"] == "A"}
    assert scoped["one_TH1"]["training_seed"] == 9
    assert scoped["two_TH1"]["run_id"] == "02"


def test_ignore_cancelled_missing_invalid_and_test_only_results(store):
    _, _, add = store
    good = add("01", [0.3, 0.3, 0.3])
    add("02", [0.99] * 3, status="cancelled")
    add("03", [0.99] * 3, checkpoint=False)
    add("04", [float("nan"), 0.99, 0.99])
    test_only = add("05", [0.99] * 3)
    (test_only / "training_summary.json").write_text(json.dumps([
        {"status": "success", "branch": "A", "seed": 2026, "macro_f1": 1.0}]))
    assert refresh_best_cnn_runs()["best_runs"][0]["run_id"] == "01"
    (good / "branch_A/seed_2026/best.pt").unlink()
    assert refresh_best_cnn_runs()["best_runs"] == []
