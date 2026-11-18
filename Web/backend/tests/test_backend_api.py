"""
Comprehensive integration tests for the OFDM & CNN Lab FastAPI backend.

Verifies all acceptance criteria in Section 10 of `Web/ofdm_cnn_web_build_prompt.md`.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
from typing import Any, Dict, Optional, get_type_hints
from urllib.parse import parse_qs, urlparse
import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel


class SimpleTestResponse:
    """HTTP-like response wrapper for testing FastAPI routes without Windows sandbox socketpair blocks."""

    def __init__(self, status_code: int, body_obj: Any = None, raw_bytes: Optional[bytes] = None) -> None:
        self.status_code = status_code
        self._body_obj = body_obj
        if raw_bytes is not None:
            self.content = raw_bytes
        elif body_obj is not None:
            self.content = json.dumps(body_obj).encode("utf-8")
        else:
            self.content = b""

    def json(self) -> Any:
        if self._body_obj is not None:
            return self._body_obj
        return json.loads(self.content.decode("utf-8"))


class FastAPISandboxClient:
    """Route-level test client that resolves FastAPI routes, path/query params, and Pydantic schemas directly."""

    def __init__(self, app: FastAPI) -> None:
        self.app = app

    def get(self, url: str) -> SimpleTestResponse:
        return self._request("GET", url, json_body=None)

    def post(self, url: str, json: Optional[Dict[str, Any]] = None) -> SimpleTestResponse:
        return self._request("POST", url, json_body=json)

    def _iter_api_routes(self) -> list[Any]:
        from Web.backend.api.routes import router as api_router

        routes: list[Any] = list(api_router.routes)
        for r in self.app.routes:
            if hasattr(r, "path") and getattr(r, "path", None) is not None:
                routes.append(r)
            elif hasattr(r, "routes"):
                routes.extend(getattr(r, "routes"))
        return routes

    def _request(self, method: str, url: str, json_body: Optional[Dict[str, Any]]) -> SimpleTestResponse:
        parsed = urlparse(url)
        path = parsed.path
        query_params = {k: v[0] for k, v in parse_qs(parsed.query).items()}

        for route in self._iter_api_routes():
            methods = getattr(route, "methods", None)
            route_path = getattr(route, "path", None)
            if not methods or method not in methods or not isinstance(route_path, str):
                continue
            pattern = "^" + re.sub(r"\{([a-zA-Z0-9_]+)(?::[^}]+)?\}", r"(?P<\1>[^/]+)", route_path) + "$"
            m = re.match(pattern, path)
            if not m:
                continue

            path_params = m.groupdict()
            endpoint = getattr(route, "endpoint", None)
            if endpoint is None:
                continue
            sig = inspect.signature(endpoint)
            try:
                type_hints = get_type_hints(endpoint)
            except Exception:
                type_hints = {}
            kwargs: Dict[str, Any] = {}

            try:
                for pname, param in sig.parameters.items():
                    ann = type_hints.get(pname, param.annotation)
                    if isinstance(ann, type) and issubclass(ann, BaseModel):
                        kwargs[pname] = ann.model_validate(json_body or {})
                    elif pname in path_params:
                        raw_val = path_params[pname]
                        if ann is int or ann == "int":
                            kwargs[pname] = int(raw_val)
                        else:
                            kwargs[pname] = raw_val
                    elif pname in query_params:
                        raw_q = query_params[pname]
                        if ann is int or ann == "int":
                            kwargs[pname] = int(raw_q)
                        else:
                            kwargs[pname] = raw_q
                    else:
                        default_val = param.default
                        if hasattr(default_val, "default"):
                            kwargs[pname] = default_val.default
                        elif default_val is not inspect.Parameter.empty:
                            kwargs[pname] = default_val

                result = endpoint(**kwargs)
                if isinstance(result, JSONResponse):
                    return SimpleTestResponse(
                        status_code=result.status_code,
                        body_obj=json.loads(result.body.decode("utf-8")),
                    )
                if isinstance(result, FileResponse):
                    p = Path(result.path)
                    return SimpleTestResponse(status_code=200, raw_bytes=p.read_bytes())
                return SimpleTestResponse(status_code=200, body_obj=result)
            except HTTPException as he:
                return SimpleTestResponse(status_code=he.status_code, body_obj={"detail": he.detail})
            except Exception as exc:
                return SimpleTestResponse(status_code=422, body_obj={"detail": str(exc)})

        known = [f"{getattr(r, 'methods', None)} {getattr(r, 'path', None)}" for r in self._iter_api_routes()]
        return SimpleTestResponse(
            status_code=404,
            body_obj={"detail": f"Route not found: {method} {path}", "routes": known},
        )


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FastAPISandboxClient:
    """Create an isolated FastAPI test client backed by a temporary Web/runs directory."""
    isolated_runs = tmp_path / "runs"
    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(isolated_runs))

    from Web.backend.main import create_app
    from Web.backend.repositories.db import init_db, mark_orphaned_jobs_interrupted

    init_db()
    mark_orphaned_jobs_interrupted()
    app = create_app()
    return FastAPISandboxClient(app)


def test_capabilities_and_baseline_contract(client: FastAPISandboxClient) -> None:
    """Verify baseline parameters: 64 subcarriers, CP 16, 2 payload symbols, 1 preamble, 240 frame samples, L=128."""
    resp = client.get("/api/capabilities")
    assert resp.status_code == 200, resp.json()
    data = resp.json()
    assert data["status"] == "online"
    assert data["phase2_jobs_locked"] == []
    assert "single_frame" in data["supported_jobs"]
    assert "cnn_train" in data["supported_jobs"]
    assert "cnn_evaluate" in data["supported_jobs"]

    base_resp = client.get("/api/config/baseline")
    assert base_resp.status_code == 200
    b = base_resp.json()
    assert b["valid"] is True
    cfg = b["config"]
    derived = b["derived"]
    assert cfg["nfft"] == 64
    assert cfg["cp_length"] == 16
    assert cfg["num_payload_symbols"] == 2
    assert cfg["fft_norm"] == "ortho"
    assert derived["num_preamble_symbols"] == 1
    assert derived["samples_per_symbol"] == 80
    assert derived["total_frame_samples"] == 240
    assert derived["payload_window_length"] == 128


def test_config_validation_rejects_invalid_inputs(client: FastAPISandboxClient) -> None:
    """Verify strict rejection of unknown keys, CP > Nfft, non-ortho FFT norm, and invalid split ratios."""
    # 1. Unknown key
    r1 = client.post("/api/config/validate", json={"config": {"nfft": 64, "unknown_param": 1}})
    assert r1.status_code == 422
    errs1 = r1.json()["errors"]
    assert any(e["field"] == "unknown_param" for e in errs1)

    # 2. CP > Nfft
    r2 = client.post("/api/config/validate", json={"config": {"nfft": 64, "cp_length": 65}})
    assert r2.status_code == 422
    errs2 = r2.json()["errors"]
    assert any(e["field"] == "cp_length" for e in errs2)

    # 3. Non-ortho FFT norm
    r3 = client.post("/api/config/validate", json={"config": {"fft_norm": "backward"}})
    assert r3.status_code == 422
    errs3 = r3.json()["errors"]
    assert any(e["field"] == "fft_norm" for e in errs3)

    # 4. Negative split ratio
    r4 = client.post(
        "/api/config/validate",
        json={"config": {"split_ratios": {"train": 1.2, "val": -0.2, "test": 0.0}}},
    )
    assert r4.status_code == 422
    errs4 = r4.json()["errors"]
    assert any("split_ratios" in e["field"] for e in errs4)


def test_single_frame_simulation_and_artifacts(client: FastAPISandboxClient) -> None:
    """Verify single-frame simulation produces synchronized grid, time waveform, A/B/C branches, and downloadable artifacts."""
    base_cfg = client.get("/api/config/baseline").json()["config"]
    resp = client.post(
        "/api/jobs",
        json={
            "job_type": "single_frame",
            "sync": True,
            "payload": {
                "config": base_cfg,
                "mod_type": "16QAM",
                "channel_type": "rayleigh",
                "snr_db": 15.0,
                "frame_id": 1,
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    job = body["job"]
    run = body["run"]
    assert job["status"] == "succeeded"
    assert run["status"] == "succeeded"

    summary = run["summary"]
    assert summary["has_diagnostics"] is True
    assert summary["mod_type"] == "16QAM"
    assert len(summary["subcarrier_grid"]["rows"]) == 64
    assert len(summary["subcarrier_grid"]["rows"][0]["columns"]) == 2
    assert summary["time_domain"]["total_tx_samples"] == 240
    assert summary["branches"]["A"]["raw"]["length"] == 128
    assert summary["branches"]["B"]["normalized"]["length"] == 128
    assert summary["branches"]["C"]["normalized"]["length"] == 128
    assert len(summary["channel"]["taps"]) == 8

    # Verify artifacts (JSON, CSV, NPZ, PNG, SVG) are registered and downloadable
    art_kinds = {a["kind"] for a in run["artifacts"]}
    assert {"json", "csv", "npz", "png", "svg"}.issubset(art_kinds)

    for art in run["artifacts"]:
        dl = client.get(f"/api/artifacts/{art['artifact_id']}/download")
        assert dl.status_code == 200
        assert len(dl.content) > 0


def test_pytest_suite_execution_and_junit_parsing(client: FastAPISandboxClient) -> None:
    """Verify running a pytest group parses real JUnit XML test cases."""
    resp = client.post(
        "/api/jobs",
        json={
            "job_type": "test_suite",
            "sync": True,
            "payload": {"group_id": "cp"},
        },
    )
    assert resp.status_code == 200
    run = resp.json()["run"]
    assert run["status"] == "succeeded"
    metrics = run["metrics"]
    assert metrics["total"] == 2
    assert metrics["passed"] == 2
    assert metrics["failed"] == 0
    assert metrics["all_passed"] is True
    assert len(run["summary"]["cases"]) == 2


def test_dataset_estimation_generation_and_frame_inspection(client: FastAPISandboxClient, tmp_path: Path) -> None:
    """Verify dataset byte estimation, generation, roundtrip validation, and single-frame view."""
    base_cfg = client.get("/api/config/baseline").json()["config"]

    # 1. Estimate
    est_resp = client.post(
        "/api/datasets/estimate",
        json={
            "config": base_cfg,
            "num_frames_per_condition": 4,
            "snr_mode": "custom",
            "custom_snr_list": [5.0, 15.0],
            "channel_types": ["rayleigh"],
        },
    )
    assert est_resp.status_code == 200
    est = est_resp.json()["estimate"]
    # 3 mods * 1 channel * 2 SNRs * 4 frames = 24 samples
    assert est["total_samples"] == 24
    assert est["min_abc_bytes"] == 24 * 3 * 2 * 128 * 4

    # 2. Generate dataset
    gen_resp = client.post(
        "/api/jobs",
        json={
            "job_type": "dataset_generate",
            "sync": True,
            "payload": {
                "config": base_cfg,
                "dataset_name": "test_small_ds",
                "num_frames_per_condition": 4,
                "snr_mode": "custom",
                "custom_snr_list": [5.0, 15.0],
                "channel_types": ["rayleigh"],
            },
        },
    )
    assert gen_resp.status_code == 200
    run = gen_resp.json()["run"]
    assert run["status"] == "succeeded"
    ds_id = run["dataset_id"]
    assert ds_id is not None

    # 3. Inspect a single frame by (dataset_id, frame_id)
    frame_resp = client.get(f"/api/datasets/{ds_id}/frames/1")
    assert frame_resp.status_code == 200
    f_view = frame_resp.json()
    assert f_view["web_frame_key"] == f"{ds_id}:1"
    assert f_view["has_diagnostics"] is False
    assert "Không có dữ liệu chẩn đoán" in f_view["missing_diagnostics_notice"]
    assert f_view["branches"]["A"]["normalized"]["length"] == 128
    assert f_view["branches"]["A"]["raw"] is None

    # 4. Corrupted dataset is rejected
    bad_npz = tmp_path / "corrupt.npz"
    np.savez(bad_npz, A=np.ones((2, 2, 128), dtype=np.float32))
    val_resp = client.post("/api/datasets/validate-path", json={"npz_path": str(bad_npz)})
    assert val_resp.status_code == 422


def test_snr_sweep_and_run_comparison(client: FastAPISandboxClient) -> None:
    """Verify SNR sweep execution and side-by-side comparison of 2 runs."""
    base_cfg = client.get("/api/config/baseline").json()["config"]

    r1 = client.post(
        "/api/jobs",
        json={
            "job_type": "snr_sweep",
            "sync": True,
            "payload": {
                "config": base_cfg,
                "snr_list": [0.0, 10.0],
                "modulations": ["QPSK", "16QAM"],
                "channel_type": "awgn",
                "num_frames_per_point": 3,
            },
        },
    ).json()["run"]

    cfg2 = dict(base_cfg)
    cfg2["seed"] = 9999
    r2 = client.post(
        "/api/jobs",
        json={
            "job_type": "snr_sweep",
            "sync": True,
            "payload": {
                "config": cfg2,
                "snr_list": [0.0, 10.0],
                "modulations": ["QPSK", "16QAM"],
                "channel_type": "rayleigh",
                "num_frames_per_point": 3,
            },
        },
    ).json()["run"]

    cmp_resp = client.post("/api/runs/compare", json={"run_ids": [r1["run_id"], r2["run_id"]]})
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    seed_diffs = [d for d in cmp_data["config_diff"] if d["parameter"] == "seed"]
    assert len(seed_diffs) == 1
    assert seed_diffs[0]["is_different"] is True
    assert len(cmp_data["ofdm_physical_metrics"]) == 2
    assert len(cmp_data["warnings"]) >= 1


def test_cnn_operations_and_receiver_compare(client: FastAPISandboxClient) -> None:
    """Verify CNN readiness endpoint, run discovery, receiver comparison, and active job dispatch."""
    # Build the training fixture in this test's isolated store; never rely on
    # a research dataset or checkpoints left by another user/session.
    from ofdm.config import OFDMConfig
    from Web.backend.services.dataset_service import generate_and_register_dataset
    bundle = generate_and_register_dataset(
        OFDMConfig(), "cnn_api_fixture", 12, "demo", None, None, "fixture_dataset",
    )
    # Test job submission for cnn_train
    r_train = client.post(
        "/api/jobs",
        json={
            "job_type": "cnn_train",
            "payload": {
                "branch": "A",
                "epochs": 1,
                "batch_size": 32,
                "data_path": bundle["npz_path"],
                "dataset_id": bundle["dataset_id"],
            },
            "sync": True,
        },
    )
    assert r_train.status_code == 200
    train_job = r_train.json()
    assert train_job["job"]["status"] == "succeeded"

    r_ready = client.get("/api/cnn/readiness")
    assert r_ready.status_code == 200
    data = r_ready.json()
    assert data["phase"] == "phase_2_cnn_active"

    # Test GET /api/cnn/runs
    r_runs = client.get("/api/cnn/runs")
    assert r_runs.status_code == 200
    runs_data = r_runs.json()
    assert "items" in runs_data
    assert runs_data["total"] >= 1

    # Test GET /api/cnn/runs/{run_id}
    first_run_id = runs_data["items"][0]["run_id"]
    r_detail = client.get(f"/api/cnn/runs/{first_run_id}")
    assert r_detail.status_code == 200
    detail = r_detail.json()
    assert "branch_details" in detail
    assert "comparative_curves" in detail

    # Test POST /api/cnn/receiver-compare
    r_comp = client.post(
        "/api/cnn/receiver-compare",
        json={
            "source_mode": "simulate",
            "mod_type": "16QAM",
            "channel_type": "rayleigh",
            "snr_db": 15.0,
            "seed": 2026,
            "run_id": first_run_id,
            "branch": "A",
        },
    )
    assert r_comp.status_code == 200
    comp_data = r_comp.json()
    assert "traditional_receiver" in comp_data
    assert "cnn_receiver" in comp_data
    assert "predicted_modulation" in comp_data["cnn_receiver"]
    assert "ber_after_cnn" in comp_data["cnn_receiver"]



def test_orphaned_job_interrupted_on_restart(client: FastAPISandboxClient) -> None:
    """Verify that active jobs left over when backend restarts are marked 'interrupted'."""
    from Web.backend.repositories.db import get_job, get_run, insert_job, insert_run, mark_orphaned_jobs_interrupted

    insert_run({
        "run_id": "run_orphan_1",
        "job_id": "job_orphan_1",
        "run_type": "dataset_generate",
        "title": "Orphaned dataset job",
        "status": "running",
    })
    insert_job({
        "job_id": "job_orphan_1",
        "run_id": "run_orphan_1",
        "job_type": "dataset_generate",
        "status": "running",
    })

    count = mark_orphaned_jobs_interrupted()
    assert count == 1

    j = get_job("job_orphan_1")
    r = get_run("run_orphan_1")
    assert j is not None and j["status"] == "interrupted"
    assert r is not None and r["status"] == "interrupted"


def test_job_cancellation_and_preset_save(client: FastAPISandboxClient) -> None:
    """Verify cancelling an active job transitions status to 'cancelled' consistently, and saving presets does not mutate baseline."""
    from Web.backend.repositories.db import insert_job, insert_run

    insert_run({
        "run_id": "run_cancel_1",
        "job_id": "job_cancel_1",
        "run_type": "dataset_generate",
        "title": "Cancellable dataset job",
        "status": "running",
    })
    insert_job({
        "job_id": "job_cancel_1",
        "run_id": "run_cancel_1",
        "job_type": "dataset_generate",
        "status": "running",
    })

    cancel_resp = client.post("/api/jobs/job_cancel_1/cancel")
    assert cancel_resp.status_code == 200
    body = cancel_resp.json()
    assert body["job"]["status"] == "cancelled"
    assert body["run"]["status"] == "cancelled"

    # Save a preset copy with modified seed and verify baseline remains seed=2026
    base_cfg = client.get("/api/config/baseline").json()["config"]
    assert base_cfg["seed"] == 2026
    custom_cfg = dict(base_cfg)
    custom_cfg["seed"] = 7777
    save_resp = client.post(
        "/api/config/presets",
        json={
            "name": "Cấu hình thử nghiệm seed 7777",
            "description": "Bản sao thử nghiệm",
            "config": custom_cfg,
        },
    )
    assert save_resp.status_code == 200
    assert save_resp.json()["config"]["seed"] == 7777

    # Baseline must still have seed == 2026
    base_after = client.get("/api/config/baseline").json()["config"]
    assert base_after["seed"] == 2026

