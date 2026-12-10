"""
FastAPI REST endpoints implementing the API contract in Section 7.
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any, Dict, Optional
import uuid

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from Web.backend.api.schemas import CNNActivationTraceRequest
from pydantic import BaseModel

from Web.backend.adapters.cnn_contract import (
    TrainConfig,
    build_cnn_readiness_status,
)
from Web.backend.adapters.ofdm_adapter import load_baseline_config_dict, validate_and_derive_config
from Web.backend.api.schemas import (
    CNNReceiverCompareRequest,
    CNNTrainConfigValidateRequest,
    CompareRunsRequest,
    ConfigValidateRequest,
    CreateJobRequest,
    DatasetEstimateRequest,
    DatasetValidatePathRequest,
    SaveConfigPresetRequest,
)
from Web.backend.paths import (
    REPO_ROOT, get_dataset_root_dir, get_dataset_store_dir,
    get_environment_info, get_runs_dir, resolve_project_path,
)
from Web.backend.repositories.db import (
    get_artifact,
    get_job,
    get_run,
    list_jobs,
    list_runs,
    list_saved_configs,
    save_config_preset,
)
from Web.backend.services.dataset_service import (
    discover_repo_datasets,
    get_available_dataset_record,
    list_available_dataset_records,
    estimate_dataset_spec,
    get_dataset_frame_view,
    list_dataset_frames,
    validate_and_import_dataset_from_path,
)
from Web.backend.services.pytest_service import list_test_groups_metadata
from Web.backend.services.run_service import compare_runs_service
from Web.backend.workers.job_manager import (
    SUPPORTED_JOB_TYPES,
    job_manager,
)

router = APIRouter(prefix="/api")


@router.get("/capabilities")
def get_capabilities() -> Dict[str, Any]:
    """Return backend status, supported job types, environment details, and CNN phase readiness."""
    datasets = discover_repo_datasets()
    cnn_status = build_cnn_readiness_status(datasets)
    baseline_dict = load_baseline_config_dict()
    _, cfg_obj, derived, _ = validate_and_derive_config(baseline_dict)
    recent_runs = list_runs(limit=10)

    # Find latest test_suite run if any
    latest_test_runs = list_runs(run_type="test_suite", status="succeeded", limit=1)["items"]
    latest_test_summary = latest_test_runs[0]["metrics"] if latest_test_runs else None

    return {
        "status": "online",
        "phase": "phase_2_ofdm_and_cnn_active",
        "supported_jobs": sorted(SUPPORTED_JOB_TYPES),
        "phase2_jobs_locked": [],
        "environment": get_environment_info(),
        "baseline_config": cfg_obj.to_dict() if cfg_obj else baseline_dict,
        "baseline_derived": derived,
        "test_groups": list_test_groups_metadata(),
        "latest_test_suite_metrics": latest_test_summary,
        "datasets_count": len(datasets),
        "recent_runs": recent_runs["items"],
        "cnn_readiness": cnn_status,
    }


@router.get("/config/baseline")
def get_baseline_config() -> Dict[str, Any]:
    """Load the immutable repository baseline configuration and its derived parameters."""
    raw = load_baseline_config_dict()
    ok, cfg, derived, errors = validate_and_derive_config(raw)
    return {
        "valid": ok,
        "config": cfg.to_dict() if cfg else raw,
        "derived": derived,
        "errors": errors,
    }


@router.post("/config/validate")
def validate_config_endpoint(req: ConfigValidateRequest) -> Any:
    """Validate configuration dictionary and return derived physical parameters or field errors."""
    ok, cfg, derived, errors = validate_and_derive_config(req.config)
    if not ok or cfg is None:
        return JSONResponse(
            status_code=422,
            content={
                "valid": False,
                "config": None,
                "derived": {},
                "errors": errors,
            },
        )
    return {
        "valid": True,
        "config": cfg.to_dict(),
        "derived": derived,
        "errors": [],
    }


@router.get("/config/presets")
def get_config_presets() -> Dict[str, Any]:
    """List user-saved configuration copies."""
    return {"items": list_saved_configs()}


@router.post("/config/presets")
def create_config_preset(req: SaveConfigPresetRequest) -> Any:
    """Validate and save a named copy of a configuration without overwriting baseline."""
    if not req.name or not req.name.strip():
        raise HTTPException(status_code=400, detail="Tên bản sao cấu hình không được để trống.")
    ok, cfg, derived, errors = validate_and_derive_config(req.config)
    if not ok or cfg is None:
        return JSONResponse(
            status_code=422,
            content={"valid": False, "errors": errors},
        )
    preset_id = f"cfg_{uuid.uuid4().hex[:8]}"
    saved = save_config_preset(preset_id, req.name.strip(), req.description.strip(), cfg.to_dict())
    saved["derived"] = derived
    return saved


@router.get("/test-groups")
def get_test_groups() -> Dict[str, Any]:
    """Return predefined pytest test groups."""
    return {"groups": list_test_groups_metadata()}


@router.post("/jobs")
def create_job_endpoint(req: CreateJobRequest) -> Dict[str, Any]:
    """Create and launch a validated background (or synchronous) job."""
    try:
        job = job_manager.submit_job(req.job_type, req.payload, sync=req.sync)
        run = get_run(job["run_id"])
        return {"job": job, "run": run}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc


@router.get("/jobs")
def list_jobs_endpoint(limit: int = Query(default=30, ge=1, le=200)) -> Dict[str, Any]:
    """List recent jobs."""
    return {"items": list_jobs(limit=limit)}


@router.get("/jobs/{job_id}")
def get_job_endpoint(job_id: str) -> Dict[str, Any]:
    """Get job status, progress, error, and associated run record."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy job '{job_id}'.")
    run = get_run(job["run_id"])
    return {"job": job, "run": run}


@router.post("/jobs/{job_id}/cancel")
def cancel_job_endpoint(job_id: str) -> Dict[str, Any]:
    """Request cancellation of a running or queued job."""
    try:
        job = job_manager.request_cancel(job_id)
        run = get_run(job["run_id"])
        return {"job": job, "run": run}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/runs")
def list_runs_endpoint(
    run_type: Optional[str] = None,
    status: Optional[str] = None,
    dataset_id: Optional[str] = None,
    channel_type: Optional[str] = None,
    branch: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    """List runs with search and filtering."""
    return list_runs(
        run_type=run_type,
        status=status,
        dataset_id=dataset_id,
        channel_type=channel_type,
        branch=branch,
        search=search,
        limit=limit,
        offset=offset,
    )


@router.get("/runs/{run_id}")
def get_run_endpoint(run_id: str) -> Dict[str, Any]:
    """Get full details, metrics, logs, and artifacts for a single run."""
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy run '{run_id}'.")
    return run


@router.post("/runs/compare")
def compare_runs_endpoint(req: CompareRunsRequest) -> Dict[str, Any]:
    """Compare 2 to 4 runs side-by-side."""
    try:
        return compare_runs_service(req.run_ids)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/datasets/estimate")
def estimate_dataset_endpoint(req: DatasetEstimateRequest) -> Any:
    """Estimate sample count, split breakdown, and minimum ABC byte footprint prior to dataset generation."""
    from Web.backend.services.test_npz_generator import validate_test_npz_config
    validator = validate_test_npz_config if req.test_generator else validate_and_derive_config
    ok, cfg, _, errors = validator(req.config)
    if not ok or cfg is None:
        return JSONResponse(status_code=422, content={"valid": False, "errors": errors})
    try:
        est = estimate_dataset_spec(
            config=cfg,
            num_frames_per_condition=req.num_frames_per_condition,
            snr_mode=req.snr_mode,
            custom_snr_list=req.custom_snr_list,
            channel_types=req.channel_types,
        )
        return {"valid": True, "estimate": est}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/datasets")
def list_datasets_endpoint() -> Dict[str, Any]:
    """List registered and discovered datasets that still have both files."""
    items = discover_repo_datasets()
    return {"items": items}


@router.get("/datasets/{dataset_id}")
def get_dataset_endpoint(dataset_id: str) -> Dict[str, Any]:
    """Get details and quality report for a single dataset."""
    ds = get_available_dataset_record(dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy dataset '{dataset_id}'.")
    return ds


@router.get("/datasets/{dataset_id}/frames")
def list_dataset_frames_endpoint(
    dataset_id: str,
    mod_type: Optional[str] = Query(default=None),
    channel_type: Optional[str] = Query(default=None),
    snr_db: Optional[float] = Query(default=None),
    split: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=2000),
) -> Dict[str, Any]:
    """List frame IDs in a dataset matching optional modulation, channel, SNR, and split filters."""
    if not get_available_dataset_record(dataset_id):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy dataset '{dataset_id}'.")
    try:
        return list_dataset_frames(
            dataset_id=dataset_id,
            mod_type=mod_type,
            channel_type=channel_type,
            snr_db=snr_db,
            split=split,
            limit=limit,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy dataset '{dataset_id}'.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/datasets/{dataset_id}/frames/{frame_id}")
def get_dataset_frame_endpoint(dataset_id: str, frame_id: int) -> Dict[str, Any]:
    """Inspect a single frame `(dataset_id, frame_id)` from a dataset without transferring the whole dataset."""
    try:
        return get_dataset_frame_view(dataset_id, frame_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy dataset '{dataset_id}'.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/datasets/validate-path")
def validate_dataset_path_endpoint(req: DatasetValidatePathRequest) -> Dict[str, Any]:
    """Validate and register an existing .npz + _meta.json dataset bundle on disk."""
    try:
        ds = validate_and_import_dataset_from_path(req.npz_path, name_override=req.dataset_name)
        return {"valid": True, "dataset": ds}
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/datasets/upload")
def upload_and_validate_dataset(
    npz_file: UploadFile = File(...),
    meta_file: Optional[UploadFile] = File(default=None),
    dataset_name: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Upload a .npz file (and accompanying _meta.json file) for schema validation and registration."""
    if not npz_file.filename or not npz_file.filename.endswith(".npz"):
        raise HTTPException(status_code=422, detail="Tệp dữ liệu tải lên phải có phần mở rộng .npz.")

    upload_id = f"upload_{uuid.uuid4().hex[:10]}"
    target_dir = get_dataset_store_dir("imported") / upload_id
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(npz_file.filename.replace("\\", "/")).stem
    npz_dest = target_dir / f"{stem}.npz"
    meta_dest = target_dir / f"{stem}_meta.json"

    try:
        with open(npz_dest, "wb") as f_out:
            shutil.copyfileobj(npz_file.file, f_out)
        if meta_file is not None:
            with open(meta_dest, "wb") as f_meta:
                shutil.copyfileobj(meta_file.file, f_meta)

        ds = validate_and_import_dataset_from_path(
            str(npz_dest), name_override=dataset_name or stem, deduplicate_content=True,
        )
        if resolve_project_path(ds["npz_path"]) != npz_dest.resolve():
            # This upload is a byte-identical NPZ + metadata pair already stored.
            # Only remove the newly-created upload directory, never the original.
            if target_dir.parent.resolve() == get_dataset_store_dir("imported").resolve():
                shutil.rmtree(target_dir)
        return {"valid": True, "dataset": ds}
    except Exception as exc:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=f"Kiểm định dataset tải lên thất bại: {exc}") from exc


@router.get("/cnn/readiness")
def get_cnn_readiness_endpoint(dataset_id: Optional[str] = None) -> Dict[str, Any]:
    """Evaluate Phase-1 CNN readiness and return contracts status."""
    datasets = list_available_dataset_records()
    return build_cnn_readiness_status(datasets, selected_dataset_id=dataset_id)


@router.post("/cnn/validate-config")
def validate_cnn_train_config(req: CNNTrainConfigValidateRequest) -> Any:
    """Validate a Phase-2 CNN TrainConfig dictionary against the contract."""
    raw = req.train_config
    valid_fields = set(TrainConfig.__dataclass_fields__.keys())
    unknown = sorted(set(raw.keys()) - valid_fields)
    if unknown:
        return JSONResponse(
            status_code=422,
            content={
                "valid": False,
                "errors": [
                    {
                        "field": k,
                        "reason": f"Trường lạ '{k}' không thuộc hợp đồng TrainConfig.",
                        "suggestion": f"Chỉ sử dụng các trường: {sorted(valid_fields)}",
                    }
                    for k in unknown
                ],
            },
        )
    merged = TrainConfig().to_dict()
    merged.update(raw)
    try:
        tc = TrainConfig(**merged)
        errs = tc.validate()
        if errs:
            return JSONResponse(status_code=422, content={"valid": False, "errors": errs})
        return {"valid": True, "train_config": tc.to_dict(), "errors": []}
    except Exception as exc:
        return JSONResponse(
            status_code=422,
            content={"valid": False, "errors": [{"field": "_root", "reason": str(exc), "suggestion": "Kiểm tra kiểu dữ liệu."}]},
        )


@router.get("/artifacts/{artifact_id}/download")
def download_artifact_endpoint(artifact_id: str) -> FileResponse:
    """Download a registered artifact by ID. Blocks arbitrary path reading."""
    art = get_artifact(artifact_id)
    if not art:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy artifact với ID '{artifact_id}'.")

    file_path = resolve_project_path(art["file_path"])
    allowed_roots = [get_runs_dir().resolve(), get_dataset_root_dir().resolve(), REPO_ROOT.resolve()]

    is_under_allowed = any(
        file_path == root or root in file_path.parents
        for root in allowed_roots
    )
    if not is_under_allowed:
        raise HTTPException(status_code=403, detail="Từ chối truy cập tệp nằm ngoài thư mục artifacts được phép.")

    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Tệp artifact không tồn tại trên đĩa.")

    return FileResponse(
        path=str(file_path),
        media_type=art["mime_type"],
        filename=art["name"],
    )


@router.get("/cnn/runs")
def list_cnn_runs_endpoint() -> Dict[str, Any]:
    """List all available CNN training/evaluation runs from DB and filesystem."""
    from Web.backend.services.cnn_service import discover_cnn_runs
    from Web.backend.services.cnn_records import refresh_best_cnn_runs

    runs = discover_cnn_runs()
    records = refresh_best_cnn_runs(runs)
    return {"items": runs, "total": len(runs), **records}


@router.get("/cnn/runs/{run_id}")
def get_cnn_run_detail_endpoint(run_id: str, training_seed: Optional[int] = None) -> Dict[str, Any]:
    """Retrieve full details, metrics, and Plotly data for a specific CNN run."""
    from Web.backend.services.cnn_service import get_cnn_run_detail

    try:
        return get_cnn_run_detail(run_id, training_seed)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi khi đọc chi tiết lượt chạy CNN: {exc}") from exc


@router.post("/cnn/receiver-compare")
def cnn_receiver_compare_endpoint(req: CNNReceiverCompareRequest) -> Dict[str, Any]:
    """Side-by-side comparison of Traditional Receiver vs CNN Blind Receiver."""
    from Web.backend.services.cnn_service import run_receiver_comparison

    try:
        return run_receiver_comparison(req.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Lỗi mô phỏng so sánh bộ thu: {exc}") from exc


from Web.backend.api.schemas import CNNArbitraryEvalRequest, CNNLiveTestRequest, CNNNPZTestRequest


@router.post('/cnn/npz-test')
def cnn_npz_test_endpoint(req: CNNNPZTestRequest):
    from Web.backend.services.cnn_npz_test_service import evaluate_npz_test
    try:
        return evaluate_npz_test(req)
    except (ValueError,FileNotFoundError) as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc


class RAMResetRequest(BaseModel):
    branch: str
    confirm: bool = False


@router.get('/cnn/ram-active')
def cnn_ram_active_endpoint():
    from Web.backend.paths import get_cnn_runs_dir
    from Cnn.ram_state import status
    try:
        return status(get_cnn_runs_dir()/'ram_active')
    except (ValueError,RuntimeError) as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc


@router.post('/cnn/ram-active/reset')
def cnn_ram_reset_endpoint(req: RAMResetRequest):
    from Web.backend.paths import get_cnn_runs_dir
    from Cnn.ram_state import reset_branch
    if not req.confirm: raise HTTPException(status_code=422,detail='Cần xác nhận xóa trọng số nhánh')
    try:
        return reset_branch(get_cnn_runs_dir()/'ram_active',req.branch)
    except ValueError as exc:
        raise HTTPException(status_code=409,detail=str(exc)) from exc


@router.post('/cnn/live-test')
def cnn_live_test_endpoint(req: CNNLiveTestRequest):
    from Web.backend.services.cnn_live_service import run_live_test
    try:
        return run_live_test(req)
    except (ValueError,FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@router.post('/cnn/arbitrary-eval')
def cnn_arbitrary_eval_endpoint(req: CNNArbitraryEvalRequest):
    from Web.backend.services.cnn_arbitrary_service import evaluate_arbitrary
    try:
        return evaluate_arbitrary(req.model_dump())
    except (ValueError,FileNotFoundError) as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc



@router.post("/cnn/activation-trace")
def cnn_activation_trace_endpoint(req: CNNActivationTraceRequest) -> Dict[str, Any]:
    """Inspect normalized inputs and bounded activations from a real forward pass."""
    from Web.backend.services.cnn_activation_service import build_activation_trace
    try:
        return build_activation_trace(req.model_dump())
    except (FileNotFoundError, ValueError, OSError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
