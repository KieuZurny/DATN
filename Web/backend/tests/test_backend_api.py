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


def test_ram_active_automatic_continuation_and_explicit_reset(client,monkeypatch):
    import torch
    import Cnn.train as training
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(training,'_validation_metrics',lambda *args:{'loss':.5,'accuracy':.5,'macro_f1':.5})
    payload={'branch':'C','epochs':2,'device':'cpu','val_samples':288,'test_samples':288,
             'dynamic_config':{'samples_per_epoch':6,'batch_size':3,'payload_symbols_choices':[1]}}
    for epoch in [2,4]:
        response=client.post('/api/jobs',json={'job_type':'cnn_train','sync':True,'payload':payload})
        assert response.status_code==200,response.json()
        assert response.json()['job']['status']=='succeeded',response.json()['job'].get('error_text')
        state=client.get('/api/cnn/ram-active').json()
        assert state['branches']['C']['total_epochs']==epoch
        assert state['branches']['C']['total_frames_seen']==epoch*6
        assert not state['branches']['A']['has_weights']
        detail=client.get('/api/cnn/runs/ram_active').json()
        assert detail['branch_details']['C']['has_checkpoint']
        assert [h['epoch'] for h in detail['branch_details']['C']['history']]==list(range(1,epoch+1))
    listed=client.get('/api/cnn/runs').json()['items']
    assert any(r['run_id']=='ram_active' for r in listed)
    extra=client.post('/api/jobs',json={'job_type':'cnn_train','sync':True,'payload':{**payload,'branch':'A','epochs':1}})
    assert extra.json()['job']['status']=='succeeded'
    report=client.get('/api/cnn/runs/ram_active').json()['scenario_evaluation']
    assert len(report['results'])==6 and {r['branch'] for r in report['results']}=={'A','C'}
    assert client.post('/api/cnn/ram-active/reset',json={'branch':'C'}).status_code==422
    reset=client.post('/api/cnn/ram-active/reset',json={'branch':'C','confirm':True})
    assert reset.status_code==200 and not reset.json()['branches']['C']['has_weights']
    assert reset.json()['branches']['A']['has_weights']


def test_dynamic_training_without_dataset_stress_test_and_variable_trace(client,monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    response=client.post('/api/jobs',json={'sync':True,'job_type':'cnn_train','payload':{
        'branch':'ALL','epochs':1,'device':'cpu',
        'val_samples':288,'test_samples':288,
        'dynamic_config':{'samples_per_epoch':6,'batch_size':3,'payload_symbols_choices':[1,5]}}})
    assert response.status_code==200,response.json()
    run=response.json()['run']
    assert run['status']=='succeeded',run.get('error_text')
    detail=client.get(f"/api/cnn/runs/{run['run_id']}").json()
    assert detail['training_mode']=='dynamic' and detail['architecture']=='se_rescnn1d'
    assert detail['total_generated_frames'] == 18 and detail['peak_vram_mb'] == 0
    listed = next(row for row in client.get('/api/cnn/runs').json()['items'] if row['run_id'] == run['run_id'])
    assert listed['total_generated_frames'] == 18 and listed['dynamic_stream_manifest']['generator_version'] == 3
    assert detail['storage']=='ram' and not list(Path(detail['run_dir']).rglob('*.npz'))
    assert len(detail['scenario_evaluation']['results'])==9
    assert (Path(detail['run_dir'])/'dynamic_stream_manifest.json').is_file()
    assert all(detail['branch_details'][b]['total_generated_frames']==6 for b in 'ABC')
    before=(Path(detail['run_dir'])/'scenario_evaluation.json').read_bytes()
    stress=client.post('/api/cnn/arbitrary-eval',json={
        'selections':[{'run_id':run['run_id'],'branch':b,'training_seed':2026} for b in 'ABC'],
        'num_payload_symbols':32,'cp_length':0,'num_taps':16,'pdp':'exponential',
        'snr_values':[7.3,25.0],'total_frames':150,'eval_seed':5})
    assert stress.status_code==200,stress.json()
    assert stress.json()['window_length']==2048 and stress.json()['has_isi']
    assert len(stress.json()['results'])==3
    assert all(sum(map(sum,r['confusion_matrix']))==150 for r in stress.json()['results'])
    assert (Path(detail['run_dir'])/'scenario_evaluation.json').read_bytes()==before
    trace=client.post('/api/cnn/activation-trace',json={'mode':'inference','source_mode':'simulate',
        'run_id':run['run_id'],'branch':'A','training_seed':2026,'num_payload_symbols':5,'cp_length':0,'num_taps':16})
    assert trace.status_code==200,trace.json()
    layers=trace.json()['traces']['A']['layers']
    assert len(layers)==7 and layers[0]['shape']==[1,2,320] and layers[3]['shape']==[1,1024]
    live_request={'run_id':run['run_id'],'eval_seed':19,'num_payload_symbols':5,
                  'cp_length':0,'num_taps':16,'channel_type':'both','total_frames':150,
                  'snr_mode':'sweep','snr_min_db':7.3,'snr_max_db':25,'snr_step_db':17.7}
    live=client.post('/api/cnn/live-test',json=live_request)
    assert live.status_code==200,live.json()
    actual=live.json()
    for row in actual['branch_metrics'].values():
        groups=row['per_channel_metrics']
        assert set(groups)=={'awgn','rayleigh'}
        assert sum(sum(m['support'] for m in g['per_class'].values()) for g in groups.values())==150
        assert np.array_equal(np.asarray(row['confusion_matrix_raw']),sum(np.asarray(g['confusion_matrix_raw']) for g in groups.values()))
    assert actual['config_summary']['has_isi'] and actual['config_summary']['waveform_disk_bytes']==0
    assert set(actual['branch_metrics'])==set('ABC')
    assert set(actual['visual_samples'])=={'QPSK','16QAM','64QAM'}
    for name,frame in actual['visual_samples'].items():
        assert frame['modulation']==name and 0<=frame['frame_index']<150
        assert len(frame['A']['i'])==320 and frame['snr_db']==25
        assert set(frame['branch_predictions'])==set('ABC')
        assert len(frame['reference_constellation_B']['i'])=={'QPSK':4,'16QAM':16,'64QAM':64}[name]
        assert frame['true_bit_count']==320*{'QPSK':2,'16QAM':4,'64QAM':6}[name]
    again=client.post('/api/cnn/live-test',json=live_request).json()
    assert again['visual_samples']==actual['visual_samples']
    assert (Path(detail['run_dir'])/'scenario_evaluation.json').read_bytes()==before
    from Cnn.ram_benchmark import evaluate_ram_run
    manifest_path=Path(detail['run_dir'])/'scenario_manifest.json'
    original=manifest_path.read_bytes()
    tampered=json.loads(original)
    tampered['ram_benchmark_config']['test_seed']+=1
    manifest_path.write_text(json.dumps(tampered),encoding='utf-8')
    try:
        with pytest.raises(ValueError,match='benchmark RAM'):
            evaluate_ram_run(detail['run_dir'],device='cpu')
    finally:
        manifest_path.write_bytes(original)
    base=client.get('/api/config/baseline').json()['config']
    generated=client.post('/api/jobs',json={'job_type':'dataset_generate','sync':True,'payload':{
        'dataset_name':'test_npz_scoring','config':{**base,'num_payload_symbols':5,'payload_window_length':320,
            'cp_length':0,'num_taps':10,'allow_isi':True},'num_frames_per_condition':6,
        'channel_types':['awgn','rayleigh'],'snr_mode':'custom','custom_snr_list':[7.5,12.5]}}).json()['run']
    assert generated['status']=='succeeded',generated.get('error_text')
    from Web.backend.repositories.db import get_dataset_record
    from ofdm.project_paths import resolve_project_path
    record=get_dataset_record(generated['dataset_id'])
    npz_path=resolve_project_path(record['npz_path'])
    original_npz=npz_path.read_bytes()
    selection=[{'run_id':run['run_id'],'branch':b,'training_seed':2026} for b in 'ABC']
    for split in ['test','all']:
        scored=client.post('/api/cnn/npz-test',json={'dataset_id':record['dataset_id'],'split':split,'selections':selection})
        assert scored.status_code==200,scored.json()
        result=scored.json()
        assert set(result['branch_metrics'])==set('ABC')
        assert result['config_summary']['total_frames']==(12 if split=='test' else 72)
        with np.load(npz_path) as stored:
            for frame in result['visual_samples'].values():
                i=frame['frame_index']
                if split=='test': assert stored['splits'][i]==2
                np.testing.assert_array_equal(frame['A']['i'],stored['A'][i,0])
                assert all(p['ber'] is None for p in frame['branch_predictions'].values())
        assert npz_path.read_bytes()==original_npz
    for override in [{'norm_epsilon':1e-10},{'modulations':['64QAM','QPSK','16QAM']}]:
        bad=client.post('/api/jobs',json={'job_type':'dataset_generate','sync':True,'payload':{
            'dataset_name':'incompatible_'+next(iter(override)),'config':{**base,**override},'num_frames_per_condition':6,
            'channel_types':['awgn'],'snr_mode':'custom','custom_snr_list':[10]}}).json()['run']
        assert bad['status']=='succeeded',bad.get('error_text')
        rejected=client.post('/api/cnn/npz-test',json={'dataset_id':bad['dataset_id'],'selections':selection})
        assert rejected.status_code==422
    exponential_request={'dataset_name':'exponential_test','test_generator':True,
        'config':{**base,'pdp':'exponential','cp_length':4,'num_taps':10,'allow_isi':True},
        'num_frames_per_condition':6,'channel_types':['awgn','rayleigh'],
        'snr_mode':'custom','custom_snr_list':[7.5]}
    estimate=client.post('/api/datasets/estimate',json=exponential_request)
    assert estimate.status_code==200,estimate.json()
    assert estimate.json()['estimate']['total_samples']==36
    exported=client.post('/api/jobs',json={'job_type':'dataset_generate','sync':True,'payload':exponential_request}).json()['run']
    assert exported['status']=='succeeded',exported.get('error_text')
    from Cnn.data import load_cnn_bundle
    from Cnn.dynamic_ofdm import FrameConfig, generate_batch
    arrays,meta,_=load_cnn_bundle(get_dataset_record(exported['dataset_id'])['npz_path'])
    assert meta['config']['pdp']=='exponential' and meta['snr_reference']=='received'
    assert set(arrays)=={'A','B','C','labels','snrs','frame_ids','splits'}
    original_batch=generate_batch(FrameConfig(pdp='exponential',cp_length=4,num_taps=10,
        channel_mode='awgn',snr_min_db=7.5,snr_max_db=7.5),6,seed=base['seed'],
        epoch=0,batch_idx=0,namespace=3,labels=[0]*6,device='cpu')
    for b in 'ABC':
        np.testing.assert_array_equal(arrays[b][:6],original_batch[b].numpy())
        np.testing.assert_allclose(np.mean(arrays[b]**2,axis=(1,2))*2,1,rtol=1e-5)
    for split,count in [('test',6),('all',36)]:
        scored=client.post('/api/cnn/npz-test',json={'dataset_id':exported['dataset_id'],'split':split,'selections':selection})
        assert scored.status_code==200,scored.json()
        assert scored.json()['config_summary']['total_frames']==count
    viewed=client.get('/api/datasets/'+exported['dataset_id']+'/frames/1')
    assert viewed.status_code==200 and viewed.json()['frame_record']['rms_C']>0
    # The old OFDM path remains unchanged and rejects unsupported exponential PDP.
    assert client.post('/api/datasets/estimate',json={**exponential_request,'test_generator':False}).status_code==422


def test_train_all_scenario_branches_and_cancel_before_next_branch(client, monkeypatch):
    from Web.backend.paths import get_cnn_runs_dir
    from Web.backend.repositories import db
    from Web.backend.workers import job_manager
    import Cnn.train as training

    base = client.get("/api/config/baseline").json()["config"]
    ids = {}
    for scenario, symbols, cp, seed in (("TH1", 2, 16, 3101), ("TH2", 4, 16, 3102), ("TH5", 4, 4, 3105)):
        generated = client.post("/api/jobs", json={
            "sync": True, "job_type": "dataset_generate", "payload": {
                "dataset_name": scenario, "num_frames_per_condition": 6,
                "snr_mode": "custom", "custom_snr_list": [10], "channel_types": ["awgn"],
                "config": {**base, "cp_length": cp, "num_payload_symbols": symbols,
                           "payload_window_length": 64 * symbols, "allow_isi": scenario == "TH5", "seed": seed},
            },
        }).json()["run"]
        assert generated["status"] == "succeeded", generated.get("error_text")
        ids[scenario] = generated["dataset_id"]

    updates = []
    update_job = job_manager.update_job

    def capture(job_id, values):
        updates.append(values)
        return update_job(job_id, values)

    monkeypatch.setattr(job_manager, "update_job", capture)
    response = client.post("/api/jobs", json={
        "sync": True, "job_type": "cnn_train", "payload": {
            "branch": "ALL", "scenario_dataset_ids": ids, "device": "cpu", "epochs": 1, "batch_size": 8,
        },
    })
    assert response.status_code == 200, response.json()
    run = response.json()["run"]
    assert run["status"] == "succeeded", run.get("error_text")
    detail = client.get(f"/api/cnn/runs/{run['run_id']}").json()
    assert set(detail["branch_details"]) == {"A", "B", "C"}
    assert sum(a["name"].endswith("best.pt") for a in detail["artifacts"]) == 3
    rows = detail["scenario_evaluation"]["results"]
    assert {(r["branch"], r["scenario"]) for r in rows} == {(b, s) for b in "ABC" for s in ids}
    assert all(len(detail["branch_details"][b]["history"]) == 1 for b in "ABC")
    steps = [u["current_step"] for u in updates if "current_step" in u and " · Epoch " in u["current_step"]]
    assert [step.split(" · ")[0] for step in steps] == ["Nhánh A (1/3)", "Nhánh B (2/3)", "Nhánh C (3/3)"]
    ratios = [u["progress_ratio"] for u in updates if "progress_ratio" in u]
    assert ratios == sorted(ratios)
    assert ratios[-1] == 1.0
    records_path = get_cnn_runs_dir() / "best_runs.json"
    saved = json.loads(records_path.read_text(encoding="utf-8"))
    assert {r["branch"] for r in saved["best_runs"]} == {"A", "B", "C"}

    # Measure all three selected checkpoints without retraining; results are
    # stored with one protocol and exposed beside the existing test report.
    benchmark = client.post("/api/jobs", json={"sync": True, "job_type": "cnn_benchmark", "payload": {
        "selections": [{"run_id": run["run_id"], "branch": b, "training_seed": 2026} for b in "ABC"],
        "num_runs": 5, "warmup": 1,
    }}).json()
    assert benchmark["job"]["status"] == "succeeded", benchmark
    measured = client.get(f"/api/cnn/runs/{run['run_id']}").json()
    latency = measured["scenario_latency"]
    assert latency["protocol"]["device"] == "cpu"
    assert latency["protocol"]["benchmark_id"] == benchmark["job"]["job_id"]
    assert len(latency["results"]) == 9
    assert all(row["latency"]["cnn_forward"]["mean_ms"] > 0 and row["traditional"]["mean_ms"] > 0
               for row in latency["results"])
    for row in measured["scenario_evaluation"]["results"]:
        assert sum(sum(map(sum, group["raw"])) for group in row["confusion_matrices_by_snr"].values()) == row["samples"]
    assert (get_cnn_runs_dir() / run["run_id"] / "scenario_latency.csv").is_file()

    def cancel_in_first_epoch(*args):
        active = next(j for j in db.list_jobs() if j["status"] == "running" and j["job_type"] == "cnn_train")
        job_manager.job_manager.request_cancel(active["job_id"])
        return 1.0, 0.3

    monkeypatch.setattr(training, "train_one_epoch", cancel_in_first_epoch)
    cancelled = client.post("/api/jobs", json={
        "sync": True, "job_type": "cnn_train", "payload": {
            "branch": "ALL", "scenario_dataset_ids": ids, "device": "cpu", "epochs": 3,
        },
    }).json()
    assert cancelled["job"]["status"] == "cancelled", cancelled
    directory = get_cnn_runs_dir() / cancelled["run"]["run_id"]
    assert len(list(directory.rglob("best.pt"))) == 1
    assert not (directory / "branch_B").exists()
    assert not (directory / "scenario_evaluation.json").exists()
    assert json.loads(records_path.read_text(encoding="utf-8")) == saved


def test_three_scenario_experiment_from_generation_to_inference(client: FastAPISandboxClient) -> None:
    """Train exactly three checkpoints and reuse each on all three test datasets."""
    base = client.get("/api/config/baseline").json()["config"]
    ids, expected_lengths = {}, {}
    for scenario, symbols, cp, seed, frames in (
        ("TH1", 2, 16, 3101, 6), ("TH2", 4, 16, 3102, 8), ("TH5", 4, 4, 3105, 10),
    ):
        length = 64 * symbols
        response = client.post("/api/jobs", json={
            "sync": True, "job_type": "dataset_generate",
            "payload": {"dataset_name": scenario, "num_frames_per_condition": frames,
                        "snr_mode": "custom", "custom_snr_list": [10], "channel_types": ["rayleigh"],
                        "config": {**base, "cp_length": cp, "num_payload_symbols": symbols,
                                   "seed": seed, "allow_isi": scenario == "TH5", "payload_window_length": length}},
        })
        assert response.status_code == 200, response.json()
        run = response.json()["run"]
        assert run["status"] == "succeeded", run.get("error_text")
        ids[scenario] = run["dataset_id"]
        expected_lengths[scenario] = length

    runs = {}
    for branch in ("A", "B", "C"):
        response = client.post("/api/jobs", json={
            "sync": True, "job_type": "cnn_train",
            "payload": {"branch": branch, "scenario_dataset_ids": ids, "device": "cpu", "epochs": 1, "batch_size": 8},
        })
        assert response.status_code == 200, response.json()
        run = response.json()["run"]
        assert run["status"] == "succeeded", run.get("error_text")
        runs[branch] = run["run_id"]
        detail = client.get(f"/api/cnn/runs/{run['run_id']}").json()
        assert set(detail["branch_details"]) == {branch}
        rows = detail["scenario_evaluation"]["results"]
        assert all("rayleigh" in row["confusion_matrices_by_channel"] for row in rows)
        for row in rows:
            assert sum(map(sum, row["confusion_matrices_by_channel"]["rayleigh"])) == row["samples"]
        assert {(row["scenario"], row["branch"], row["dataset_id"]) for row in rows} == {
            (scenario, branch, dataset_id) for scenario, dataset_id in ids.items()
        }
        history = detail["branch_details"][branch]["history"]
        assert len({history[0][f"{scenario}_train_batches"] for scenario in ids}) == 1
        assert history[0]["val_macro_f1_worst"] == min(history[0][f"{scenario}_val_macro_f1"] for scenario in ids)
        assert sum(item["name"].endswith("best.pt") for item in detail["artifacts"]) == 1

        # Cross-run records are persisted automatically when training succeeds,
        # and the list API exposes the exact checkpoint's validation scores.
        from Web.backend.paths import get_cnn_runs_dir
        saved_records = json.loads((get_cnn_runs_dir() / "best_runs.json").read_text(encoding="utf-8"))
        record = next(r for r in saved_records["best_runs"] if r["branch"] == branch)
        assert record["run_id"] == run["run_id"]
        assert record["scenario_dataset_ids"] == ids
        assert record["worst_macro_f1"] == pytest.approx(history[0]["val_macro_f1_worst"])
        listing = client.get("/api/cnn/runs").json()
        assert next(r for r in listing["best_runs"] if r["branch"] == branch) == record
        assert next(r for r in listing["items"] if r["run_id"] == run["run_id"])["validation_records"]

        # Older reports also expose channel-specific matrices without retraining.
        report_path = Path(detail["run_dir"]) / "scenario_evaluation.json"
        old_report = json.loads(report_path.read_text(encoding="utf-8"))
        for row in old_report["results"]:
            row.pop("confusion_matrices_by_channel")
        report_path.write_text(json.dumps(old_report), encoding="utf-8")
        upgraded = client.get(f"/api/cnn/runs/{run['run_id']}").json()["scenario_evaluation"]["results"]
        assert all("rayleigh" in row["confusion_matrices_by_channel"] for row in upgraded)

    # Switch from L=128 to L=256 using the same checkpoint and the stored OFDM configuration.
    for scenario in ("TH1", "TH5"):
        response = client.post("/api/cnn/receiver-compare", json={
            "source_mode": "simulate", "dataset_id": ids[scenario], "run_id": runs["A"],
            "branch": "A", "selected_only": True, "channel_type": "rayleigh",
        })
        assert response.status_code == 200, response.json()
        assert response.json()["frame_info"]["window_length"] == expected_lengths[scenario]
        assert set(response.json()["cnn_receiver"]["branch_predictions"]) == {"A"}
        trace_response = client.post("/api/cnn/activation-trace", json={
            "mode": "inference", "source_mode": "simulate", "dataset_id": ids[scenario],
            "run_id": runs["A"], "branch": "A", "training_seed": 2026, "channel_type": "rayleigh",
        })
        assert trace_response.status_code == 200, trace_response.json()
        trace = trace_response.json()
        assert trace["frame_info"]["dataset_id"] == ids[scenario]
        assert trace["inputs"]["A"]["shape"] == [1, 2, expected_lengths[scenario]]
        assert set(trace["traces"]) == {"A"}
        assert trace["traces"]["A"]["best_epoch"] == 1
        assert trace["traces"]["A"]["checkpoint_metric"] == "worst_val_macro_f1"
        assert "TH5_val_macro_f1" in trace["traces"]["A"]["history"][0]

    # Verify re-evaluation writes back to the target run directory so GET /api/cnn/runs/{run_id} sees it.
    from Web.backend.services.cnn_service import find_cnn_run_dir
    run_a_dir = find_cnn_run_dir(runs["A"])
    assert run_a_dir is not None
    (run_a_dir / "scenario_evaluation.json").unlink()
    assert client.get(f"/api/cnn/runs/{runs['A']}").json()["scenario_evaluation"] is None

    response = client.post("/api/jobs", json={
        "sync": True, "job_type": "cnn_evaluate", "payload": {"target_run_id": runs["A"], "split": "test"},
    })
    assert response.status_code == 200, response.json()
    assert response.json()["run"]["status"] == "succeeded", response.json()["run"].get("error_text")
    reloaded = client.get(f"/api/cnn/runs/{runs['A']}").json()
    assert reloaded["scenario_evaluation"] is not None
    assert len(reloaded["scenario_evaluation"]["results"]) == 3

    # Verify activation trace simulated frame with TH5's stored L=256 config and run comparison metrics.
    trace_resp = client.post("/api/cnn/activation-trace", json={
        "mode": "inference", "source_mode": "simulate", "dataset_id": ids["TH5"],
        "mod_type": "16QAM", "channel_type": "rayleigh", "snr_db": 10.0, "seed": 3105,
        "run_id": runs["A"], "training_seed": 2026, "branch": "A",
    })
    assert trace_resp.status_code == 200, trace_resp.json()
    assert trace_resp.json()["inputs"]["A"]["shape"] == [1, 2, 256]

    cmp_runs = client.post("/api/runs/compare", json={"run_ids": [runs["A"], runs["C"]]})
    assert cmp_runs.status_code == 200, cmp_runs.json()
    cnn_rows = {r["run_id"]: r for r in cmp_runs.json()["cnn_classification_metrics"]}
    assert cnn_rows[runs["A"]]["f1_A"] is not None
    assert cnn_rows[runs["C"]]["f1_C"] is not None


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

    # 3b. Filter frames by condition (modulation x channel x SNR x split)
    flt_resp = client.get(
        f"/api/datasets/{ds_id}/frames?mod_type=16QAM&channel_type=rayleigh&snr_db=15.0"
    )
    assert flt_resp.status_code == 200
    flt_body = flt_resp.json()
    assert flt_body["total_matching"] == 4
    assert len(flt_body["items"]) == 4
    assert all(
        item["mod_type"] == "16QAM"
        and item["channel_type"] == "rayleigh"
        and item["snr_nominal_db"] == 15.0
        for item in flt_body["items"]
    )

    empty_flt = client.get(f"/api/datasets/{ds_id}/frames?channel_type=awgn")
    assert empty_flt.status_code == 200
    assert empty_flt.json()["total_matching"] == 0
    assert empty_flt.json()["items"] == []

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

