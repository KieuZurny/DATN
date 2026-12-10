"""Real forward traces, paired input provenance, and safe empty/partial states."""
import hashlib
import json

import numpy as np
import pytest
import torch
from fastapi import HTTPException
from pydantic import ValidationError

from Cnn.model import CNN1D
from ofdm.config import OFDMConfig
from ofdm.dataset import generate_dataset
from Web.backend.api.schemas import CNNActivationTraceRequest
from Web.backend.services import cnn_activation_service as service


def request(**updates):
    return CNNActivationTraceRequest(**updates).model_dump()


@pytest.fixture
def checkpoint_store(tmp_path, monkeypatch):
    """Small random test weights only; no training and no research assets."""
    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "runtime"))
    from Web.backend.paths import get_cnn_runs_dir
    folder = get_cnn_runs_dir() / "fixture"
    for index, branch in enumerate(("A", "B", "C")):
        torch.manual_seed(900 + index)
        model = CNN1D(architecture="multiscale_rescnn1d", conv1_channels=4, conv2_channels=6, fc1_units=5)
        path = folder / f"branch_{branch}" / "seed_12"
        path.mkdir(parents=True)
        torch.save({
            "state_dict": model.state_dict(), "model_config": {
                "num_classes": 3, "in_channels": 2, "conv1_channels": 4, "conv1_kernel": 7,
                "conv2_channels": 6, "conv2_kernel": 5, "fc1_units": 5, "dropout_rate": 0.3,
            }, "L": 128, "branch": branch, "training_seed": 12,
            "class_mapping": ["64QAM", "QPSK", "16QAM"],
            "norm_info": {"type": "window_rms_unit_energy", "epsilon": 1e-12},
            "training_config": {"max_epochs": 2},
        }, path / "best.pt")
        (path / "history.json").write_text(json.dumps([
            {"epoch": 1, "train_loss": 1.2, "val_loss": 1.3, "train_acc": 0.3, "val_acc": 0.2},
            {"epoch": 2, "train_loss": 1.1, "val_loss": 1.2, "train_acc": 0.4, "val_acc": 0.3},
        ]), encoding="utf-8")
    return folder


def test_trace_matches_normal_forward_and_cleans_hooks_without_changing_weights():
    torch.manual_seed(42)
    model = CNN1D(architecture="multiscale_rescnn1d").eval()
    sample = np.random.default_rng(3).normal(size=(2, 128)).astype(np.float32)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.inference_mode():
        expected = model(torch.from_numpy(sample).unsqueeze(0))[0]
    trace = service._trace_model(model, {"class_mapping": ["B", "A", "C"], "L": 128}, sample)
    np.testing.assert_allclose(trace["logits"], expected.numpy(), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(trace["probabilities"], torch.softmax(expected, dim=0).numpy(), rtol=1e-6)
    assert trace["predicted_class"] == ["B", "A", "C"][int(expected.argmax())]
    assert [layer["shape"] for layer in trace["layers"]] == [[1,2,128],[1,64,128],[1,128,128],[1,256],[1,64],[1,3],[1,3]]
    legacy_model = CNN1D(architecture="legacy_cnn1d").eval()
    legacy_trace = service._trace_model(legacy_model, {"class_mapping": ["B", "A", "C"], "L": 128}, sample)
    assert [layer["shape"] for layer in legacy_trace["layers"]] == [[1,2,128],[1,64,128],[1,128,128],[1,128],[1,64],[1,3],[1,3]]
    assert all(not module._forward_hooks for module in model.modules())
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
    assert model.training is False
    for layer in trace["layers"]:
        assert len(layer["values"]) <= 8
        assert all(len(row) <= 48 for row in layer["values"])
    input_layer = trace["layers"][0]
    np.testing.assert_array_equal(input_layer["values"], sample[np.ix_(input_layer["channel_indices"],input_layer["position_indices"])])


def test_hooks_removed_after_forward_failure(monkeypatch):
    model = CNN1D(architecture="multiscale_rescnn1d")
    def fail(_input):
        raise RuntimeError("deliberate forward failure")
    monkeypatch.setattr(model.fc2, "forward", fail)
    with pytest.raises(RuntimeError, match="deliberate"):
        service._trace_model(model, {"class_mapping": ["a","b","c"],"L":128}, np.zeros((2,128),dtype=np.float32))
    assert all(not module._forward_hooks for module in model.modules())
    assert model.training is True


def test_architecture_mode_uses_no_checkpoint_and_no_invented_prediction(monkeypatch):
    def forbidden(*args):
        pytest.fail("Architecture mode must not load or initialize a model")
    monkeypatch.setattr(service, "load_model_checkpoint", forbidden)
    monkeypatch.setattr(service, "find_best_checkpoint_for_branch", forbidden)
    result = service.build_activation_trace(request())
    assert result["traces"] == {} and result["errors"] == {}
    assert len(result["architecture"]) == 7
    assert all(not layer["values"] and layer["mean"] is None for layer in result["architecture"])
    assert result["inputs"]["A"]["shape"] == [1,2,128]
    assert "probabilities" not in result


def test_all_branches_come_from_one_simulation_and_use_own_checkpoint(checkpoint_store, monkeypatch):
    original = service.simulate_single_frame
    simulations = []
    def spy(**kwargs):
        simulation = original(**kwargs)
        simulations.append(simulation)
        return simulation
    monkeypatch.setattr(service, "simulate_single_frame", spy)
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in checkpoint_store.rglob("*") if path.is_file()}
    result = service.build_activation_trace(request(mode="inference", run_id="fixture", training_seed=12))
    assert len(simulations) == 1 and set(result["traces"]) == {"A","B","C"}
    for branch in ("A","B","C"):
        trace = result["traces"][branch]
        layer = trace["layers"][0]
        np.testing.assert_array_equal(layer["values"], simulations[0][branch][np.ix_(layer["channel_indices"],layer["position_indices"])])
        assert f"branch_{branch}" in trace["checkpoint"] and trace["training_seed"] == 12
        assert trace["class_names"] == ["64QAM", "QPSK", "16QAM"]
        assert trace["is_smoke"] is True and len(trace["history"]) == 2
        assert trace["num_parameters"] != 50499  # Actual checkpoint architecture, not hard-coded UI sizes.
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path,digest in hashes.items())
    assert len(json.dumps(result, allow_nan=False)) < 120000


def test_dataset_inputs_are_exact_and_invalid_frames_do_not_fall_back(tmp_path, checkpoint_store, monkeypatch):
    arrays, metadata = generate_dataset(OFDMConfig(), num_frames_per_condition=6, snr_list=[10],
                                       output_dir=tmp_path, dataset_name="bundle")
    monkeypatch.setattr(service, "get_dataset_record", lambda _: {"dataset_id":"bundle", "name":"Fixture", "npz_path": str(tmp_path / "bundle.npz")})
    def forbidden(**kwargs):
        pytest.fail("Existing dataset must never be simulated or normalized again")
    monkeypatch.setattr(service, "simulate_single_frame", forbidden)
    result = service.build_activation_trace(request(mode="inference", source_mode="dataset",dataset_id="bundle",frame_id=2,run_id="fixture",training_seed=12))
    assert result["frame_info"]["frame_id"] == 2 and result["frame_info"]["snr_db"] == 10
    for branch in ("A","B","C"):
        view = result["inputs"][branch]
        np.testing.assert_array_equal(view["i"], arrays[branch][1,0,view["positions"]])
    with pytest.raises(ValueError, match="99999"):
        service.build_activation_trace(request(source_mode="dataset",dataset_id="bundle",frame_id=99999))


def test_partial_missing_checkpoint_is_per_branch_and_total_failure_is_error(checkpoint_store):
    (checkpoint_store/"branch_B/seed_12/best.pt").unlink()
    result = service.build_activation_trace(request(mode="inference",run_id="fixture",training_seed=12))
    assert set(result["traces"]) == {"A","C"} and "B" in result["errors"]
    with pytest.raises(ValueError, match="Không có checkpoint"):
        service.build_activation_trace(request(mode="inference",run_id="missing",training_seed=12))


@pytest.mark.parametrize("update", [{"L":64,"fixed_length":True},{"branch":"B"},{"training_seed":13},{"norm_info":{"type":"other"}}, {"norm_info":{"type":"window_rms_unit_energy","epsilon":1e-3}}])
def test_incompatible_checkpoint_not_presented_as_prediction(checkpoint_store, update):
    path=checkpoint_store/"branch_A/seed_12/best.pt"
    payload=torch.load(path,weights_only=True);payload.update(update);torch.save(payload,path)
    result=service.build_activation_trace(request(mode="inference",run_id="fixture",training_seed=12))
    assert "A" not in result["traces"] and result["errors"]["A"]


def test_invalid_optional_history_does_not_hide_valid_inference(checkpoint_store):
    (checkpoint_store/"branch_C/seed_12/history.json").write_text("{",encoding="utf-8")
    result=service.build_activation_trace(request(mode="inference",run_id="fixture",training_seed=12))
    assert result["traces"]["C"]["history"] == []
    assert result["traces"]["C"]["history_notice"]


@pytest.mark.parametrize("update", [{"frame_id":0},{"seed":-1},{"training_seed":2**32},{"branch":"D"},{"source_mode":"other"},{"snr_db":float("nan")}])
def test_request_validation(update):
    with pytest.raises(ValidationError):
        request(**update)


def test_route_architecture_and_inference_errors():
    from Web.backend.api.routes import cnn_activation_trace_endpoint
    assert cnn_activation_trace_endpoint(CNNActivationTraceRequest())["mode"] == "architecture"
    with pytest.raises(HTTPException) as error:
        cnn_activation_trace_endpoint(CNNActivationTraceRequest(mode="inference"))
    assert error.value.status_code == 422
