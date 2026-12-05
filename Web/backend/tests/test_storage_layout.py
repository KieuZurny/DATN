"""Storage layout, portable registry paths and historical dataset identities."""
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import sqlite3

import pytest
from fastapi import HTTPException, UploadFile
from ofdm.config import OFDMConfig
from Web.backend import paths
from Web.backend.api.routes import (
    get_dataset_endpoint, get_dataset_frame_endpoint, list_datasets_endpoint, upload_and_validate_dataset,
)
from Web.backend.repositories import db
from Web.backend.services import dataset_service


def test_default_locations_and_runtime_override_are_separate(tmp_path, monkeypatch):
    for key in ("OFDM_DATA_DIR", "OFDM_WEB_RUNS_DIR", "OFDM_CNN_RUNS_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(paths, "WEB_OUTPUTS_DIR", tmp_path / "outputs/web")
    monkeypatch.setattr(paths, "CNN_OUTPUTS_DIR", tmp_path / "outputs/cnn")
    assert paths.get_dataset_store_dir("demo") == tmp_path / "data/demo"
    assert paths.get_runs_dir() == tmp_path / "outputs/web"
    assert paths.get_cnn_runs_dir() == tmp_path / "outputs/cnn"
    assert not (tmp_path / "outputs/web/datasets").exists()

    isolated = tmp_path / "isolated"
    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(isolated))
    assert paths.get_dataset_store_dir("research") == isolated / "datasets/research"
    assert paths.get_cnn_runs_dir() == isolated / "cnn"
    explicit_data = tmp_path / "external-data"
    monkeypatch.setenv("OFDM_DATA_DIR", str(explicit_data))
    assert paths.get_dataset_store_dir("imported") == explicit_data / "imported"


def test_registry_paths_are_portable_and_resolve_outside_project_cwd(tmp_path, monkeypatch):
    database = tmp_path / "portable.db"
    db.init_db(database)
    monkeypatch.chdir(tmp_path)
    record = {
        "dataset_id": "canonical", "name": "portable", "npz_path": "data/portable.npz",
        "meta_path": "data/portable_meta.json", "fingerprint": "fake",
        "total_samples": 1, "window_length": 128, "file_size_bytes": 0,
    }
    db.insert_dataset_record(record, database)
    db.register_artifact("art", "portable.npz", "npz", "application/octet-stream",
                         Path("data/portable.npz"), dataset_id="canonical", db_path=database)
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT npz_path FROM datasets").fetchone()[0] == "data/portable.npz"
        assert conn.execute("SELECT file_path FROM artifacts").fetchone()[0] == "data/portable.npz"
        conn.execute("INSERT INTO dataset_aliases VALUES (?, ?)", ("historical", "canonical"))
    expected = str(paths.REPO_ROOT / "data/portable.npz")
    assert db.get_dataset_record("historical", database)["npz_path"] == expected
    assert db.get_dataset_record("historical", database)["dataset_id"] == "canonical"
    assert db.get_artifact("art", database)["file_path"] == expected
    assert len(db.list_dataset_records(database)) == 1


def test_research_dataset_uses_its_name_without_overwriting(tmp_path, monkeypatch):
    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("OFDM_DATA_DIR", raising=False)
    db.init_db()
    config = OFDMConfig(modulations=["QPSK"], channel_types=["awgn"])
    args = (config, "TH1_test", 6, "custom", [10], None, "research_run")
    record = dataset_service.generate_and_register_dataset(*args)
    expected = tmp_path / "runtime/datasets/research/TH1_test/TH1_test.npz"
    assert record["name"] == "TH1_test"
    assert Path(record["npz_path"]) == expected
    before = expected.read_bytes()
    with pytest.raises(FileExistsError, match="TH1_test"):
        dataset_service.generate_and_register_dataset(*args)
    assert expected.read_bytes() == before


def test_deleted_dataset_disappears_but_keeps_registry_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("OFDM_DATA_DIR", raising=False)
    db.init_db()
    config = OFDMConfig(modulations=["QPSK"], channel_types=["awgn"])
    data = dataset_service.generate_and_register_dataset(config, "TH1_test", 6, "custom", [10], None, "research_run")
    dataset_id = data["dataset_id"]
    assert get_dataset_endpoint(dataset_id)["dataset_id"] == dataset_id
    assert list_datasets_endpoint()["items"][0]["dataset_id"] == dataset_id

    for filename in ("npz_path", "meta_path"):
        path = Path(data[filename])
        original = path.read_bytes()
        path.unlink()
        assert list_datasets_endpoint()["items"] == []
        for request in (lambda: get_dataset_endpoint(dataset_id),
                        lambda: get_dataset_frame_endpoint(dataset_id, 1)):
            with pytest.raises(HTTPException) as error:
                request()
            assert error.value.status_code == 404
        assert db.get_dataset_record(dataset_id)["run_id"] == "research_run"
        path.write_bytes(original)
        assert list_datasets_endpoint()["items"][0]["dataset_id"] == dataset_id


def test_discovery_and_concurrent_import_preserve_dataset_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("OFDM_DATA_DIR", raising=False)
    db.init_db()
    created = dataset_service.generate_and_register_dataset(
        OFDMConfig(modulations=["QPSK"], channel_types=["awgn"]),
        "demo", 12, "demo", None, None, "original_run",
    )
    assert Path(created["npz_path"]).is_relative_to(tmp_path / "runtime/datasets/demo")
    first = dataset_service.discover_repo_datasets()
    assert len(first) == 1
    assert first[0]["dataset_id"] == created["dataset_id"]
    assert first[0]["run_id"] == "original_run"
    assert first[0]["created_at"] == created["created_at"]
    assert len(first[0]["artifacts"]) == len(created["artifacts"])
    original_loader = dataset_service.load_dataset
    def unexpected_reload(*args, **kwargs):
        raise AssertionError("Unchanged bundle was decompressed again")
    monkeypatch.setattr(dataset_service, "load_dataset", unexpected_reload)
    dataset_service.discover_repo_datasets()
    monkeypatch.setattr(dataset_service, "load_dataset", original_loader)
    with ThreadPoolExecutor(max_workers=2) as executor:
        imported = list(executor.map(dataset_service.validate_and_import_dataset_from_path,
                                     [created["npz_path"], created["npz_path"]]))
    assert {row["dataset_id"] for row in imported} == {created["dataset_id"]}
    assert len(db.list_dataset_records()) == 1
    assert db.get_dataset_record(created["dataset_id"])["run_id"] == "original_run"


def test_repeat_upload_reuses_identical_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("OFDM_WEB_RUNS_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("OFDM_DATA_DIR", raising=False)
    db.init_db()
    from ofdm.dataset import generate_dataset
    bundle = tmp_path / "source"
    generate_dataset(OFDMConfig(modulations=["QPSK"], channel_types=["awgn"]),
                     num_frames_per_condition=12, snr_list=[10.0], output_dir=bundle,
                     dataset_name="upload")
    def upload():
        return upload_and_validate_dataset(
            UploadFile(filename="upload.npz", file=io.BytesIO((bundle / "upload.npz").read_bytes())),
            UploadFile(filename="upload_meta.json", file=io.BytesIO((bundle / "upload_meta.json").read_bytes())),
            "uploaded demo",
        )["dataset"]
    first, second = upload(), upload()
    assert first["dataset_id"] == second["dataset_id"]
    assert first["npz_path"] == second["npz_path"]
    assert len(db.list_dataset_records()) == 1
    assert len(list(paths.get_dataset_store_dir("imported").glob("upload_*"))) == 1


def test_backend_loads_flat_ofdm_config_outside_repository_cwd(tmp_path, monkeypatch):
    import ofdm

    monkeypatch.chdir(tmp_path)
    assert Path(ofdm.__file__).resolve().parent == paths.REPO_ROOT / "ofdm"
    assert paths.OFDM_PKG_DIR == paths.REPO_ROOT / "ofdm"
    assert paths.BASELINE_CONFIG_PATH == paths.OFDM_PKG_DIR / "configs/ofdm_baseline.json"
    config = OFDMConfig.from_json(paths.BASELINE_CONFIG_PATH)
    assert config.nfft == 64
    assert config.cp_length == 16
