"""
SQLite persistence layer for runs, jobs, datasets, artifacts, and saved configs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from Web.backend.paths import get_db_path, resolve_project_path, stored_project_path


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def sanitize_json_value(obj: Any) -> Any:
    """Recursively sanitize Python/NumPy objects into strict RFC-8259 JSON values.

    Replaces NaN / +/-Infinity with None so responses never contain invalid JSON tokens.
    """
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    # Handle numpy scalars/arrays if passed
    if hasattr(obj, "tolist"):
        return sanitize_json_value(obj.tolist())
    return str(obj)


def json_dumps_safe(obj: Any) -> str:
    """Dump object to strict JSON string safely."""
    return json.dumps(sanitize_json_value(obj), ensure_ascii=False)


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Create a thread-safe SQLite connection with row factory."""
    target = db_path or get_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize SQLite schema if not already created."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                job_id TEXT,
                run_type TEXT NOT NULL,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                duration_sec REAL,
                config_json TEXT,
                effective_snr_json TEXT,
                seed INTEGER,
                channel_type TEXT,
                modulations_json TEXT,
                branch TEXT,
                dataset_id TEXT,
                dataset_fingerprint TEXT,
                parent_run_id TEXT,
                code_version TEXT,
                env_json TEXT,
                metrics_json TEXT,
                summary_json TEXT,
                logs_text TEXT,
                error_text TEXT
            );

            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL,
                current_step TEXT,
                completed_units INTEGER,
                total_units INTEGER,
                progress_ratio REAL,
                request_json TEXT,
                error_text TEXT,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT
            );

            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                run_id TEXT,
                npz_path TEXT NOT NULL,
                meta_path TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                schema_version TEXT,
                total_samples INTEGER NOT NULL,
                window_length INTEGER NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                seed INTEGER,
                config_json TEXT,
                summary_json TEXT,
                validation_json TEXT,
                has_diagnostics INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dataset_aliases (
                alias_id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS artifacts (
                artifact_id TEXT PRIMARY KEY,
                run_id TEXT,
                dataset_id TEXT,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                complete INTEGER DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS saved_configs (
                config_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT,
                config_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_runs_type_status ON runs(run_type, status);
            CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
            CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts(run_id);
            """
        )
        conn.commit()


def mark_orphaned_jobs_interrupted(db_path: Optional[Path] = None) -> int:
    """Mark any active jobs/runs from a previous backend process as 'interrupted'.

    Per specification section 7: when backend restarts, jobs that lost their worker
    must be marked 'interrupted' (never auto-completed or silently restarted),
    and partial artifacts marked incomplete.
    """
    now = utc_now_iso()
    reason = "Tác vụ bị gián đoạn (interrupted) do backend khởi động lại hoặc mất kết nối worker."
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT job_id, run_id FROM jobs WHERE status IN ('queued', 'running', 'cancelling')"
        ).fetchall()
        if not rows:
            return 0

        run_ids = [r["run_id"] for r in rows]
        conn.execute(
            """
            UPDATE jobs
            SET status = 'interrupted',
                current_step = 'Bị gián đoạn do khởi động lại backend',
                error_text = COALESCE(error_text, ?),
                finished_at = ?
            WHERE status IN ('queued', 'running', 'cancelling')
            """,
            (reason, now),
        )
        conn.execute(
            """
            UPDATE runs
            SET status = 'interrupted',
                error_text = COALESCE(error_text, ?),
                finished_at = ?
            WHERE status IN ('queued', 'running', 'cancelling')
            """,
            (reason, now),
        )
        for rid in run_ids:
            conn.execute("UPDATE artifacts SET complete = 0 WHERE run_id = ?", (rid,))
        conn.commit()
        return len(rows)


def insert_run(run_data: Dict[str, Any], db_path: Optional[Path] = None) -> None:
    """Insert a new run record."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO runs (
                run_id, job_id, run_type, title, status, created_at, started_at,
                finished_at, duration_sec, config_json, effective_snr_json, seed,
                channel_type, modulations_json, branch, dataset_id, dataset_fingerprint,
                parent_run_id, code_version, env_json, metrics_json, summary_json,
                logs_text, error_text
            ) VALUES (
                :run_id, :job_id, :run_type, :title, :status, :created_at, :started_at,
                :finished_at, :duration_sec, :config_json, :effective_snr_json, :seed,
                :channel_type, :modulations_json, :branch, :dataset_id, :dataset_fingerprint,
                :parent_run_id, :code_version, :env_json, :metrics_json, :summary_json,
                :logs_text, :error_text
            )
            """,
            {
                "run_id": run_data["run_id"],
                "job_id": run_data.get("job_id"),
                "run_type": run_data["run_type"],
                "title": run_data["title"],
                "status": run_data["status"],
                "created_at": run_data.get("created_at", utc_now_iso()),
                "started_at": run_data.get("started_at"),
                "finished_at": run_data.get("finished_at"),
                "duration_sec": run_data.get("duration_sec"),
                "config_json": json_dumps_safe(run_data.get("config", {})),
                "effective_snr_json": json_dumps_safe(run_data.get("effective_snr_list", [])),
                "seed": run_data.get("seed"),
                "channel_type": run_data.get("channel_type"),
                "modulations_json": json_dumps_safe(run_data.get("modulations", [])),
                "branch": run_data.get("branch"),
                "dataset_id": run_data.get("dataset_id"),
                "dataset_fingerprint": run_data.get("dataset_fingerprint"),
                "parent_run_id": run_data.get("parent_run_id"),
                "code_version": run_data.get("code_version"),
                "env_json": json_dumps_safe(run_data.get("environment", {})),
                "metrics_json": json_dumps_safe(run_data.get("metrics", {})),
                "summary_json": json_dumps_safe(run_data.get("summary", {})),
                "logs_text": run_data.get("logs_text", ""),
                "error_text": run_data.get("error_text"),
            },
        )
        conn.commit()


def update_run(run_id: str, updates: Dict[str, Any], db_path: Optional[Path] = None) -> None:
    """Update fields on an existing run record."""
    allowed_direct = {
        "status",
        "started_at",
        "finished_at",
        "duration_sec",
        "dataset_id",
        "dataset_fingerprint",
        "logs_text",
        "error_text",
        "title",
    }
    json_map = {
        "config": "config_json",
        "effective_snr_list": "effective_snr_json",
        "modulations": "modulations_json",
        "environment": "env_json",
        "metrics": "metrics_json",
        "summary": "summary_json",
    }
    clauses = []
    params: Dict[str, Any] = {"run_id": run_id}
    for k, v in updates.items():
        if k in allowed_direct:
            clauses.append(f"{k} = :{k}")
            params[k] = v
        elif k in json_map:
            col = json_map[k]
            clauses.append(f"{col} = :{col}")
            params[col] = json_dumps_safe(v)

    if not clauses:
        return
    sql = f"UPDATE runs SET {', '.join(clauses)} WHERE run_id = :run_id"
    with get_connection(db_path) as conn:
        conn.execute(sql, params)
        conn.commit()


def _deserialize_run_row(row: sqlite3.Row, artifacts: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    d = dict(row)
    return {
        "run_id": d["run_id"],
        "job_id": d["job_id"],
        "run_type": d["run_type"],
        "title": d["title"],
        "status": d["status"],
        "created_at": d["created_at"],
        "started_at": d["started_at"],
        "finished_at": d["finished_at"],
        "duration_sec": d["duration_sec"],
        "config": json.loads(d["config_json"]) if d["config_json"] else {},
        "effective_snr_list": json.loads(d["effective_snr_json"]) if d["effective_snr_json"] else [],
        "seed": d["seed"],
        "channel_type": d["channel_type"],
        "modulations": json.loads(d["modulations_json"]) if d["modulations_json"] else [],
        "branch": d["branch"],
        "dataset_id": d["dataset_id"],
        "dataset_fingerprint": d["dataset_fingerprint"],
        "parent_run_id": d["parent_run_id"],
        "code_version": d["code_version"],
        "environment": json.loads(d["env_json"]) if d["env_json"] else {},
        "metrics": json.loads(d["metrics_json"]) if d["metrics_json"] else {},
        "summary": json.loads(d["summary_json"]) if d["summary_json"] else {},
        "logs_text": d["logs_text"] or "",
        "error_text": d["error_text"],
        "artifacts": artifacts if artifacts is not None else [],
    }


def get_run(run_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Retrieve a single run with its registered artifacts."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            return None
        art_rows = conn.execute(
            "SELECT * FROM artifacts WHERE run_id = ? ORDER BY created_at ASC", (run_id,)
        ).fetchall()
        arts = [_deserialize_artifact_row(a) for a in art_rows]
        return _deserialize_run_row(row, arts)


def list_runs(
    run_type: Optional[str] = None,
    status: Optional[str] = None,
    dataset_id: Optional[str] = None,
    channel_type: Optional[str] = None,
    branch: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """List runs with filtering and pagination."""
    where_clauses = []
    params: List[Any] = []
    if run_type:
        where_clauses.append("run_type = ?")
        params.append(run_type)
    if status:
        where_clauses.append("status = ?")
        params.append(status)
    if dataset_id:
        where_clauses.append("dataset_id = ?")
        params.append(dataset_id)
    if channel_type:
        where_clauses.append("channel_type = ?")
        params.append(channel_type)
    if branch:
        where_clauses.append("branch = ?")
        params.append(branch)
    if search:
        where_clauses.append("(run_id LIKE ? OR title LIKE ?)")
        q = f"%{search}%"
        params.extend([q, q])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    with get_connection(db_path) as conn:
        total_row = conn.execute(f"SELECT COUNT(*) AS cnt FROM runs {where_sql}", params).fetchone()
        total = int(total_row["cnt"]) if total_row else 0

        rows = conn.execute(
            f"SELECT * FROM runs {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()

        items = []
        for r in rows:
            art_rows = conn.execute(
                "SELECT * FROM artifacts WHERE run_id = ? ORDER BY created_at ASC", (r["run_id"],)
            ).fetchall()
            items.append(_deserialize_run_row(r, [_deserialize_artifact_row(a) for a in art_rows]))

    return {"total": total, "items": items, "limit": limit, "offset": offset}


def insert_job(job_data: Dict[str, Any], db_path: Optional[Path] = None) -> None:
    """Insert a new job record."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, run_id, job_type, status, current_step,
                completed_units, total_units, progress_ratio,
                request_json, error_text, created_at, started_at, finished_at
            ) VALUES (
                :job_id, :run_id, :job_type, :status, :current_step,
                :completed_units, :total_units, :progress_ratio,
                :request_json, :error_text, :created_at, :started_at, :finished_at
            )
            """,
            {
                "job_id": job_data["job_id"],
                "run_id": job_data["run_id"],
                "job_type": job_data["job_type"],
                "status": job_data["status"],
                "current_step": job_data.get("current_step", "Đang xếp hàng..."),
                "completed_units": job_data.get("completed_units"),
                "total_units": job_data.get("total_units"),
                "progress_ratio": job_data.get("progress_ratio"),
                "request_json": json_dumps_safe(job_data.get("request", {})),
                "error_text": job_data.get("error_text"),
                "created_at": job_data.get("created_at", utc_now_iso()),
                "started_at": job_data.get("started_at"),
                "finished_at": job_data.get("finished_at"),
            },
        )
        conn.commit()


def update_job(job_id: str, updates: Dict[str, Any], db_path: Optional[Path] = None) -> None:
    """Update fields on a job record."""
    allowed = {
        "status",
        "current_step",
        "completed_units",
        "total_units",
        "progress_ratio",
        "error_text",
        "started_at",
        "finished_at",
    }
    clauses = []
    params: Dict[str, Any] = {"job_id": job_id}
    for k, v in updates.items():
        if k in allowed:
            clauses.append(f"{k} = :{k}")
            params[k] = v
    if not clauses:
        return
    with get_connection(db_path) as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(clauses)} WHERE job_id = :job_id", params)
        conn.commit()


def get_job(job_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Retrieve a single job record."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["request"] = json.loads(d.pop("request_json")) if d.get("request_json") else {}
        return d


def list_jobs(limit: int = 50, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """List recent jobs."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["request"] = json.loads(d.pop("request_json")) if d.get("request_json") else {}
            result.append(d)
        return result


def register_artifact(
    artifact_id: str,
    name: str,
    kind: str,
    mime_type: str,
    file_path: Path,
    run_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    complete: bool = True,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Register an output file as a downloadable artifact."""
    resolved = resolve_project_path(file_path)
    size_bytes = resolved.stat().st_size if resolved.exists() else 0
    now = utc_now_iso()
    record = {
        "artifact_id": artifact_id,
        "run_id": run_id,
        "dataset_id": dataset_id,
        "name": name,
        "kind": kind,
        "mime_type": mime_type,
        "file_path": stored_project_path(resolved),
        "size_bytes": int(size_bytes),
        "complete": 1 if complete else 0,
        "created_at": now,
    }
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT created_at FROM artifacts WHERE artifact_id = ?", (artifact_id,)
        ).fetchone()
        if existing:
            record["created_at"] = existing["created_at"]
        conn.execute(
            """
            INSERT OR REPLACE INTO artifacts (
                artifact_id, run_id, dataset_id, name, kind, mime_type,
                file_path, size_bytes, complete, created_at
            ) VALUES (
                :artifact_id, :run_id, :dataset_id, :name, :kind, :mime_type,
                :file_path, :size_bytes, :complete, :created_at
            )
            """,
            record,
        )
        conn.commit()
    return _deserialize_artifact_row(record)


def _deserialize_artifact_row(row: Any) -> Dict[str, Any]:
    """Resolve portable stored paths at the API boundary for legacy consumers."""
    record = dict(row)
    record["file_path"] = str(resolve_project_path(record["file_path"]))
    return record


def get_artifact(artifact_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Look up an artifact by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)).fetchone()
        return _deserialize_artifact_row(row) if row else None


def insert_dataset_record(ds_data: Dict[str, Any], db_path: Optional[Path] = None) -> None:
    """Insert or replace a dataset registry record."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO datasets (
                dataset_id, name, run_id, npz_path, meta_path, fingerprint,
                schema_version, total_samples, window_length, file_size_bytes,
                seed, config_json, summary_json, validation_json,
                has_diagnostics, created_at
            ) VALUES (
                :dataset_id, :name, :run_id, :npz_path, :meta_path, :fingerprint,
                :schema_version, :total_samples, :window_length, :file_size_bytes,
                :seed, :config_json, :summary_json, :validation_json,
                :has_diagnostics, :created_at
            )
            """,
            {
                "dataset_id": ds_data["dataset_id"],
                "name": ds_data["name"],
                "run_id": ds_data.get("run_id"),
                "npz_path": stored_project_path(ds_data["npz_path"]),
                "meta_path": stored_project_path(ds_data["meta_path"]),
                "fingerprint": ds_data["fingerprint"],
                "schema_version": ds_data.get("schema_version", "1.0.0"),
                "total_samples": int(ds_data["total_samples"]),
                "window_length": int(ds_data["window_length"]),
                "file_size_bytes": int(ds_data["file_size_bytes"]),
                "seed": ds_data.get("seed"),
                "config_json": json_dumps_safe(ds_data.get("config", {})),
                "summary_json": json_dumps_safe(ds_data.get("summary", {})),
                "validation_json": json_dumps_safe(ds_data.get("validation", {})),
                "has_diagnostics": 1 if ds_data.get("has_diagnostics") else 0,
                "created_at": ds_data.get("created_at", utc_now_iso()),
            },
        )
        conn.commit()


def _deserialize_dataset_row(row: sqlite3.Row, artifacts: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    d = dict(row)
    return {
        "dataset_id": d["dataset_id"],
        "name": d["name"],
        "run_id": d["run_id"],
        "npz_path": str(resolve_project_path(d["npz_path"])),
        "meta_path": str(resolve_project_path(d["meta_path"])),
        "fingerprint": d["fingerprint"],
        "schema_version": d["schema_version"],
        "total_samples": d["total_samples"],
        "window_length": d["window_length"],
        "file_size_bytes": d["file_size_bytes"],
        "seed": d["seed"],
        "config": json.loads(d["config_json"]) if d["config_json"] else {},
        "summary": json.loads(d["summary_json"]) if d["summary_json"] else {},
        "validation": json.loads(d["validation_json"]) if d["validation_json"] else {},
        "has_diagnostics": bool(d["has_diagnostics"]),
        "created_at": d["created_at"],
        "artifacts": artifacts if artifacts is not None else [],
    }


def get_dataset_record(dataset_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Retrieve a single dataset record by ID."""
    with get_connection(db_path) as conn:
        alias = conn.execute(
            "SELECT dataset_id FROM dataset_aliases WHERE alias_id = ?", (dataset_id,)
        ).fetchone()
        canonical_id = alias["dataset_id"] if alias else dataset_id
        row = conn.execute("SELECT * FROM datasets WHERE dataset_id = ?", (canonical_id,)).fetchone()
        if not row:
            return None
        art_rows = conn.execute(
            "SELECT * FROM artifacts WHERE dataset_id = ? ORDER BY created_at ASC", (canonical_id,)
        ).fetchall()
        return _deserialize_dataset_row(row, [_deserialize_artifact_row(a) for a in art_rows])


def list_dataset_records(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """List all registered datasets ordered by newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
        items = []
        for r in rows:
            art_rows = conn.execute(
                "SELECT * FROM artifacts WHERE dataset_id = ? ORDER BY created_at ASC", (r["dataset_id"],)
            ).fetchall()
            items.append(_deserialize_dataset_row(r, [_deserialize_artifact_row(a) for a in art_rows]))
        return items


def save_config_preset(
    config_id: str,
    name: str,
    description: str,
    config_dict: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Save a user configuration copy."""
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO saved_configs (config_id, name, description, config_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (config_id, name, description, json_dumps_safe(config_dict), now),
        )
        conn.commit()
    return {
        "config_id": config_id,
        "name": name,
        "description": description,
        "config": config_dict,
        "created_at": now,
    }


def list_saved_configs(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """List saved configuration copies."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM saved_configs ORDER BY created_at DESC").fetchall()
        return [
            {
                "config_id": r["config_id"],
                "name": r["name"],
                "description": r["description"],
                "config": json.loads(r["config_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
