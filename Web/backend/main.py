"""
FastAPI Application Entrypoint for OFDM & CNN Lab (`Web/backend/main.py`).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from Web.backend.api.routes import router as api_router
from Web.backend.paths import WEB_DIR, get_runs_dir
from Web.backend.repositories.db import init_db, mark_orphaned_jobs_interrupted
from Web.backend.services.dataset_service import discover_repo_datasets


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite schema and mark any orphaned jobs from prior crashes as interrupted."""
    get_runs_dir()
    init_db()
    mark_orphaned_jobs_interrupted()
    discover_repo_datasets()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="OFDM & CNN Lab API",
        description="Bàn thí nghiệm lớp vật lý OFDM băng gốc và hợp đồng thực nghiệm nhận dạng điều chế CNN (QPSK/16QAM/64QAM).",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    # Optionally serve frontend production build if Web/frontend/dist exists
    frontend_dist = WEB_DIR / "frontend" / "dist"
    if frontend_dist.exists() and (frontend_dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend_static")

    return app


app = create_app()
