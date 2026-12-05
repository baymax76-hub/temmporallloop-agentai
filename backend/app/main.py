"""LearnMate AI — FastAPI entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .configuration import settings as cfg
from .database.db import init_db
from .routes import (
    analytics_routes,
    auth_routes,
    chat_routes,
    document_routes,
    planner_routes,
    quiz_routes,
    safety_routes,
)
from .safety.guardrails import is_kill_switch_enabled
from .services.llm_service import llm_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="LearnMate AI — Adaptive Agentic Learning Assistant",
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

app.include_router(auth_routes.router)
app.include_router(document_routes.router)
app.include_router(chat_routes.router)
app.include_router(quiz_routes.router)
app.include_router(analytics_routes.router)
app.include_router(planner_routes.router)
app.include_router(safety_routes.router)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "gemini_configured": llm_service.is_configured,
        "gemini_model": cfg.settings.gemini_model,
        "ai_kill_switch": is_kill_switch_enabled(),
    }


_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    _ASSETS = _FRONTEND_DIST / "assets"
    if _ASSETS.is_dir():
        app.mount("/assets", StaticFiles(directory=_ASSETS), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_FRONTEND_DIST / "index.html")
