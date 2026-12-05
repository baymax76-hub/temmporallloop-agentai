"""Application settings and environment discovery."""

from __future__ import annotations

import os
from pathlib import Path


def _load_env(path: Path, override: bool = False) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and (override or k not in os.environ):
            os.environ[k] = v


BASE_DIR = Path(__file__).resolve().parents[3]
BACKEND_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BACKEND_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"
DB_PATH = DATA_DIR / "learnmate.db"

# Load project .env first, or fallback to existing workspace .env
_load_env(BASE_DIR.parent / "adaptive-ai-learning-assistant" / ".env", override=False)
_load_env(BASE_DIR.parent / ".env", override=False)
_load_env(BACKEND_DIR / ".env", override=True)
_load_env(BASE_DIR / ".env", override=True)

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)


class Settings:
    gemini_api_key: str = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    gemini_embedding_model: str = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    auth_secret: str = os.environ.get("AUTH_SECRET", "learnmate-dev-secret-key-change-me").strip()
    max_upload_mb: int = int(os.environ.get("MAX_UPLOAD_MB", "20"))
    rate_limit_per_minute: int = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "40"))
    llm_timeout_seconds: int = int(os.environ.get("LLM_TIMEOUT_SECONDS", "25"))
    enable_easyocr_fallback: bool = os.environ.get("ENABLE_EASYOCR_FALLBACK", "true").lower() == "true"
    initial_kill_switch: bool = os.environ.get("AI_KILL_SWITCH", "false").lower() == "true"


settings = Settings()
