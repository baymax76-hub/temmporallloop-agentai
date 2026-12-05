"""SQLite database initialization, connection helper, and audit logging."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from ..configuration import settings as cfg

SCHEMA_FILE = Path(__file__).resolve().parent / "schema.sql"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: Path | None = None) -> None:
    target = db_path or cfg.DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_FILE.read_text(encoding="utf-8")
    with sqlite3.connect(target) as conn:
        conn.executescript(schema_sql)
        cur = conn.execute("SELECT value FROM system_settings WHERE key = 'ai_kill_switch'")
        if cur.fetchone() is None:
            conn.execute(
                "INSERT INTO system_settings (key, value, updated_at) VALUES (?, ?, ?)",
                ("ai_kill_switch", "true" if cfg.settings.initial_kill_switch else "false", utc_now_iso()),
            )
        conn.commit()


@contextmanager
def get_conn(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = db_path or cfg.DB_PATH
    init_db(target)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def write_audit_log(
    actor: str,
    action: str,
    status: str,
    detail: str,
    user_id: str = "system",
    metadata: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_logs (user_id, actor, action, status, detail, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, actor, action, status, detail[:500], json.dumps(metadata or {}), utc_now_iso()),
        )
