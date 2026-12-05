"""Safety controls, global AI kill switch, and audit log routes."""

from __future__ import annotations

import json
from fastapi import APIRouter, Depends

from ..database.db import get_conn
from ..models.schemas import KillSwitchRequest
from ..safety.auth import get_current_user
from ..safety.guardrails import is_kill_switch_enabled, set_kill_switch
from ..services.llm_service import llm_service

router = APIRouter(prefix="/api/safety", tags=["safety"])


@router.get("/status")
def safety_status(user=Depends(get_current_user)):
    with get_conn() as conn:
        logs = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT 40"
        ).fetchall()
    parsed_logs = []
    for r in logs:
        d = dict(r)
        d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
        parsed_logs.append(d)
    return {
        "ai_kill_switch": is_kill_switch_enabled(),
        "gemini_configured": llm_service.is_configured,
        "audit_logs": parsed_logs,
    }


@router.post("/kill-switch")
def toggle_kill_switch(req: KillSwitchRequest, user=Depends(get_current_user)):
    state = set_kill_switch(req.enabled, reason=req.reason, user_id=user["id"])
    return {"ai_kill_switch": state}
