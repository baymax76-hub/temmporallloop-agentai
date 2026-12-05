"""Adaptive Study Planner routes."""

from __future__ import annotations

import json
from fastapi import APIRouter, Depends

from ..agents.planner_agent import AdaptiveStudyPlannerAgent
from ..database.db import get_conn
from ..models.schemas import StudyPlanRequest
from ..safety.auth import get_current_user
from ..safety.guardrails import assert_ai_allowed, enforce_rate_limit

router = APIRouter(prefix="/api/planner", tags=["planner"])
_planner = AdaptiveStudyPlannerAgent()


@router.post("/generate")
def generate_study_plan(req: StudyPlanRequest, user=Depends(get_current_user)):
    assert_ai_allowed(user["id"])
    enforce_rate_limit(user["id"], scope="planner")
    res = _planner.run(user_id=user["id"], daily_hours=req.daily_hours, goal=req.goal)
    return res.data


@router.get("/latest")
def get_latest_plan(user=Depends(get_current_user)):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT plan_json, created_at FROM study_plans WHERE user_id = ? ORDER BY created_at DESC LIMIT 1",
            (user["id"],),
        ).fetchone()
    if not row:
        return {"plan": None}
    return {"plan": json.loads(row["plan_json"]), "created_at": row["created_at"]}
