"""Agent 6: Adaptive Study Planner Agent."""

from __future__ import annotations

import json
import uuid
from typing import Any

from ..database.db import get_conn, utc_now_iso, write_audit_log
from ..services.adaptive_engine import get_next_recommended_activity
from ..services.llm_service import llm_service
from .base import AgentResult
from .gap_agent import KnowledgeGapAgent


class AdaptiveStudyPlannerAgent:
    name = "AdaptiveStudyPlannerAgent"

    def run(
        self,
        *,
        user_id: str,
        daily_hours: float = 2.0,
        goal: str | None = None,
    ) -> AgentResult:
        gap_res = KnowledgeGapAgent().run(user_id=user_id)
        nodes = gap_res.data.get("nodes", [])
        missing_prereqs = gap_res.data.get("missing_prerequisites", [])
        next_act = get_next_recommended_activity(user_id)

        with get_conn() as conn:
            user = dict(
                conn.execute(
                    "SELECT preferred_difficulty, learning_streak, study_hours FROM users WHERE id = ?",
                    (user_id,),
                ).fetchone()
            )

        if not nodes:
            plan = {
                "daily_hours": daily_hours,
                "target_difficulty": user["preferred_difficulty"],
                "summary": "Upload your study materials first so LearnMate AI can map topics and build your daily plan.",
                "tasks": [],
                "next_recommended_activity": next_act,
            }
            return AgentResult(agent_name=self.name, success=True, data=plan)

        # Prioritized deterministic schedule enhanced with Gemini coaching advice if configured
        blocking_set = {m["prerequisite"] for m in missing_prereqs}
        tasks: list[dict[str, Any]] = []
        remaining_mins = int(daily_hours * 60)

        sorted_nodes = sorted(
            nodes,
            key=lambda n: (
                0 if n["topic_name"] in blocking_set else 1 if n["status"] == "weak" else 2 if n["status"] == "unassessed" else 3,
                n["mastery_score"],
            ),
        )

        for idx, n in enumerate(sorted_nodes[:6], start=1):
            mins = min(remaining_mins, 40 if n["status"] in ("weak", "unassessed") else 25)
            if mins <= 0:
                break
            remaining_mins -= mins
            priority = (
                "CRITICAL"
                if n["topic_name"] in blocking_set
                else "HIGH"
                if n["status"] == "weak"
                else "MEDIUM"
                if n["status"] in ("unassessed", "developing")
                else "REVIEW"
            )
            activity = (
                "AI Tutor Concept Bridge + Easy Practice"
                if priority in ("CRITICAL", "HIGH")
                else "Diagnostic Quiz + Active Recall"
                if n["status"] == "unassessed"
                else "Spaced Repetition + Hard Challenge"
            )
            tasks.append(
                {
                    "order": idx,
                    "topic_name": n["topic_name"],
                    "priority": priority,
                    "mastery_score": n["mastery_score"],
                    "duration_minutes": mins,
                    "recommended_activity": activity,
                    "difficulty": "Easy" if priority in ("CRITICAL", "HIGH") else user["preferred_difficulty"],
                }
            )

        coaching_note = f"Focus on {tasks[0]['topic_name']} first ({tasks[0]['priority']} priority)."
        if llm_service.is_configured:
            try:
                res = llm_service.generate_json(
                    (
                        f"Student Goal: {goal or 'Improve mastery'}\n"
                        f"Current Difficulty: {user['preferred_difficulty']}, Streak: {user['learning_streak']} days\n"
                        f"Scheduled Tasks: {json.dumps(tasks)}\n"
                        'Return JSON: {"coaching_note": "2-sentence motivating daily strategy"}'
                    ),
                    system_instruction="You are an encouraging adaptive study coach. Return strict JSON.",
                    user_id=user_id,
                )
                coaching_note = str(res.get("coaching_note", coaching_note)).strip()
            except Exception:
                pass

        plan = {
            "plan_id": str(uuid.uuid4()),
            "daily_hours": daily_hours,
            "target_difficulty": user["preferred_difficulty"],
            "summary": coaching_note,
            "tasks": tasks,
            "next_recommended_activity": next_act,
        }

        with get_conn() as conn:
            conn.execute(
                "INSERT INTO study_plans (id, user_id, plan_json, created_at) VALUES (?, ?, ?, ?)",
                (plan["plan_id"], user_id, json.dumps(plan), utc_now_iso()),
            )

        write_audit_log(
            actor=self.name,
            action="STUDY_PLAN_CREATED",
            status="ok",
            detail=f"Created {len(tasks)}-task adaptive study plan ({daily_hours}h/day).",
            user_id=user_id,
        )
        return AgentResult(agent_name=self.name, success=True, data=plan)
