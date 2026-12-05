"""Quiz generation, submission, evaluation, and history routes."""

from __future__ import annotations

import json
from fastapi import APIRouter, Depends, HTTPException

from ..agents.evaluation_agent import EvaluationAgent
from ..agents.quiz_agent import QuizGeneratorAgent
from ..database.db import get_conn
from ..models.schemas import QuizGenerateRequest, QuizSubmitRequest
from ..safety.auth import get_current_user
from ..safety.guardrails import assert_ai_allowed, enforce_rate_limit

router = APIRouter(prefix="/api/quiz", tags=["quiz"])
_quiz_agent = QuizGeneratorAgent()
_eval_agent = EvaluationAgent()


@router.post("/generate")
def generate_quiz(req: QuizGenerateRequest, user=Depends(get_current_user)):
    assert_ai_allowed(user["id"])
    enforce_rate_limit(user["id"], scope="quiz")
    res = _quiz_agent.run(
        user_id=user["id"],
        topic_name=req.topic_name,
        chapter=req.chapter,
        difficulty=req.difficulty,
        question_type=req.question_type,
        count=req.count,
    )
    if not res.success:
        raise HTTPException(status_code=400, detail=res.error)
    return res.data


@router.post("/submit")
def submit_quiz(req: QuizSubmitRequest, user=Depends(get_current_user)):
    assert_ai_allowed(user["id"])
    enforce_rate_limit(user["id"], scope="quiz_submit")
    res = _eval_agent.run(
        user_id=user["id"], quiz_id=req.quiz_id, student_answer=req.student_answer
    )
    if not res.success:
        raise HTTPException(status_code=404, detail=res.error)
    return res.data


@router.get("/history")
def quiz_history(user=Depends(get_current_user)):
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT s.*, q.question, q.correct_answer, q.source_refs_json
            FROM quiz_submissions s
            JOIN quizzes q ON q.id = s.quiz_id
            WHERE s.user_id = ?
            ORDER BY s.created_at DESC LIMIT 40
            """,
            (user["id"],),
        ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["source_refs"] = json.loads(d.pop("source_refs_json", "[]") or "[]")
        items.append(d)
    return {"history": items}
