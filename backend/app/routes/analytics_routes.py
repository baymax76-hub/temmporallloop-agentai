"""Analytics, dashboard KPIs, and Knowledge Gap Detection routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..agents.gap_agent import KnowledgeGapAgent
from ..database.db import get_conn
from ..safety.auth import get_current_user
from ..services.adaptive_engine import get_next_recommended_activity

router = APIRouter(prefix="/api/analytics", tags=["analytics"])
_gap_agent = KnowledgeGapAgent()


@router.get("/dashboard")
def get_dashboard_summary(user=Depends(get_current_user)):
    uid = user["id"]
    with get_conn() as conn:
        doc_count = conn.execute("SELECT COUNT(*) FROM documents WHERE user_id = ?", (uid,)).fetchone()[0]
        chunk_count = conn.execute("SELECT COUNT(*) FROM document_chunks WHERE user_id = ?", (uid,)).fetchone()[0]
        topics = [dict(r) for r in conn.execute("SELECT * FROM topic_mastery WHERE user_id = ?", (uid,)).fetchall()]
        recent_scores = [
            dict(r)
            for r in conn.execute(
                """
                SELECT topic_name, difficulty, question_type, score_pct, is_correct, created_at
                FROM quiz_submissions WHERE user_id = ?
                ORDER BY created_at DESC LIMIT 10
                """,
                (uid,),
            ).fetchall()
        ]

    topics_completed = sum(1 for t in topics if t["status"] == "mastered")
    overall_progress = (
        round(sum(t["mastery_score"] for t in topics) / len(topics), 1) if topics else 0.0
    )
    weak_topics = [t for t in topics if t["status"] == "weak" or t["repeated_errors"] > 0]
    next_activity = get_next_recommended_activity(uid)

    return {
        "user": user,
        "kpis": {
            "total_study_hours": user["study_hours"],
            "topics_completed": topics_completed,
            "total_topics": len(topics),
            "learning_streak": user["learning_streak"],
            "overall_progress": overall_progress,
            "documents_count": doc_count,
            "chunks_count": chunk_count,
        },
        "weak_topics": weak_topics,
        "recent_scores": recent_scores,
        "topic_mastery": topics,
        "recommended_next": next_activity,
    }


@router.get("/gaps")
def detect_knowledge_gaps(user=Depends(get_current_user)):
    res = _gap_agent.run(user_id=user["id"])
    return res.data
