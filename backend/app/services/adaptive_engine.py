"""Documented Adaptive Learning Engine & Mastery Scoring Algorithm.

Mastery Formula:
    Mastery(T) = clamp(0, 100, 0.60 * Accuracy + 0.25 * DifficultyWeighted + 0.15 * Recency - RepeatedErrorPenalty)

Where:
    - Accuracy (A): Mean assessment score % across all attempts on topic T.
    - DifficultyWeighted (D): Difficulty-weighted score % (Easy=0.70, Medium=1.00, Hard=1.30).
    - Recency (R): 100 * exp(-0.08 * days_since_last_practice).
    - RepeatedErrorPenalty (P): min(25.0, 6.0 * consecutive_or_repeated_errors).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

from ..database.db import get_conn, utc_now_iso

DIFFICULTY_WEIGHTS = {"Easy": 0.70, "Medium": 1.00, "Hard": 1.30}


def classify_topic_status(mastery: float, attempts: int) -> str:
    if attempts == 0:
        return "unassessed"
    if mastery < 55.0:
        return "weak"
    if mastery < 80.0:
        return "developing"
    return "mastered"


def recompute_topic_mastery(user_id: str, topic_name: str) -> dict[str, Any]:
    """Recompute topic mastery from stored quiz_submissions using the documented formula."""
    with get_conn() as conn:
        subs = conn.execute(
            """
            SELECT score_pct, difficulty, is_correct, created_at
            FROM quiz_submissions
            WHERE user_id = ? AND topic_name = ?
            ORDER BY created_at ASC
            """,
            (user_id, topic_name),
        ).fetchall()

        topic_row = conn.execute(
            "SELECT * FROM topic_mastery WHERE user_id = ? AND topic_name = ?",
            (user_id, topic_name),
        ).fetchone()

        if not subs:
            return dict(topic_row) if topic_row else {"topic_name": topic_name, "mastery_score": 0.0, "status": "unassessed"}

        attempts = len(subs)
        correct_attempts = sum(1 for s in subs if s["is_correct"])

        # 1. Accuracy component (0 - 100)
        accuracy = sum(float(s["score_pct"]) for s in subs) / attempts

        # 2. Difficulty-weighted component (0 - 100)
        weighted_sum = 0.0
        weight_total = 0.0
        for s in subs:
            w = DIFFICULTY_WEIGHTS.get(s["difficulty"], 1.0)
            weighted_sum += w * float(s["score_pct"])
            weight_total += w
        difficulty_comp = (weighted_sum / weight_total) if weight_total > 0 else accuracy

        # 3. Recency decay component (0 - 100)
        last_dt = datetime.fromisoformat(subs[-1]["created_at"].replace("Z", "+00:00"))
        days_ago = max(0.0, (datetime.now(timezone.utc) - last_dt).total_seconds() / 86400.0)
        recency_comp = 100.0 * math.exp(-0.08 * days_ago)

        # 4. Repeated error penalty
        incorrect_count = attempts - correct_attempts
        trailing_errors = 0
        for s in reversed(subs):
            if not s["is_correct"]:
                trailing_errors += 1
            else:
                break
        repeated_errors = max(0, incorrect_count - 1) if incorrect_count >= 2 else 0
        repeated_errors = max(repeated_errors, max(0, trailing_errors - 1))
        error_penalty = min(25.0, 6.0 * repeated_errors)

        raw_mastery = (0.60 * accuracy) + (0.25 * difficulty_comp) + (0.15 * recency_comp) - error_penalty
        mastery = round(max(0.0, min(100.0, raw_mastery)), 2)
        status = classify_topic_status(mastery, attempts)
        now = utc_now_iso()

        if topic_row:
            conn.execute(
                """
                UPDATE topic_mastery
                SET mastery_score = ?, accuracy_component = ?, difficulty_component = ?,
                    recency_component = ?, error_penalty = ?, attempts = ?,
                    correct_attempts = ?, repeated_errors = ?, status = ?, last_practiced = ?
                WHERE user_id = ? AND topic_name = ?
                """,
                (
                    mastery,
                    round(accuracy, 2),
                    round(difficulty_comp, 2),
                    round(recency_comp, 2),
                    round(error_penalty, 2),
                    attempts,
                    correct_attempts,
                    repeated_errors,
                    status,
                    now,
                    user_id,
                    topic_name,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO topic_mastery (
                    user_id, topic_name, mastery_score, accuracy_component, difficulty_component,
                    recency_component, error_penalty, attempts, correct_attempts, repeated_errors,
                    status, last_practiced
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    topic_name,
                    mastery,
                    round(accuracy, 2),
                    round(difficulty_comp, 2),
                    round(recency_comp, 2),
                    round(error_penalty, 2),
                    attempts,
                    correct_attempts,
                    repeated_errors,
                    status,
                    now,
                ),
            )

        # Adapt user's preferred difficulty based on recent 3 submissions
        recent = conn.execute(
            """
            SELECT is_correct FROM quiz_submissions
            WHERE user_id = ? ORDER BY created_at DESC LIMIT 3
            """,
            (user_id,),
        ).fetchall()
        user_row = conn.execute(
            "SELECT preferred_difficulty FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        curr_diff = user_row["preferred_difficulty"] if user_row else "Medium"
        next_diff = curr_diff
        if len(recent) >= 2 and all(r["is_correct"] for r in recent[:2]):
            next_diff = {"Easy": "Medium", "Medium": "Hard", "Hard": "Hard"}[curr_diff]
        elif recent and not recent[0]["is_correct"] and (len(recent) == 1 or not recent[1]["is_correct"]):
            next_diff = {"Hard": "Medium", "Medium": "Easy", "Easy": "Easy"}[curr_diff]
        if next_diff != curr_diff:
            conn.execute(
                "UPDATE users SET preferred_difficulty = ? WHERE id = ?",
                (next_diff, user_id),
            )

    return {
        "topic_name": topic_name,
        "mastery_score": mastery,
        "accuracy_component": round(accuracy, 2),
        "difficulty_component": round(difficulty_comp, 2),
        "recency_component": round(recency_comp, 2),
        "error_penalty": round(error_penalty, 2),
        "attempts": attempts,
        "correct_attempts": correct_attempts,
        "repeated_errors": repeated_errors,
        "status": status,
        "recommended_difficulty": next_diff,
    }


def get_next_recommended_activity(user_id: str) -> dict[str, Any]:
    """Recommend the highest-leverage next learning action from mastery & prerequisites."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM topic_mastery WHERE user_id = ? ORDER BY mastery_score ASC",
            (user_id,),
        ).fetchall()
    if not rows:
        return {
            "action": "Upload study materials (PDF, PPTX, DOCX, or handwritten notes) to start your knowledge base.",
            "target_topic": None,
            "priority": "SETUP",
        }
    topics = {r["topic_name"]: dict(r) for r in rows}
    for r in rows:
        prereqs = json.loads(r["prerequisites_json"] or "[]")
        for p in prereqs:
            p_row = topics.get(p)
            if p_row and (p_row["status"] in ("weak", "unassessed") or p_row["mastery_score"] < 55.0):
                return {
                    "action": f"Bridge missing prerequisite '{p}' before advancing to '{r['topic_name']}'.",
                    "target_topic": p,
                    "priority": "CRITICAL",
                }
    weakest = rows[0]
    if weakest["status"] == "weak":
        return {
            "action": f"Review '{weakest['topic_name']}' with AI Tutor and retry an Easy/Medium quiz.",
            "target_topic": weakest["topic_name"],
            "priority": "HIGH",
        }
    if weakest["status"] == "unassessed":
        return {
            "action": f"Take a diagnostic quiz on '{weakest['topic_name']}' to calibrate mastery.",
            "target_topic": weakest["topic_name"],
            "priority": "MEDIUM",
        }
    return {
        "action": f"Challenge yourself with Hard problems on '{weakest['topic_name']}' for retention.",
        "target_topic": weakest["topic_name"],
        "priority": "ADVANCE",
    }
