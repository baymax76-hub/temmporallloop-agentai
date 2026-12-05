"""Agent 4: Evaluation Agent (deterministic + subjective uncertainty grading)."""

from __future__ import annotations

import json
import re
import uuid

from ..database.db import get_conn, utc_now_iso, write_audit_log
from ..services.adaptive_engine import recompute_topic_mastery
from ..services.llm_service import LLMUnavailableError, llm_service
from .base import AgentResult


class EvaluationAgent:
    name = "EvaluationAgent"

    def run(self, *, user_id: str, quiz_id: str, student_answer: str) -> AgentResult:
        with get_conn() as conn:
            quiz = conn.execute(
                "SELECT * FROM quizzes WHERE id = ? AND user_id = ?", (quiz_id, user_id)
            ).fetchone()
        if not quiz:
            return AgentResult(agent_name=self.name, success=False, error="Quiz question not found.")

        qtype = quiz["question_type"]
        correct_ans = quiz["correct_answer"]
        is_correct = False
        score_pct = 0.0
        confidence = "high"
        uncertain_subjective = False
        mistake_concept = ""
        feedback = ""

        if qtype == "mcq":
            is_correct = student_answer.strip().lower() == correct_ans.strip().lower()
            score_pct = 100.0 if is_correct else 0.0
            confidence = "high"
            if llm_service.is_configured:
                try:
                    ev = llm_service.generate_json(
                        (
                            f"Topic: {quiz['topic_name']}\nQuestion: {quiz['question']}\n"
                            f"Correct Answer: {correct_ans}\nStudent Answer: {student_answer}\nIs Correct: {is_correct}\n"
                            'Return JSON: {"mistake_concept": "specific sub-concept if wrong else empty", "feedback": "2-sentence explanation"}'
                        ),
                        system_instruction="You evaluate student MCQ answers concisely. Return strict JSON.",
                        user_id=user_id,
                    )
                    mistake_concept = str(ev.get("mistake_concept", "") if not is_correct else "").strip()
                    feedback = str(ev.get("feedback", "")).strip()
                except Exception:
                    pass
            if not feedback:
                feedback = (
                    f"Correct! {quiz['explanation']}"
                    if is_correct
                    else f"Incorrect. Expected '{correct_ans}'. {quiz['explanation']}"
                )
        elif qtype == "numerical":
            nums_expected = re.findall(r"-?\d+(?:\.\d+)?", correct_ans)
            nums_student = re.findall(r"-?\d+(?:\.\d+)?", student_answer)
            if nums_expected and nums_student:
                try:
                    is_correct = abs(float(nums_expected[0]) - float(nums_student[0])) <= 1e-2 * max(1.0, abs(float(nums_expected[0])))
                    score_pct = 100.0 if is_correct else 0.0
                    confidence = "high"
                except ValueError:
                    is_correct = student_answer.strip().lower() == correct_ans.strip().lower()
                    score_pct = 100.0 if is_correct else 0.0
            else:
                is_correct = student_answer.strip().lower() == correct_ans.strip().lower()
                score_pct = 100.0 if is_correct else 0.0
            feedback = (
                f"Correct numerical answer! {quiz['explanation']}"
                if is_correct
                else f"Incorrect numerical value. Reference answer: {correct_ans}. {quiz['explanation']}"
            )
            if not is_correct:
                mistake_concept = quiz["topic_name"]
        else:
            # Subjective descriptive grading — explicitly distinguish uncertain evaluations
            if not llm_service.is_configured:
                return AgentResult(
                    agent_name=self.name,
                    success=False,
                    error="GEMINI_API_KEY is missing. Configure it in .env to evaluate descriptive answers.",
                )
            try:
                ev = llm_service.generate_json(
                    (
                        f"Topic: {quiz['topic_name']}\nQuestion: {quiz['question']}\n"
                        f"Model Rubric: {correct_ans}\nStudent Answer: {student_answer}\n\n"
                        'Return JSON: {"score_pct": 0-100 number, "is_correct": bool (true if >=65), '
                        '"confidence_level": "high"|"medium"|"low", "uncertain_subjective": bool (true if answer is ambiguous/partially valid or confidence != high), '
                        '"mistake_concept": "specific concept gap if score_pct < 70 else empty", "feedback": "constructive 2-3 sentence critique"}'
                    ),
                    system_instruction="You are an honest academic grader. Flag uncertain_subjective=true whenever grading a nuanced or borderline descriptive answer.",
                    user_id=user_id,
                )
                score_pct = max(0.0, min(100.0, float(ev.get("score_pct", 0.0))))
                is_correct = bool(ev.get("is_correct", score_pct >= 65.0))
                confidence = str(ev.get("confidence_level", "medium")).lower()
                uncertain_subjective = bool(ev.get("uncertain_subjective", confidence != "high"))
                mistake_concept = str(ev.get("mistake_concept", "")).strip()
                feedback = str(ev.get("feedback", "")).strip()
            except LLMUnavailableError as exc:
                return AgentResult(agent_name=self.name, success=False, error=str(exc))

        sub_id = str(uuid.uuid4())
        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO quiz_submissions (
                    id, quiz_id, user_id, topic_name, difficulty, question_type,
                    student_answer, is_correct, score_pct, confidence_level,
                    uncertain_subjective, mistake_concept, feedback, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sub_id,
                    quiz_id,
                    user_id,
                    quiz["topic_name"],
                    quiz["difficulty"],
                    qtype,
                    student_answer,
                    1 if is_correct else 0,
                    score_pct,
                    confidence,
                    1 if uncertain_subjective else 0,
                    mistake_concept,
                    feedback,
                    utc_now_iso(),
                ),
            )
            conn.execute(
                "UPDATE users SET study_hours = round(study_hours + 0.08, 2) WHERE id = ?",
                (user_id,),
            )

        mastery_update = recompute_topic_mastery(user_id=user_id, topic_name=quiz["topic_name"])

        write_audit_log(
            actor=self.name,
            action="SUBMISSION_GRADED",
            status="ok",
            detail=f"Graded {qtype} on '{quiz['topic_name']}': score={score_pct}%, uncertain={uncertain_subjective}.",
            user_id=user_id,
        )

        return AgentResult(
            agent_name=self.name,
            success=True,
            confidence=confidence,
            data={
                "submission_id": sub_id,
                "quiz_id": quiz_id,
                "topic_name": quiz["topic_name"],
                "is_correct": is_correct,
                "score_pct": score_pct,
                "correct_answer": correct_ans,
                "confidence_level": confidence,
                "uncertain_subjective": uncertain_subjective,
                "mistake_concept": mistake_concept,
                "feedback": feedback,
                "mastery_update": mastery_update,
                "source_refs": json.loads(quiz["source_refs_json"] or "[]"),
            },
        )
