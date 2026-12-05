"""Agent 3: Quiz Generator Agent (MCQ, descriptive, numerical across Easy/Medium/Hard)."""

from __future__ import annotations

import json
import uuid
from typing import Any

from ..database.db import get_conn, utc_now_iso, write_audit_log
from ..rag.vector_store import retrieve_relevant_chunks
from ..safety.guardrails import wrap_untrusted_context
from ..services.llm_service import LLMUnavailableError, llm_service
from .base import AgentResult


class QuizGeneratorAgent:
    name = "QuizGeneratorAgent"

    def run(
        self,
        *,
        user_id: str,
        topic_name: str | None = None,
        chapter: str | None = None,
        difficulty: str = "Medium",
        question_type: str = "mcq",
        count: int = 3,
    ) -> AgentResult:
        with get_conn() as conn:
            if not topic_name:
                row = conn.execute(
                    """
                    SELECT topic_name FROM topic_mastery WHERE user_id = ?
                    ORDER BY CASE status WHEN 'weak' THEN 0 WHEN 'unassessed' THEN 1 WHEN 'developing' THEN 2 ELSE 3 END,
                             mastery_score ASC
                    LIMIT 1
                    """,
                    (user_id,),
                ).fetchone()
                topic_name = row["topic_name"] if row else "Uploaded Material"

        chunks = retrieve_relevant_chunks(
            user_id=user_id,
            query=f"{topic_name} {chapter or ''} concepts formulas examples",
            top_k=5,
            chapter=chapter,
            topic_filter=topic_name,
        )
        if not chunks:
            return AgentResult(
                agent_name=self.name,
                success=False,
                error="No study material found for this topic/chapter. Upload documents first.",
            )

        if not llm_service.is_configured:
            return AgentResult(
                agent_name=self.name,
                success=False,
                error="GEMINI_API_KEY is missing. Configure it in .env to generate quizzes.",
            )

        context_str = "\n\n".join(
            f"[Source: {c['source_name']} | {c['page_ref']}]\n{c['content']}" for c in chunks
        )
        source_refs = [f"{c['source_name']} ({c['page_ref']})" for c in chunks]

        try:
            prompt = (
                f"Generate {count} {difficulty}-difficulty {question_type.upper()} assessment question(s) on topic '{topic_name}' "
                f"strictly grounded in the uploaded material below.\n"
                f"Question types:\n"
                f"- mcq: include 'options' (array of 4 distinct strings) and 'correct_answer' matching one option verbatim.\n"
                f"- descriptive: 'options' is [], 'correct_answer' is a concise 2-3 sentence model rubric.\n"
                f"- numerical: 'options' is [], 'correct_answer' is the exact numerical/formula result with unit.\n\n"
                'Return strict JSON object with key "questions": array of objects each containing: '
                '"question", "options", "correct_answer", "explanation".\n\n'
                + wrap_untrusted_context(context_str)
            )
            res = llm_service.generate_json(
                prompt,
                system_instruction="You are LearnMate QuizGeneratorAgent. Never generate questions outside the uploaded material.",
                user_id=user_id,
                temperature=0.3,
            )
        except LLMUnavailableError as exc:
            return AgentResult(agent_name=self.name, success=False, error=str(exc))

        raw_qs = res.get("questions", []) if isinstance(res, dict) else []
        if not raw_qs:
            return AgentResult(
                agent_name=self.name,
                success=False,
                error="Could not generate valid questions from the retrieved material.",
            )

        created: list[dict[str, Any]] = []
        now = utc_now_iso()
        with get_conn() as conn:
            for item in raw_qs[:count]:
                q_text = str(item.get("question", "")).strip()
                if not q_text:
                    continue
                opts = item.get("options") or []
                if question_type != "mcq":
                    opts = []
                ans = str(item.get("correct_answer", "")).strip()
                if question_type == "mcq" and opts and ans not in opts:
                    ans = str(opts[0])
                qid = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO quizzes (
                        id, user_id, topic_name, chapter, difficulty, question_type,
                        question, options_json, correct_answer, explanation, source_refs_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        qid,
                        user_id,
                        topic_name,
                        chapter or "",
                        difficulty,
                        question_type,
                        q_text,
                        json.dumps(opts),
                        ans,
                        str(item.get("explanation", "")).strip(),
                        json.dumps(source_refs),
                        now,
                    ),
                )
                created.append(
                    {
                        "quiz_id": qid,
                        "topic_name": topic_name,
                        "chapter": chapter or "",
                        "difficulty": difficulty,
                        "question_type": question_type,
                        "question": q_text,
                        "options": opts,
                        "source_refs": source_refs,
                    }
                )

        write_audit_log(
            actor=self.name,
            action="QUIZ_GENERATED",
            status="ok",
            detail=f"Generated {len(created)} {difficulty} {question_type} question(s) for '{topic_name}'.",
            user_id=user_id,
        )
        return AgentResult(
            agent_name=self.name,
            success=True,
            data={"questions": created, "topic_name": topic_name},
            citations=[{"source_name": c["source_name"], "page_ref": c["page_ref"]} for c in chunks],
        )
