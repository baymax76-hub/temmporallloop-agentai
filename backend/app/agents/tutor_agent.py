"""Agent 2: AI Tutor Agent (RAG-grounded, beginner-friendly, step-by-step, page-cited)."""

from __future__ import annotations

from ..database.db import get_conn, utc_now_iso, write_audit_log
from ..rag.vector_store import retrieve_relevant_chunks
from ..safety.guardrails import wrap_untrusted_context
from ..services.llm_service import LLMUnavailableError, llm_service
from .base import AgentResult


class AITutorAgent:
    name = "AITutorAgent"

    def run(
        self,
        *,
        user_id: str,
        question: str,
        chapter: str | None = None,
    ) -> AgentResult:
        chunks = retrieve_relevant_chunks(user_id=user_id, query=question, top_k=5, chapter=chapter)
        if not chunks or max(c["score"] for c in chunks) < 0.08:
            msg = (
                "I could not find relevant information for that question in your uploaded study materials. "
                "Please upload a document covering this topic or rephrase your question."
            )
            self._save_chat(user_id, question, msg, [])
            return AgentResult(
                agent_name=self.name,
                success=True,
                data={"answer": msg, "found_in_materials": False},
                citations=[],
                confidence="low",
            )

        context_str = "\n\n".join(
            f"[Source: {c['source_name']} | {c['page_ref']}]\n{c['content']}" for c in chunks
        )
        citations = [
            {
                "source_name": c["source_name"],
                "page_ref": c["page_ref"],
                "score": c["score"],
                "excerpt": c["content"][:220],
            }
            for c in chunks
        ]

        if not llm_service.is_configured:
            return AgentResult(
                agent_name=self.name,
                success=False,
                error="GEMINI_API_KEY is missing. Configure it in .env to generate AI Tutor explanations.",
                citations=citations,
            )

        try:
            prompt = (
                f"Student Question: {question}\n\n"
                "Instructions:\n"
                "1. Answer ONLY using facts from the retrieved study materials below.\n"
                "2. Explain in beginner-friendly language, include step-by-step reasoning and a clear analogy or example.\n"
                "3. Cite exact document names and page/slide references inline.\n"
                "4. If the uploaded materials do NOT contain enough information to answer, set found_in_materials=false and say clearly that it cannot be found in the uploaded material.\n\n"
                'Return strict JSON with keys: "found_in_materials" (bool), "answer" (Markdown string), "step_by_step" (array of strings), "analogy" (string).\n\n'
                + wrap_untrusted_context(context_str)
            )
            res = llm_service.generate_json(
                prompt,
                system_instruction="You are LearnMate AI Tutor. Stay 100% grounded in the student's uploaded material. Never invent external facts.",
                user_id=user_id,
                temperature=0.25,
            )
        except LLMUnavailableError as exc:
            return AgentResult(agent_name=self.name, success=False, error=str(exc), citations=citations)

        found = bool(res.get("found_in_materials", True))
        answer = str(res.get("answer", "")).strip()
        steps = res.get("step_by_step") or []
        analogy = str(res.get("analogy", "")).strip()

        full_reply = answer
        if steps:
            full_reply += "\n\n**Step-by-Step Breakdown:**\n" + "\n".join(f"- {s}" for s in steps)
        if analogy:
            full_reply += f"\n\n**Analogy / Example:** {analogy}"

        self._save_chat(user_id, question, full_reply, citations)
        write_audit_log(
            actor=self.name,
            action="TUTOR_RESPONSE",
            status="ok",
            detail=f"Answered question using {len(citations)} grounded chunks (found={found}).",
            user_id=user_id,
        )

        return AgentResult(
            agent_name=self.name,
            success=True,
            data={"answer": full_reply, "found_in_materials": found, "step_by_step": steps, "analogy": analogy},
            citations=citations,
            confidence="high" if found else "low",
        )

    @staticmethod
    def _save_chat(user_id: str, question: str, answer: str, citations: list[dict]) -> None:
        import json

        now = utc_now_iso()
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO chat_history (user_id, role, content, citations_json, agent_used, created_at) VALUES (?, 'user', ?, '[]', 'Student', ?)",
                (user_id, question, now),
            )
            conn.execute(
                "INSERT INTO chat_history (user_id, role, content, citations_json, agent_used, created_at) VALUES (?, 'assistant', ?, ?, 'AITutorAgent', ?)",
                (user_id, answer, json.dumps(citations), now),
            )
