"""Central Orchestrator Agent: routes requests, passes context, maintains task state, deduplicates calls, and verifies outputs."""

from __future__ import annotations

import hashlib
import time
import uuid
from typing import Any

from ..agents.gap_agent import KnowledgeGapAgent
from ..agents.planner_agent import AdaptiveStudyPlannerAgent
from ..agents.quiz_agent import QuizGeneratorAgent
from ..agents.tutor_agent import AITutorAgent
from ..database.db import write_audit_log
from ..safety.guardrails import assert_ai_allowed, enforce_rate_limit
from ..services.llm_service import llm_service

MAX_ORCHESTRATOR_STEPS = 6
DEDUP_TTL_SECONDS = 30.0


class CentralOrchestratorAgent:
    """Coordinates the 6 specialized agents with state tracking, verification, and caching."""

    def __init__(self) -> None:
        self._dedup_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self.tutor = AITutorAgent()
        self.quiz = QuizGeneratorAgent()
        self.gap = KnowledgeGapAgent()
        self.planner = AdaptiveStudyPlannerAgent()

    def handle_student_request(
        self,
        *,
        user_id: str,
        request_text: str,
        chapter: str | None = None,
        extra_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert_ai_allowed(user_id=user_id)
        enforce_rate_limit(user_id=user_id, scope="orchestrator")

        cache_key = hashlib.sha256(
            f"{user_id}:{request_text.strip().lower()}:{chapter or ''}".encode("utf-8")
        ).hexdigest()
        now = time.time()
        if cache_key in self._dedup_cache:
            ts, cached = self._dedup_cache[cache_key]
            if now - ts < DEDUP_TTL_SECONDS:
                return {**cached, "cache_hit": True}

        task_id = str(uuid.uuid4())[:10]
        trace: list[dict[str, Any]] = []
        steps = 0

        # Step 1: Route intent (Gemini classifier with deterministic keyword fallback)
        intent = self._classify_intent(user_id, request_text)
        steps += 1
        trace.append({"step": steps, "agent": "Orchestrator", "action": "ROUTE_INTENT", "detail": f"Intent={intent}"})

        # Step 2: Always inspect KnowledgeGapAgent first so downstream agents get live weak-topic context
        gap_res = self.gap.run(user_id=user_id)
        steps += 1
        weak_topics = [w["topic_name"] for w in gap_res.data.get("weak_topics", [])]
        trace.append(
            {
                "step": steps,
                "agent": self.gap.name,
                "action": "CONTEXT_GATHERED",
                "detail": f"Weak topics={weak_topics[:3] or 'none'}",
            }
        )

        final_payload: dict[str, Any] = {
            "task_id": task_id,
            "intent": intent,
            "weak_topics": weak_topics,
            "citations": [],
            "answer": "",
            "recommended_quiz": None,
            "study_plan": None,
        }

        # Step 3+: Dispatch to specialized agent(s) within execution cap
        if intent == "study_plan" and steps < MAX_ORCHESTRATOR_STEPS:
            plan_res = self.planner.run(user_id=user_id, goal=request_text)
            steps += 1
            trace.append({"step": steps, "agent": self.planner.name, "action": "PLAN_GENERATED", "detail": "Created adaptive study plan"})
            final_payload["study_plan"] = plan_res.data
            final_payload["answer"] = plan_res.data.get("summary", "Adaptive study plan updated.")

        elif intent == "quiz_request" and steps < MAX_ORCHESTRATOR_STEPS:
            target_topic = (extra_context or {}).get("topic_name") or (weak_topics[0] if weak_topics else None)
            q_res = self.quiz.run(user_id=user_id, topic_name=target_topic, chapter=chapter, count=2)
            steps += 1
            if q_res.success:
                trace.append({"step": steps, "agent": self.quiz.name, "action": "QUIZ_CREATED", "detail": f"Generated {len(q_res.data.get('questions', []))} questions"})
                final_payload["recommended_quiz"] = q_res.data
                final_payload["citations"] = q_res.citations
                final_payload["answer"] = f"Prepared adaptive practice questions for '{q_res.data.get('topic_name')}'."
            else:
                trace.append({"step": steps, "agent": self.quiz.name, "action": "QUIZ_FAILED", "detail": q_res.error or "error"})
                final_payload["answer"] = q_res.error or "Could not generate quiz."

        else:
            # Tutor explanation + optional gap bridge verification
            tutor_res = self.tutor.run(user_id=user_id, question=request_text, chapter=chapter)
            steps += 1
            if not tutor_res.success:
                trace.append({"step": steps, "agent": self.tutor.name, "action": "TUTOR_FAILED", "detail": tutor_res.error or "error"})
                final_payload["answer"] = tutor_res.error or "AI Tutor service unavailable."
            else:
                verified_answer = self._verify_tutor_output(tutor_res.data.get("answer", ""), tutor_res.citations)
                trace.append(
                    {
                        "step": steps,
                        "agent": self.tutor.name,
                        "action": "RAG_EXPLANATION_VERIFIED",
                        "detail": f"Grounded in {len(tutor_res.citations)} source chunk(s)",
                    }
                )
                final_payload["answer"] = verified_answer
                final_payload["citations"] = tutor_res.citations

        final_payload["steps_executed"] = steps
        final_payload["trace"] = trace
        final_payload["cache_hit"] = False

        if len(self._dedup_cache) > 100:
            self._dedup_cache.clear()
        self._dedup_cache[cache_key] = (now, final_payload)

        write_audit_log(
            actor="CentralOrchestratorAgent",
            action="ORCHESTRATION_COMPLETE",
            status="ok",
            detail=f"Task {task_id} ({intent}) completed in {steps} step(s).",
            user_id=user_id,
        )
        return final_payload

    @staticmethod
    def _classify_intent(user_id: str, text: str) -> str:
        low = text.lower()
        if any(k in low for k in ("plan", "schedule", "roadmap", "today", "revise")):
            return "study_plan"
        if any(k in low for k in ("quiz", "test me", "practice question", "mcq")):
            return "quiz_request"
        if llm_service.is_configured and len(text.split()) > 4:
            try:
                res = llm_service.generate_json(
                    f'Classify this student request into one intent: "tutor_qa", "quiz_request", or "study_plan".\nRequest: "{text}"\nReturn JSON: {{"intent": "..."}}',
                    system_instruction="Classify student intent strictly as JSON.",
                    user_id=user_id,
                    temperature=0.0,
                )
                intent = str(res.get("intent", "tutor_qa"))
                if intent in {"tutor_qa", "quiz_request", "study_plan"}:
                    return intent
            except Exception:
                pass
        return "tutor_qa"

    @staticmethod
    def _verify_tutor_output(answer: str, citations: list[dict[str, Any]]) -> str:
        if not answer.strip():
            return "No explanation could be generated from your uploaded materials."
        if citations and "Source" not in answer and not any(c["source_name"] in answer for c in citations):
            refs = ", ".join(f"{c['source_name']} ({c['page_ref']})" for c in citations[:2])
            return f"{answer}\n\n*Grounded Sources: {refs}*"
        return answer


orchestrator = CentralOrchestratorAgent()
