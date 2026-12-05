"""AI Tutor & Central Orchestrator chat routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ..agents.tutor_agent import AITutorAgent
from ..database.db import get_conn
from ..models.schemas import ChatRequest, OrchestratorRequest
from ..orchestrator.orchestrator import orchestrator
from ..rag.vector_store import retrieve_relevant_chunks
from ..safety.auth import get_current_user
from ..safety.guardrails import assert_ai_allowed, enforce_rate_limit

router = APIRouter(prefix="/api/chat", tags=["chat"])
_tutor = AITutorAgent()


@router.post("/ask")
def ask_tutor(req: ChatRequest, user=Depends(get_current_user)):
    assert_ai_allowed(user["id"])
    enforce_rate_limit(user["id"], scope="chat")
    if req.use_orchestrator:
        return orchestrator.handle_student_request(
            user_id=user["id"], request_text=req.message, chapter=req.chapter
        )
    res = _tutor.run(user_id=user["id"], question=req.message, chapter=req.chapter)
    if not res.success:
        raise HTTPException(status_code=503, detail=res.error)
    return {
        "answer": res.data["answer"],
        "found_in_materials": res.data.get("found_in_materials", True),
        "citations": res.citations,
        "confidence": res.confidence,
    }


@router.post("/orchestrate")
def run_orchestrator(req: OrchestratorRequest, user=Depends(get_current_user)):
    return orchestrator.handle_student_request(
        user_id=user["id"], request_text=req.request, extra_context=req.context
    )


@router.get("/history")
def get_chat_history(user=Depends(get_current_user)):
    import json

    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM chat_history WHERE user_id = ? ORDER BY id ASC LIMIT 60",
            (user["id"],),
        ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["citations"] = json.loads(d.pop("citations_json", "[]") or "[]")
        items.append(d)
    return {"messages": items}


@router.get("/search")
def semantic_search(q: str, user=Depends(get_current_user)):
    chunks = retrieve_relevant_chunks(user_id=user["id"], query=q, top_k=6)
    return {"query": q, "results": chunks}
