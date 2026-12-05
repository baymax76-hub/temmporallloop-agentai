"""Pydantic request and response schemas for LearnMate AI."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    full_name: str = Field(..., min_length=2, max_length=80)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=1, max_length=128)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    chapter: str | None = None
    use_orchestrator: bool = True


class QuizGenerateRequest(BaseModel):
    topic_name: str | None = None
    chapter: str | None = None
    difficulty: str = Field(default="Medium", pattern="^(Easy|Medium|Hard)$")
    question_type: str = Field(default="mcq", pattern="^(mcq|descriptive|numerical)$")
    count: int = Field(default=3, ge=1, le=5)


class QuizSubmitRequest(BaseModel):
    quiz_id: str
    student_answer: str = Field(..., min_length=1, max_length=3000)


class StudyPlanRequest(BaseModel):
    daily_hours: float = Field(default=2.0, ge=0.5, le=12.0)
    goal: str | None = Field(default=None, max_length=300)


class KillSwitchRequest(BaseModel):
    enabled: bool
    reason: str = Field(default="Manual administrator toggle", max_length=200)


class OrchestratorRequest(BaseModel):
    request: str = Field(..., min_length=1, max_length=2000)
    context: dict[str, Any] = Field(default_factory=dict)
